"""Serial batch-one adapters. Vision attention and decoder attention stay native."""

from __future__ import annotations

import inspect
import math
import time
from contextlib import ExitStack
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .scorers import POST, Grid, Method, Selection, post_indices, spatial_order


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signature(module):
    return inspect.signature(module.forward if isinstance(module, torch.nn.Module) else module)


def get_cache(output):
    for name in ("cache", "past_key_values"):
        cache = getattr(output, name, None)
        if cache is not None:
            return cache
    raise RuntimeError("Decoder did not return its KV cache")


@dataclass
class Prefill:
    logits: torch.Tensor
    cache: object
    mask: torch.Tensor
    next_position: torch.Tensor
    groups: int


class Adapter:
    def __init__(self, model, processor=None):
        require(not model.training, "Adapters require model.eval()")
        self.model, self.processor = model, processor
        self.core = model.model
        self.text = self.core.language_model
        self.image_id = model.config.image_token_id
        self.device = next(model.parameters()).device
        self.cache_name = "cache" if "cache" in signature(self.text).parameters else "past_key_values"
        self.native_sig = signature(model)
        for config in (model.config.vision_config, model.config.text_config):
            require(
                config._attn_implementation in ("sdpa", "flash_attention_2"),
                f"Unsupported attention backend {config._attn_implementation}",
            )

    def prepare(self, image, question):
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt")
        return {k: v.to(self.device) for k, v in batch.items()}

    def native(self, batch, all_logits=False):
        return self.model(**batch, logits_to_keep=0 if all_logits else 1, use_cache=True, return_dict=True)

    def _mark_native_phases(self, hooks, mark):
        # InternVL's projector lives outside its vision tower.
        endpoint = getattr(self, "projector", self.visual)
        hooks.callback(self.visual.register_forward_pre_hook(lambda *_: mark("vision_start")).remove)
        hooks.callback(endpoint.register_forward_hook(lambda *_: mark("vision_end")).remove)
        hooks.callback(self.text.register_forward_pre_hook(lambda *_: mark("llm_start")).remove)

    def original_positions(self, batch):
        if "position_ids" in batch:
            return batch["position_ids"]
        return torch.arange(batch["input_ids"].shape[1], device=self.device)[None]

    def full_state(self, batch, output, grid):
        ids = batch["input_ids"]
        delta = getattr(self.core, "rope_deltas", None)
        if delta is not None:
            next_position = delta.reshape(()) + ids.size(1)
        elif "position_ids" in batch:
            next_position = batch["position_ids"].max() + 1
        else:
            next_position = ids.new_tensor(ids.size(1))
        return Prefill(
            output.logits, get_cache(output), batch["attention_mask"], next_position, grid.tiles * grid.groups
        )

    def prefill(self, batch, method, all_logits=False, mark=None):
        grid = self.grid(batch)
        method.validate(len(self.blocks), self.lucid)
        ids = batch["input_ids"]
        require(ids.ndim == 2 and ids.size(0) == 1, "Expected a single image prompt")
        if method.scorer == "full":
            return self.full_state(batch, self.native(batch, all_logits), grid)
        total = grid.groups * grid.tiles
        if method.scorer in POST:
            ratio = method.stages[-1][1]
            if method.target_k is not None:
                expected = method.target_k
                require(expected <= total, "Matched POST budget exceeds native image")
            elif method.min_tokens or method.snap_32:
                # Match the early methods' per-tile floor and alignment, then rank globally.
                expected = grid.tiles * method.count(grid.groups, ratio, grid.tiles)
            else:
                # Original POST baselines round the whole image budget once.
                expected = method.count(total, ratio)
            if expected == total and method.deepstack_mode == "sync":
                # No ranking, identity gathers, or prompt compaction on the POST plateau.
                with ExitStack() as hooks:
                    if mark:
                        self._mark_native_phases(hooks, mark)
                    return self.full_state(batch, self.native(batch, all_logits), grid)
        mask = batch["attention_mask"]
        positions = self.original_positions(batch)
        slots = (ids[0] == self.image_id).nonzero().flatten()
        require(slots.numel() == total, "Image placeholders and original group count differ")
        if mark:
            mark("vision_start")
        keep = None
        if method.scorer in POST:
            merged, deep = self.native_features(batch)
            require(
                merged.ndim == 2 and len(merged) == total, "Final projector output and original grid differ"
            )
            if expected < total:
                keep = post_indices(method.scorer, merged, expected)
                merged, deep = merged[keep], [d[keep] for d in deep]
        else:
            expected = method.target_k or grid.tiles * method.count(grid.groups, method.stages[-1][1], grid.tiles)
            merged, deep, keep = self.pruned_features(batch, grid, method)
        if mark:
            mark("vision_end")
        require(
            merged.ndim == 2
            and len(merged) == expected
            and (keep is None or len(keep) == expected)
            and all(d.shape == merged.shape for d in deep),
            "Visual embeddings lost group correspondence",
        )
        compact_ids = ids
        if keep is not None:
            retained = ids[0] != self.image_id
            retained[slots[keep]] = True
            compact = retained.nonzero().flatten()
            compact_ids = ids[:, compact]
            mask = mask[:, compact]
            compact_positions = positions[..., compact]
        else:
            compact_positions = positions
        visual = compact_ids == self.image_id
        embeds = self.model.get_input_embeddings()(compact_ids)
        embeds[visual] = merged.to(embeds.dtype)
        extra = {}
        if deep:
            if method.deepstack_mode == "zero":
                deep = [torch.zeros_like(d) for d in deep]
            extra.update(visual_pos_masks=visual, deepstack_visual_embeds=deep)
        if mark:
            mark("llm_start")
        output = self.text(
            inputs_embeds=embeds,
            attention_mask=mask,
            position_ids=compact_positions,
            use_cache=True,
            return_dict=True,
            **extra,
        )
        hidden = output.last_hidden_state
        logits = self.model.lm_head(hidden if all_logits else hidden[:, -1:])
        return Prefill(logits, get_cache(output), mask, positions.max() + 1, expected)

    def decode_step(self, token, cache, mask, position):
        out = self.text(
            input_ids=token.reshape(1, 1),
            position_ids=self.decode_position(position),
            attention_mask=mask,
            use_cache=True,
            return_dict=True,
            **{self.cache_name: cache},
        )
        return self.model.lm_head(out.last_hidden_state[:, -1:]), get_cache(out)

    def decode_position(self, position):
        return position.reshape(1, 1)

    @torch.inference_mode()
    def equivalence_test(self, batch):
        ref = self.native(batch, all_logits=True)
        reference = ref.logits.float().cpu()
        token = ref.logits[:, -1].argmax(-1).reshape(1, 1)
        mask = F.pad(batch["attention_mask"], (0, 1), value=1)
        pos = self.original_positions(batch).max() + 1
        ref_next = self.model(
            input_ids=token,
            position_ids=self.decode_position(pos),
            attention_mask=mask,
            use_cache=True,
            return_dict=True,
            **{self.cache_name: get_cache(ref)},
        ).logits
        del ref
        identity = Method("identity", "vit_uniform", ((0, 1.0),), min_tokens=0, snap_32=False)
        state = self.prefill(batch, identity, all_logits=True)
        error = (reference - state.logits.float().cpu()).abs().max().item()
        candidate, _ = self.decode_step(token, state.cache, mask, state.next_position)
        next_error = (candidate.float() - ref_next.float()).abs().max().item()
        if not (error < 1e-3 and next_error < 1e-3):
            raise AssertionError(f"Identity mismatch: prompt={error}, cached continuation={next_error}")
        return dict(
            max_abs_logit_error=error,
            cached_step_max_abs_error=next_error,
            tolerance=1e-3,
            logits_checked=reference.numel(),
        )

    @torch.inference_mode()
    def run_prepared(self, batch, method, max_new_tokens=32, *, on_first_token=None, reset_peak=True):
        require(max_new_tokens > 0, "max_new_tokens must be positive")
        cuda = self.device.type == "cuda"
        marks = {}
        if cuda:
            torch.cuda.synchronize(self.device)
            if reset_peak:
                torch.cuda.reset_peak_memory_stats(self.device)
            for key in ("start", "vision_start", "vision_end", "llm_start", "first"):
                marks[key] = torch.cuda.Event(enable_timing=True)

        def mark(key):
            if cuda:
                marks[key].record()
            else:
                marks[key] = time.perf_counter()

        def ms(begin, end):
            if cuda:
                return marks[begin].elapsed_time(marks[end])
            return (marks[end] - marks[begin]) * 1000

        full = method.scorer == "full"
        with ExitStack() as hooks:
            if full:
                method.validate(len(self.blocks), self.lucid)
                self._mark_native_phases(hooks, mark)
            start = time.perf_counter()
            mark("start")
            if full:
                native = self.native(batch)
                logits = native.logits
            else:
                state = self.prefill(batch, method, mark=mark)
                logits = state.logits
            token = logits[:, -1].argmax(-1)
            mark("first")
            if cuda:
                marks["first"].synchronize()
            if on_first_token is not None:
                on_first_token(token)
            wall = (time.perf_counter() - start) * 1000
        grid = self.grid(batch)
        if full:
            state = self.full_state(batch, native, grid)
        first_ms = ms("start", "first")
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.processor.tokenizer.eos_token_id
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
        cache, mask = state.cache, state.mask
        tokens = []
        for step in range(max_new_tokens):
            value = token.item()
            if value in stops:
                break
            tokens.append(value)
            if step + 1 < max_new_tokens:
                mask = F.pad(mask, (0, 1), value=1)
                logits, cache = self.decode_step(token, cache, mask, state.next_position + step)
                token = logits[:, -1].argmax(-1)
        elapsed = (time.perf_counter() - start) * 1000
        total = grid.groups * grid.tiles
        return dict(
            prediction=self.processor.tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).strip(),
            original_tokens=total,
            kept_tokens=state.groups,
            kept_ratio=state.groups / total,
            model_ttft_ms=first_ms,
            prefill_wall_ms=wall,
            vit_ms=ms("vision_start", "vision_end"),
            llm_prefill_ms=ms("llm_start", "first"),
            generation_wall_ms=elapsed,
            generated_tokens=len(tokens),
            peak_vram_mib=torch.cuda.max_memory_allocated(self.device) / 2**20 if cuda else None,
        )

    def run_sample(self, image, question, method, max_new_tokens=32):
        return self.run_prepared(self.prepare(image, question), method, max_new_tokens)

    def layer_spectral_audit(self, images):
        from .spectral_audit import audit_image

        return [audit_image(self, image) for image in images]


class _FirstBlockReady(Exception):
    pass


class Qwen3VLAdapter(Adapter):
    def __init__(self, model, processor=None):
        super().__init__(model, processor)
        self.visual = self.core.visual
        self.vconfig = self.visual.config
        self.blocks = self.visual.blocks
        self.taps = dict(
            zip(self.visual.deepstack_visual_indexes, self.visual.deepstack_merger_list, strict=True)
        )
        require(
            self.vconfig.spatial_merge_size == 2 and list(self.taps) == sorted(self.taps) and self.taps,
            "Expected ordered DeepStack taps and 2×2 merging",
        )
        self.lucid = min(self.taps)
        self.rope = self.core.get_rope_index
        self.rope_sig = signature(self.rope)
        self.block_sig = signature(self.blocks[0])

    def decode_position(self, position):
        return position.reshape(1, 1, 1).expand(3, 1, 1)

    def native(self, batch, all_logits=False):
        if "mm_token_type_ids" in self.native_sig.parameters and "mm_token_type_ids" not in batch:
            batch = dict(batch, mm_token_type_ids=(batch["input_ids"] == self.image_id).int())
        return super().native(batch, all_logits)

    def grid(self, batch):
        ids, thw = batch["input_ids"], batch["image_grid_thw"]
        require(
            ids.ndim == 2
            and ids.shape[0] == 1
            and tuple(thw.shape) == (1, 3)
            and not any(k in batch for k in ("pixel_values_videos", "video_grid_thw")),
            "Requires batch=1 and exactly one still image",
        )
        t, h, w = thw[0].tolist()
        require(t == 1 and min(h, w) > 0 and h % 2 == w % 2 == 0, f"Invalid still-image grid {t, h, w}")
        grid = Grid(h // 2, w // 2, self.vconfig.patch_size, self.vconfig.temporal_patch_size)
        require(batch["pixel_values"].shape[0] == 4 * grid.groups, "Packed patch count mismatch")
        return grid

    def original_positions(self, batch):
        kwargs = {key: batch[key] for key in self.rope_sig.parameters if key in batch}
        if "mm_token_type_ids" in self.rope_sig.parameters and "mm_token_type_ids" not in kwargs:
            kwargs["mm_token_type_ids"] = (batch["input_ids"] == self.image_id).int()
        positions, _ = self.rope(**kwargs)
        require(
            tuple(positions.shape) == (3, *batch["input_ids"].shape),
            f"Unsupported original M-RoPE shape {positions.shape}",
        )
        return positions

    def native_vision(self, batch):
        return self.visual(
            hidden_states=batch["pixel_values"].to(self.visual.dtype),
            grid_thw=batch["image_grid_thw"],
        )

    def _block_inputs(self, batch):
        # Capture exactly the native cos/sin, packed lengths and optional FA2 metadata.
        # This works across both generations of HF positional interpolation code.
        captured = {}

        def capture(module, args, kwargs):
            bound = self.block_sig.bind(*args, **kwargs)
            for key, value in bound.arguments.items():
                if self.block_sig.parameters[key].kind == inspect.Parameter.VAR_KEYWORD:
                    captured.update(value)
                else:
                    captured[key] = value
            raise _FirstBlockReady

        handle = self.visual.blocks[0].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            try:
                self.native_vision(batch)
            except _FirstBlockReady:
                pass
        finally:
            handle.remove()
        required = {"hidden_states", "cu_seqlens", "position_embeddings"}
        require(required <= captured.keys(), f"Unsupported native block arguments {captured.keys()}")
        return captured

    def native_features(self, batch):
        out = self.native_vision(batch)
        if hasattr(out, "pooler_output"):
            return out.pooler_output, list(out.deepstack_features)
        return out[0], list(out[1])

    def pruned_features(self, batch, grid, method):
        args = self._block_inputs(batch)
        hidden = args.pop("hidden_states")
        selection = Selection(grid, method, batch["pixel_values"])
        deep = []

        def prune(layer, hidden):
            local = selection.choose(
                layer,
                self.lucid,
                lambda: hidden.reshape(1, -1, 4, hidden.size(-1)).mean(2, dtype=torch.float32),
            )
            if local is None:
                return hidden
            keep = local.flatten()
            patches = (4 * keep[:, None] + torch.arange(4, device=keep.device)).flatten()
            args["position_embeddings"] = tuple(v[patches] for v in args["position_embeddings"])
            args["cu_seqlens"] = patches.new_tensor([0, patches.numel()], dtype=torch.int32)
            if "max_seqlen" in args:
                args["max_seqlen"] = patches.numel()
            for key, val in args.items():
                if key not in {"cu_seqlens", "position_embeddings", "max_seqlen"}:
                    require(
                        not isinstance(val, (torch.Tensor, list, tuple, dict)),
                        f"Unknown packed metadata {key}",
                    )
            deep[:] = [d[keep] for d in deep]
            return hidden[patches]

        if method.scorer == "previt_grad":
            hidden = prune(-1, hidden)
        for i, block in enumerate(self.blocks):
            hidden = block(hidden_states=hidden, **args)
            if i in self.taps:
                deep.append(self.taps[i](hidden))
            if method.scorer != "previt_grad" and (i in selection.ratios or i == self.lucid):
                hidden = prune(i, hidden)
        require(len(deep) == len(self.taps), "Missing DeepStack feature")
        return self.visual.merger(hidden), deep, selection.ids.flatten()

    def synchronization_test(self, batch):
        return synchronization_test(self, batch)


def patch_indices(grid, device):
    """Native InternVL shuffle order [top-left, top-right, bottom-left, bottom-right]."""
    g = torch.arange(grid.groups, device=device)
    stride = 2 * grid.width
    corner = 2 * (g // grid.width) * stride + 2 * (g % grid.width)
    return corner[:, None] + g.new_tensor([0, 1, stride, stride + 1]) + 1


class InternVL3Adapter(Adapter):
    def __init__(self, model, processor=None):
        super().__init__(model, processor)
        self.visual = self.core.vision_tower
        self.blocks = self.visual.encoder.layer
        self.projector = self.core.multi_modal_projector
        self.lucid = min(5, len(self.blocks) - 1)
        self.feature_layer = model.config.vision_feature_layer
        require(
            model.config.downsample_ratio == 0.5 and model.config.vision_feature_select_strategy == "default",
            "Expected InternVL 2×2 pixel shuffle with CLS removal",
        )
        require(self.feature_layer in (-1, -2), f"Unsupported visual feature layer {self.feature_layer}")

    def grid(self, batch):
        tiles, channels, h, w = batch["pixel_values"].shape
        patch = self.visual.config.patch_size
        if isinstance(patch, (tuple, list)):
            require(patch[0] == patch[1], "Expected square patches")
            patch = patch[0]
        require(channels == 3 and h == w and h % (2 * patch) == 0, "Invalid InternVL tiles")
        return Grid(h // (2 * patch), w // (2 * patch), patch, tiles=tiles)

    def native_features(self, batch):
        out = self.core.get_image_features(
            pixel_values=batch["pixel_values"],
            vision_feature_layer=self.feature_layer,
            vision_feature_select_strategy="default",
            return_dict=True,
        )
        features = out.pooler_output if hasattr(out, "pooler_output") else out
        return features.reshape(-1, features.shape[-1]), []

    def _finish_tile_buckets(self, h, layout, selected, ids, local, next_layer, grid):
        """Run only real tokens. Batch tiles of equal remaining length, then undo bucketing."""
        outputs = [None] * grid.tiles
        retained = [original[keep] for original, keep in zip(ids, local, strict=True)]
        for count in sorted({len(keep) for keep in local}):
            tiles = [i for i, keep in enumerate(local) if len(keep) == count]
            take = torch.stack([layout[i, local[i]].flatten() for i in tiles])
            seq = torch.cat((torch.zeros_like(take[:, :1]), take), dim=1)
            tile = torch.tensor(tiles, device=h.device)[:, None]
            hidden = h[tile, seq]
            penultimate = None if selected is None else selected[tile, seq]
            for i in range(next_layer, len(self.blocks)):
                hidden = self.blocks[i](hidden)
                if self.feature_layer == -2 and i == len(self.blocks) - 2:
                    penultimate = hidden
            hidden = self.visual.layernorm(hidden) if self.feature_layer == -1 else penultimate
            # Each four consecutive non-CLS entries are in native pixel-shuffle order.
            projected = self.projector(hidden[:, 1:].reshape(len(tiles), count, 4 * hidden.size(-1)))
            for i, features in zip(tiles, projected.unbind(), strict=True):
                outputs[i] = features
        active = torch.cat([keep + i * grid.groups for i, keep in enumerate(retained)])
        return torch.cat(outputs), [], active

    def pruned_features(self, batch, grid, method):
        pixels = batch["pixel_values"]
        h = self.visual.embeddings(pixels.to(self.visual.dtype))
        require(h.shape[:2] == (grid.tiles, grid.groups * 4 + 1), "Unexpected CLS/patch layout")
        selection = Selection(grid, method, pixels)
        tile = torch.arange(grid.tiles, device=h.device)[:, None]
        layout = patch_indices(grid, h.device).expand(grid.tiles, -1, -1)
        selected = None

        if "_tile_keep" in batch:
            local = batch["_tile_keep"]
            require(len(local) == grid.tiles and sum(map(len, local)) == method.target_k,
                    "Tile masks and decoder target disagree")
            require(all(v.ndim == 1 and v.dtype == torch.long and len(v) > 0 for v in local),
                    "Expected nonempty one-dimensional tile group IDs")
            valid = torch.stack([(v[0] >= 0) & (v[-1] < grid.groups) & (v[1:] > v[:-1]).all() for v in local])
            require(bool(valid.all()), "Tile group IDs must be ordered, unique and in range")
            if any(len(keep) != grid.groups for keep in local):
                return self._finish_tile_buckets(h, layout, None, selection.ids, local, 0, grid)
            # All groups retained: preserve the native raster order of the embedded patches.

        def final_ragged(layer):
            return (method.target_k is not None and method.target_k % grid.tiles != 0
                    and layer == method.stages[-1][0])

        def finish_ragged(layer):
            base, extra = divmod(method.target_k, grid.tiles)
            quotas = [base + (i < extra) for i in range(grid.tiles)]
            keep = selection.choose(layer, self.lucid,
                                    lambda: h[tile[:, :, None], layout].mean(2, dtype=torch.float32),
                                    quotas=quotas)
            return self._finish_tile_buckets(h, layout, selected, selection.ids, keep, layer + 1, grid)

        def prune(layer, h, selected, layout):
            def grouped():
                return h[tile[:, :, None], layout].mean(2, dtype=torch.float32)

            keep = selection.choose(layer, self.lucid, grouped)
            if keep is None:
                return h, selected, layout
            patch = layout[tile, keep].flatten(1)
            seq = torch.cat((torch.zeros_like(patch[:, :1]), patch), dim=1)
            if selected is not None:
                selected = selected[tile, seq]
            h = h[tile, seq]
            # After the first shrink, patches are stored contiguously by retained group.
            packed = torch.arange(1, h.size(1), device=h.device).view(1, -1, 4)
            return h, selected, packed.expand(grid.tiles, -1, -1)

        if method.scorer == "previt_grad":
            if final_ragged(-1):
                return finish_ragged(-1)
            h, selected, layout = prune(-1, h, selected, layout)
        for i, block in enumerate(self.blocks):
            h = block(h)
            if self.feature_layer == -2 and i == len(self.blocks) - 2:
                selected = h
            if method.scorer != "previt_grad" and (i in selection.ratios or i == self.lucid):
                if final_ragged(i):
                    return finish_ragged(i)
                h, selected, layout = prune(i, h, selected, layout)
        # Native -1 uses post-layernorm last_hidden_state; -2 uses the raw penultimate output.
        h = self.visual.layernorm(h) if self.feature_layer == -1 else selected
        groups = h[tile[:, :, None], layout].reshape(grid.tiles, layout.size(1), 4 * h.size(-1))
        merged = self.projector(groups)
        active = (selection.ids + tile * grid.groups).flatten()
        return merged.flatten(0, 1), [], active


@torch.inference_mode()
def synchronization_test(adapter, batch):
    """Check a genuinely shrinking multi-stage run at the native block and LLM boundaries."""
    grid = adapter.grid(batch)
    ids = batch["input_ids"]
    all_groups = torch.arange(grid.groups, device=ids.device)
    stages = tuple(zip(adapter.taps, (0.75, 0.50, 0.35)))
    require(len(stages) == 3, "The synchronization test expects three native DeepStack taps")
    method = Method("alignment_test", "vit_uniform", stages, min_tokens=0, snap_32=False)
    schedule = dict(stages)
    active = all_groups
    before = []
    for i in range(len(adapter.visual.blocks)):
        before.append(active)
        if i in schedule:
            count = max(1, math.ceil(grid.groups * schedule[i]))
            local = spatial_order(grid, active)[:count]
            active = active[local].sort().values

    original_pos = adapter.original_positions(batch)
    reference_rotary = adapter._block_inputs(batch)["position_embeddings"]
    tap_outputs = {}
    final_output = []
    observed_lengths = []

    def inspect_block(layer):
        def hook(module, args, kwargs, output):
            call = signature(module).bind(*args, **kwargs).arguments
            patches = (4 * before[layer][:, None] + torch.arange(4, device=ids.device)).flatten()
            require(output.shape[0] == patches.numel(), f"Wrong active patch count at layer {layer}")
            lengths = call["cu_seqlens"]
            require(
                lengths.dtype == torch.int32 and lengths.tolist() == [0, patches.numel()],
                f"Incorrect packed attention lengths at layer {layer}",
            )
            for orig, observed in zip(reference_rotary, call["position_embeddings"]):
                require(torch.equal(orig[patches], observed), f"Rotary coordinate mismatch at layer {layer}")
            observed_lengths.append(output.shape[0])

        return hook

    def capture_tap(i):
        def hook(module, args, output):
            tap_outputs[i] = output

        return hook

    def check_injection(module, args, kwargs):
        call = signature(module).bind(*args, **kwargs).arguments
        image_slots = (ids[0] == adapter.image_id).nonzero().flatten()
        text_slots = (ids[0] != adapter.image_id).nonzero().flatten()
        slots = torch.cat((text_slots, image_slots[active])).sort().values
        visual = ids[:, slots] == adapter.image_id
        require(torch.equal(visual, call["visual_pos_masks"]), "Incorrect compact visual slot mask")
        require(
            torch.equal(batch["attention_mask"][:, slots], call["attention_mask"]),
            "Incorrect compact attention mask",
        )
        require(
            torch.equal(original_pos[..., slots], call["position_ids"]), "Original M-RoPE coordinates changed"
        )
        embeddings = call["inputs_embeds"]
        require(
            torch.equal(embeddings[visual], final_output[0]), "Incorrect final visual embedding placement"
        )
        require(
            torch.equal(embeddings[~visual], adapter.model.get_input_embeddings()(ids[0, text_slots])),
            "Text embedding placement changed",
        )
        for i, injected in zip(adapter.taps, call["deepstack_visual_embeds"]):
            local = torch.searchsorted(before[i], active)
            require(
                torch.equal(before[i][local], active) and torch.equal(tap_outputs[i][local], injected),
                f"DeepStack tap {i} lost original group correspondence",
            )

    with ExitStack() as hooks:
        for i, block in enumerate(adapter.visual.blocks):
            hooks.callback(block.register_forward_hook(inspect_block(i), with_kwargs=True).remove)
        for i, merger in adapter.taps.items():
            hooks.callback(merger.register_forward_hook(capture_tap(i)).remove)
        hooks.callback(
            adapter.visual.merger.register_forward_hook(lambda m, a, out: final_output.append(out)).remove
        )
        hooks.callback(adapter.text.register_forward_pre_hook(check_injection, with_kwargs=True).remove)
        adapter.prefill(batch, method)
    require(observed_lengths == [4 * g.numel() for g in before], "A vision block was skipped or repeated")
    return {
        "patches_per_block": observed_lengths,
        "retained_original_groups": active.tolist(),
        "deepstack_values_verified": True,
        "original_positions_verified": True,
    }
