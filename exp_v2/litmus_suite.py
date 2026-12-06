#!/usr/bin/env python3
"""Paired ClearExit L4 litmus measurements. --out-dir denotes the run directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median, quantiles
from types import MethodType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "exp_v2"

import torch
import torch.nn.functional as F
from PIL import Image

from .adapters import Adapter, Prefill, Qwen3VLAdapter, get_cache, require
from .benchmark_plan import plan
from .checkpoints import ResumeMismatch, atomic, freeze, metrics, read, save_stage, write
from .datasets_eval import error_text, load_samples, sample_manifest, score_answer
from .scorers import Method, Selection, post_indices, residual_norm, spectrum, timed_selection
from .spectral_audit import auc, audit_page

MAIN, GEO = "qwen3_4b_main", "qwen3_4b_ablation"
NIGHT, ADDON = "clearexit-v2-night-01", "clearexit-v2-addon-01"
PARTS = ("roofline", "geoprune_space", "litmus_eval")
SEED, CALIBRATION_N = 42, 24
KS = (32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 512, 640, 768, 896, 1024)
CATALOG = plan()
EQUAL = next(m for m in CATALOG[MAIN].methods if m.name == "clearexit_eq_50")
ADAPTIVE = next(m for m in CATALOG[MAIN].methods if m.name == "clearexit_adapt_50")
POST = next(m for m in CATALOG[MAIN].methods if m.name == "geoprune_50")
# vit_uniform visits the checkerboard and successively finer 2-D stride
# lattices in original grid coordinates. This reproduces the uniform ablation.
UNIFORM = replace(EQUAL, name="uniform_grid_50", scorer="vit_uniform", use_early_window=False,
                  use_grad=False, use_anchors=False)


class ExitMethod(Method):
    def validate(self, depth, lucid):
        # Reuse the overnight schedule validation for the two new feature paths.
        Method.validate(replace(self, scorer="vit_uniform"), depth, lucid)
        if self.scorer == "geoprune_pre_merger":
            require(self.stages == ((depth - 1, 0.5),), "GeoPrune requires the final block")


RANDOM = ExitMethod(**dict(asdict(UNIFORM), name="random_early_50", scorer="random_early"))
PRE = ExitMethod(**dict(asdict(UNIFORM), name="geoprune_pre_merger_50", scorer="geoprune_pre_merger",
                        stages=POST.stages))
RESIZE, ADAPT = "naive_resize_50", "naive_resize_adapt_50"
PIXEL0, PIXEL50 = "pixelprune_tau0", "pixelprune_tau_50"
NATIVE = Method(RESIZE, min_tokens=0, snap_32=False, use_early_window=False, use_grad=False, use_anchors=False)
METHODS = (NATIVE, replace(NATIVE, name=ADAPT, min_tokens=ADAPTIVE.min_tokens, snap_32=ADAPTIVE.snap_32),
           UNIFORM, RANDOM, replace(NATIVE, name=PIXEL0), replace(NATIVE, name=PIXEL50))
BENCHMARKS = {d: CATALOG[MAIN].datasets[d] for d in ("DocVQA", "ChartQA", "OCRBench", "TextVQA")}
GEO_DATASETS = {d: CATALOG[GEO].datasets[d] for d in ("DocVQA", "OCRBench")}
VENDOR = ROOT / "third_party" / "PixelPrune"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", default="clearexit-v2-litmus-01")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("HF_HOME", "~/hf_cache")))
    p.add_argument("--gcs-uri", help="Full gs://bucket/prefix/run-id destination")
    p.add_argument("--parts", default="all", help="all or comma-separated " + ", ".join(PARTS))
    p.add_argument("--dry-run", action="store_true", help="Print the offline plan and exit")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", a.run_id) or a.run_id in (NIGHT, ADDON):
        p.error("Invalid or reserved run ID")
    names = PARTS if a.parts == "all" else [v.strip() for v in a.parts.split(",")]
    if set(names) - set(PARTS):
        p.error("Unknown part. Choose from " + ", ".join(PARTS))
    a.parts = tuple(v for v in PARTS if v in names)
    if a.gcs_uri and not re.fullmatch(r"gs://[^/\s]+/[^\s]+", a.gcs_uri):
        p.error("--gcs-uri requires a bucket and a run prefix")
    a.out_dir = (a.out_dir or ROOT / "results/overnight" / a.run_id).expanduser().resolve()
    a.cache_dir = a.cache_dir.expanduser().resolve()
    return a


@lru_cache(maxsize=1)
def pixel_library():
    # The vendor patch uses absolute pixelprune.core imports internally.
    sys.path.insert(0, str(VENDOR))
    try:
        import pixelprune
        from pixelprune.patches import qwen3_vl_hf
        require(Path(pixelprune.__file__).resolve().parent == VENDOR / "pixelprune",
                f"Unexpected PixelPrune installation: {pixelprune.__file__}")
        return qwen3_vl_hf
    finally:
        sys.path.remove(str(VENDOR))


def pixel_indices(normalized, thw, tau):
    require(0 <= tau <= 1, "PixelPrune max-distance tau must be in [0, 1]")
    kept, = pixel_library().compute_merged_keep_indices(
        normalized, thw, spatial_merge_size=2, method="pred_2d", metric="max", threshold=tau, anchored=True
    )
    return kept


def calibrate_tau(pages):
    """Unweighted mean retention over images. Use exactly the inference selector on CPU."""
    require(bool(pages), "Empty calibration set")
    require(all(p.device.type == g.device.type == "cpu" for _, p, g in pages), "Calibration requires CPU inputs")
    trials = {}
    sizes = [int(thw.prod()) // 4 for _, _, thw in pages]

    def measure(tau):
        kept = [len(pixel_indices(p, g, tau)) for _, p, g in pages]
        ratio = fmean(k / n for k, n in zip(kept, sizes, strict=True))
        trials[tau] = ratio, kept
        return ratio

    # Include the smallest positive threshold and both ends of the pixel range.
    # Anchored decisions can change neighbours, so select the best measured point.
    lo, hi = 1e-8, 1.0
    low_ratio, high_ratio = measure(lo), measure(hi)
    if low_ratio <= 0.5:
        status, tau = "at_minimum_tau", lo
    elif high_ratio >= 0.5:
        status, tau = "at_maximum_tau", hi
    else:
        status = "bracketed"
        for _ in range(9):
            mid = (lo + hi) / 2
            ratio = measure(mid)
            if abs(ratio - 0.5) <= 0.005:
                break
            if ratio > 0.5:
                lo = mid
            else:
                hi = mid
        tau = min(trials, key=lambda t: (abs(trials[t][0] - 0.5), -trials[t][0], t))
    ratio, kept = trials[tau]
    return dict(tau=tau, target=0.5, mean_retention=ratio, status=status,
                metric="max", method="pred_2d", anchored=True, units="normalized [0,1] pixels",
                trials=[dict(tau=t, mean_retention=v[0]) for t, v in sorted(trials.items())],
                samples=[dict(id=page[0], original_tokens=n, kept_tokens=k)
                         for page, n, k in zip(pages, sizes, kept, strict=True)])


def resize_grid(height, width, adaptive=False, *, target=None, minimum=None):
    """Nearest roughly isotropic integer merged grid, subject to the deployment floor."""
    require(min(height, width) >= 1, "Empty original grid")
    n = height * width
    if target is None:
        target = (ADAPTIVE if adaptive else EQUAL).count(n, 0.5)
    require(1 <= target <= n, "Resize target outside native grid")
    if target == n:
        return height, width
    scale = math.sqrt(target / n)

    def neighbors(x, bound):
        return {min(bound, max(1, v)) for v in (math.floor(x), math.ceil(x))}

    hs, ws = neighbors(height * scale, height), neighbors(width * scale, width)
    candidates = set(itertools.product(hs, ws))
    for h in hs:
        candidates.update((h, w) for w in neighbors(target / h, width))
    for w in ws:
        candidates.update((h, w) for h in neighbors(target / w, height))
    floor = (ADAPTIVE.min_tokens if adaptive else 1) if minimum is None else minimum
    choices = [(h, w) for h, w in candidates | {(height, width)} if h * w >= floor]
    def cost(pair):
        h, w = pair
        aspect = abs(math.log((h * width) / (w * height)))
        return abs(math.log((h * w) / target)) + 0.2 * aspect, aspect, h, w

    return min(choices, key=cost)


def original_grid(processor, image):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    ip = processor.image_processor
    factor = ip.patch_size * ip.merge_size
    require(factor == 32, f"Expected a 32-pixel merged group, got {factor}")
    size = ip.size
    h, w = smart_resize(image.height, image.width, factor=factor,
                        min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
    return h // factor, w // factor


class AlignedImages:
    """Use the native chat template and processor, with the chosen grid already resized."""
    def __init__(self, processor):
        self.processor = processor
        self.apply_chat_template = processor.apply_chat_template

    def __call__(self, **kwargs):
        return self.processor(**kwargs, images_kwargs={"do_resize": False})


def prepare_cpu(processor, image, question):
    return Adapter.prepare(SimpleNamespace(processor=processor, device="cpu"), image, question)


def random_indices(count, keep, generator, device):
    return torch.randperm(count, device=device, generator=generator)[:keep].sort().values


@timed_selection
def group_mean(hidden, groups):
    require(hidden.ndim == 2 and hidden.shape[0] in (groups, 4 * groups), "Unexpected merger layout")
    return hidden.reshape(groups, 4, -1).mean(1, dtype=torch.float32)


def geo_space_auc(x, foreground, background):
    """Night-01 rank-one score plus the full top-k deflation curve, indexed by k."""
    x = x.float()
    top1 = auc(residual_norm(x, spectrum(x)[1]), foreground, background)
    # Audit grids are small. Tail singular energy gives every higher-rank residual
    # without subtracting nearly equal leading energies on collapsed layers.
    y = x.to(device="cpu", dtype=torch.float64)
    foreground, background = foreground.cpu(), background.cpu()
    if y.shape[0] <= y.shape[1]:
        eigen, left = torch.linalg.eigh(y @ y.T)
        energy = left.square() * eigen.clamp_min(0)
    else:
        _, right = torch.linalg.eigh(y.T @ y)
        energy = (y @ right).square()
    energy = energy.cumsum(1).flip((1,))
    curve = {"1": top1}
    for k in range(2, energy.shape[1]):
        curve[str(k)] = auc(energy[:, k].contiguous(), foreground, background)
    return dict(top1_auc=top1, topk_auc=curve)


class LitmusAdapter(Qwen3VLAdapter):
    def native_vision(self, batch):
        # During the 5.x bridge, _block_inputs must enter the original vision
        # forward directly. This also leaves the outer vision timing hooks intact.
        original = getattr(self, "_pixel_original_vision", None)
        if original is not None:
            return original(hidden_states=batch["pixel_values"].to(self.visual.dtype),
                            grid_thw=batch["image_grid_thw"])
        return super().native_vision(batch)

    def packed_features(self, batch, groups, *, method=None, sample_idx=None, initial_patches=None):
        """Identical packed-block inputs, taps and exit boundaries to the overnight adapter."""
        args = self._block_inputs(batch)
        hidden = args.pop("hidden_states")
        device = hidden.device
        active = torch.arange(groups, device=device)
        deep = []
        for key, val in args.items():
            if key not in {"cu_seqlens", "position_embeddings", "max_seqlen"}:
                require(not isinstance(val, (torch.Tensor, list, tuple, dict)),
                        f"Unrecognized packed block metadata {key}")
        def shrink(local, patches):
            nonlocal hidden, active
            hidden, active = hidden[patches], active[local]
            args["position_embeddings"] = tuple(p[patches] for p in args["position_embeddings"])
            args["cu_seqlens"] = patches.new_tensor([0, patches.numel()], dtype=torch.int32)
            if "max_seqlen" in args:
                args["max_seqlen"] = patches.numel()
            deep[:] = [d[local] for d in deep]

        if initial_patches is not None:
            shrink(initial_patches[::4] // 4, initial_patches)
        schedule = dict(method.stages) if method else {}
        if method:
            generator = torch.Generator(device=device).manual_seed(2026 + sample_idx)
        for layer, block in enumerate(self.blocks):
            hidden = block(hidden_states=hidden, **args)
            if layer in self.taps:
                deep.append(self.taps[layer](hidden))
            if layer in schedule:
                k = method.count(groups, schedule[layer])
                if k < len(active):
                    local = random_indices(len(active), k, generator, device)
                    patches = (4 * local[:, None] + torch.arange(4, device=device)).flatten()
                    shrink(local, patches)
        return self.visual.merger(hidden), deep, active

    def pruned_features(self, batch, grid, method):
        if method.name == RANDOM.name:
            return self.packed_features(batch, grid.groups, method=method, sample_idx=batch["_sample_idx"])
        if method.scorer != "geoprune_pre_merger":
            return super().pruned_features(batch, grid, method)
        count = method.count(grid.groups, method.stages[-1][1])
        kept = None

        def before_merger(module, args):
            nonlocal kept
            hidden, = args
            kept = post_indices("geoprune", group_mean(hidden, grid.groups), count)
            return (hidden.reshape(grid.groups, 4, -1)[kept].flatten(0, 1),)

        handle = self.visual.merger.register_forward_pre_hook(before_merger)
        try:
            merged, deep = self.native_features(batch)
        finally:
            handle.remove()
        require(kept is not None and len(merged) == count, "Final merger did not consume selected groups")
        return merged, [d[kept] for d in deep], kept

    def native(self, batch, all_logits=False):
        if "_pixel_patches" not in batch:
            return super().native(batch, all_logits)
        clean = dict(batch)
        patches = clean.pop("_pixel_patches")
        if self.pixel_backend == "official_hf":
            return super().native(dict(clean, keep_indices=[patches]), all_logits)

        # HF 5.x changed the RoPE signature, cache and visual output protocol.
        # Use the vendor's spatial keep mask/mergers and the installed decoder.
        ids = clean["input_ids"]
        images, deep = self.core.get_image_features(clean["pixel_values"], clean["image_grid_thw"], [patches])
        merged_ids = [patches[::4] // 4]
        embeds, ids, mask = pixel_library()._adjust_inputs_for_dedup(
            self.core, self.model.get_input_embeddings()(ids), ids, images, clean["image_grid_thw"],
            merged_indices=merged_ids,
        )
        keep = mask[0].to(ids.device)
        visual = ids == self.image_id
        embeds[visual] = images[0].to(embeds.dtype)
        out = self.text(inputs_embeds=embeds, position_ids=self.original_positions(clean)[..., keep],
                        attention_mask=clean["attention_mask"][:, keep], use_cache=True, return_dict=True,
                        visual_pos_masks=visual, deepstack_visual_embeds=deep)
        hidden = out.last_hidden_state
        return SimpleNamespace(logits=self.model.lm_head(hidden if all_logits else hidden[:, -1:]),
                               past_key_values=get_cache(out))

    def full_state(self, batch, output, grid):
        if "_pixel_patches" not in batch:
            return super().full_state(batch, output, grid)
        groups = batch["_pixel_patches"].numel() // 4
        length = batch["input_ids"].shape[1] - grid.groups + groups
        cache = get_cache(output)
        require(cache.get_seq_length() == length, "PixelPrune KV length differs from retained prompt")
        # Adapter.prepare makes one unpadded prompt. The original grid determines
        # the continuation's rotary origin, while the compact cache determines its mask.
        require(bool(batch["attention_mask"].all()), "PixelPrune expects a single unpadded prompt")
        return Prefill(output.logits, cache, batch["attention_mask"][:, :length],
                       self.original_positions(batch).max() + 1, groups)


@contextmanager
def instance_attributes(instance, **attrs):
    missing = object()
    old = {key: vars(instance).get(key, missing) for key in attrs}
    try:
        for key, val in attrs.items():
            setattr(instance, key, val)
        yield
    finally:
        for key, val in old.items():
            if val is missing:
                if key in vars(instance):
                    delattr(instance, key)
            else:
                setattr(instance, key, val)


def pixel_backend(adapter):
    import transformers
    reasons = [f"vision.{name} missing" for name in ("fast_pos_embed_interpolate", "rot_pos_emb")
               if not callable(getattr(adapter.visual, name, None))]
    if "mm_token_type_ids" in adapter.rope_sig.parameters:
        reasons.append(f"get_rope_index{adapter.rope_sig}")
    if adapter.cache_name != "past_key_values":
        reasons.append(f"text cache argument is {adapter.cache_name}")
    return dict(transformers=transformers.__version__, mode="native_hf_bridge" if reasons else "official_hf",
                api_differences=reasons)


@contextmanager
def pixel_patch(adapter, mode):
    """Bind vendor functions to this instance for one method. No HF class/global installer."""
    lib = pixel_library()
    require(mode in ("official_hf", "native_hf_bridge"), f"Unknown PixelPrune backend {mode}")
    original = adapter.visual.forward

    def bridge(visual, hidden_states, grid_thw, keep_indices):
        patches, = keep_indices
        merged, deep, _ = adapter.packed_features(
            dict(pixel_values=hidden_states, image_grid_thw=grid_thw),
            hidden_states.shape[0] // 4, initial_patches=patches,
        )
        return merged, deep

    with ExitStack() as stack:
        stack.enter_context(instance_attributes(adapter, pixel_backend=mode, _pixel_original_vision=original))
        fn = lib._vision_forward if mode == "official_hf" else bridge
        stack.enter_context(instance_attributes(adapter.visual, forward=MethodType(fn, adapter.visual)))
        core = {"get_image_features": MethodType(lib._model_get_image_features, adapter.core)}
        if mode == "official_hf":
            core.update(forward=MethodType(lib._model_forward, adapter.core), rope_deltas=adapter.core.rope_deltas)
        stack.enter_context(instance_attributes(adapter.core, **core))
        # The HF patch does selection in _cg_forward, not in the processor.
        # We run that exact selector before timing, then pass its indices directly.
        # Disable vendor profiling, which otherwise synchronizes/resets CUDA statistics.
        env = {"PIXELPRUNE_VIT_LAYER": "0", "PIXELPRUNE_LOG_FILE": "", "PIXELPRUNE_VERBOSE": "false"}
        old = {key: os.environ.get(key) for key in env}
        os.environ.update(env)
        try:
            yield
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class SampleInputs:
    """Share native processing within a question while charging its measured cost to each consumer."""
    def __init__(self, adapter, image, question):
        self.adapter, self.image, self.question = adapter, image, question
        self.cpu = self.gpu = None
        self.base_ms = 0.0

    def original(self):
        if self.gpu is None:
            start = time.perf_counter()
            self.cpu = prepare_cpu(self.adapter.processor, self.image, self.question)
            gh, gw = original_grid(self.adapter.processor, self.image)
            require(self.cpu["image_grid_thw"].tolist() == [[1, 2 * gh, 2 * gw]],
                    "Unresized processor grid differs from its smart_resize metadata")
            self.gpu = {k: v.to(self.adapter.device) for k, v in self.cpu.items()}
            synchronize(self.adapter.device)
            self.base_ms = (time.perf_counter() - start) * 1000
        return self.gpu, self.base_ms

    def resized(self, adaptive):
        start = time.perf_counter()
        h, w = original_grid(self.adapter.processor, self.image)
        rh, rw = resize_grid(h, w, adaptive)
        if (rh, rw) == (h, w):
            planning_ms = (time.perf_counter() - start) * 1000
            batch, ms = self.original()
            resize_ms = 0.0
            ms += planning_ms
        else:
            resized_at = time.perf_counter()
            with self.image.resize((32 * rw, 32 * rh), Image.Resampling.BICUBIC) as resized:
                resize_ms = (time.perf_counter() - resized_at) * 1000
                cpu = prepare_cpu(AlignedImages(self.adapter.processor), resized, self.question)
            batch = {k: v.to(self.adapter.device) for k, v in cpu.items()}
            synchronize(self.adapter.device)
            ms = (time.perf_counter() - start) * 1000
        grid = self.adapter.grid(batch)
        require((grid.height, grid.width) == (rh, rw), "Processor changed the planned resize grid")
        return batch, h * w, dict(preprocess_ms=ms, resize_ms=resize_ms)


def evaluate_method(inputs, method, index, tau, mode, max_new_tokens=32):
    a = inputs.adapter
    with ExitStack() as stack:
        if method.name in (RESIZE, ADAPT):
            batch, original, timing = inputs.resized(method.name == ADAPT)
        else:
            batch, ms = inputs.original()
            original = a.grid(batch).groups
            timing = dict(preprocess_ms=ms)
            if method.name == RANDOM.name:
                batch = dict(batch, _sample_idx=index)
                timing["random_seed"] = 2026 + index
            if method.name in (PIXEL0, PIXEL50):
                start = time.perf_counter()
                lib = pixel_library()
                normalized = lib.normalize_pixel_values_for_selector(inputs.cpu["pixel_values"])
                value = 0.0 if method.name == PIXEL0 else tau
                kept = pixel_indices(normalized, inputs.cpu["image_grid_thw"], value)
                patches, = lib.merged_indices_to_patch_indices([kept], 4, a.device)
                synchronize(a.device)
                selector_ms = (time.perf_counter() - start) * 1000
                batch = dict(batch, _pixel_patches=patches)
                timing.update(preprocess_ms=ms + selector_ms, selector_ms=selector_ms, tau=value,
                              pixelprune_backend=mode)
                stack.enter_context(pixel_patch(a, mode))
        result = a.run_prepared(batch, method, max_new_tokens=max_new_tokens)
    if method.name in (PIXEL0, PIXEL50):
        require(result["kept_tokens"] == len(kept), "Measured count differs from the official selector")
    require(0 < result["kept_tokens"] <= original, "Invalid measured token budget")
    return dict(result, **timing, original_tokens=original, orig_tokens=original,
                kept_ratio=result["kept_tokens"] / original)


@torch.inference_mode()
def pixel_equivalence(adapter, batch, mode):
    """On the installed model, check full retention and a genuinely compact prompt plus one decode."""
    import transformers
    try:
        ip = adapter.processor.image_processor
        require((ip.patch_size, ip.temporal_patch_size, ip.merge_size) == (16, 2, 2)
                and list(ip.image_mean) == list(ip.image_std) == [0.5] * 3,
                "Unexpected Qwen pixels for the official frame-zero selector normalization")
        grid = adapter.grid(batch)
        def check(reference, groups):
            indices, = pixel_library().merged_indices_to_patch_indices([groups], 4, adapter.device)
            patched = dict(batch, _pixel_patches=indices)
            with pixel_patch(adapter, mode):
                actual = adapter.full_state(patched, adapter.native(patched), grid)
            require(actual.groups == reference.groups and torch.equal(actual.mask, reference.mask)
                    and torch.equal(actual.next_position, reference.next_position), "PixelPrune cache geometry differs")
            token = reference.logits[:, -1].argmax(-1)
            def next_logits(state):
                return adapter.decode_step(token, state.cache, F.pad(state.mask, (0, 1), value=1),
                                           state.next_position)[0]
            delta = (reference.logits.float() - actual.logits.float()).abs().max().item()
            continuation = (next_logits(reference).float() - next_logits(actual).float()).abs().max().item()
            require(max(delta, continuation) < 1e-3, f"PixelPrune logits differ: {delta}, {continuation}")
            return dict(kept_tokens=len(groups), max_abs_logit_error=delta, cached_step_max_abs_error=continuation)

        native = adapter.full_state(batch, adapter.native(batch), grid)
        result = check(native, torch.arange(grid.groups, device=adapter.device))
        # Feed the very same irregular group IDs through two independent vision/decoder paths.
        method = Method("pixelprune_alignment_check", "previt_grad", ((-1, 0.5),), min_tokens=0, snap_32=False)
        selected = Selection(grid, method, batch["pixel_values"])
        selected.choose(-1, adapter.lucid, None)  # A pre-ViT scorer reads pixels only.
        result["pruned"] = check(adapter.prefill(batch, method), selected.ids[0])
        return result
    except Exception as exc:
        raise RuntimeError(f"PixelPrune {mode} on transformers {transformers.__version__}: {exc}") from exc


def reference(run, relative):
    roots = (ROOT / "results/overnight", Path.home() / "vlm_overnight_out")
    for root in roots:
        path = root / run / relative
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing frozen reference {run}/{relative} in {roots}")


def paired_manifest(samples, source, count, references):
    require(len(samples) == count, f"Loaded {len(samples)}/{count} samples: {source}")
    identity = {k: source.get(k) for k in ("repo", "config", "split", "fingerprint")}
    manifest = dict(seed=SEED, requested=count, **identity, rows=sample_manifest(samples))
    for path in references:
        prior = read(path)
        if prior is None or prior["requested"] < count or len(prior["rows"]) < count:
            raise ResumeMismatch(f"Insufficient reference rows at {path}")
        if dict(prior, requested=count, rows=prior["rows"][:count]) != manifest:
            raise ResumeMismatch(f"Source identity, question/answer, image or ordered ID differs from {path}")
    return manifest


@torch.inference_mode()
def space_audit(adapter, path, archive):
    baseline = read(archive)["images"]
    report = read(path, dict(population="Seeded synthetic printed pages with aligned glyph masks",
                             seed=SEED, requested=24, aggregation="FP32 mean of each packed 2x2 group",
                             labeling="Group maximum normalized mask ink >=0.50 foreground or <=0.02 background",
                             reference_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                             images={}))
    for seed in range(SEED, SEED + 24):
        key = str(seed)
        expected = baseline[key]
        item = report["images"].get(key, {})
        required = {"pre_merger_raw", "post_merger"}
        if getattr(adapter.visual.merger, "norm", None) is not None:
            required.add("pre_merger_norm")
        if (all(item.get(k) == expected[k] for k in ("image_sha256", "groups", "foreground", "background"))
                and all(item.get("spaces", {}).get(s, {}).get("topk_auc") for s in required)):
            continue
        image, mask = audit_page(seed)
        with image, mask:
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            require(digest == expected["image_sha256"], f"Audit page {seed} differs from night-01")
            batch = adapter.prepare(image, "Read the text.")
            labels = adapter.prepare(mask, "Read the text.")
        grid = adapter.grid(batch)
        require(adapter.grid(labels) == grid, "Annotation and image grids differ")
        plane = grid.luminance(labels["pixel_values"])
        ink = F.max_pool2d((plane - plane.amin()) / (plane.amax() - plane.amin()).clamp_min(1e-8),
                           2 * grid.patch).flatten()
        fg, bg = ink >= 0.50, ink <= 0.02
        counts = dict(groups=grid.groups, foreground=int(fg.sum()), background=int(bg.sum()))
        require(all(expected[k] == v for k, v in counts.items()), f"Audit mask differs for seed {seed}")
        features = {}
        def hook(space):
            def capture(module, args, out):
                features[space] = group_mean(out, grid.groups)
            return capture
        with ExitStack() as stack:
            stack.callback(adapter.blocks[-1].register_forward_hook(hook("pre_merger_raw")).remove)
            norm = getattr(adapter.visual.merger, "norm", None)
            if norm is not None:
                stack.callback(norm.register_forward_hook(hook("pre_merger_norm")).remove)
            merged, _ = adapter.native_features(batch)
        require("pre_merger_raw" in features and (norm is None or "pre_merger_norm" in features),
                "Missing final-block or merger-norm activation")
        features["post_merger"] = merged
        spaces = {n: geo_space_auc(x, fg, bg) for n, x in features.items()}
        report["images"][key] = dict(image_sha256=digest, **counts, spaces=spaces)
        write(path, report)
    items = list(report["images"].values())
    report["means"] = {}
    for space in items[0]["spaces"]:
        curves = [row["spaces"][space]["topk_auc"] for row in items]
        ranks = sorted({int(k) for c in curves for k in c})
        means = {}
        for k in ranks:
            values = [c[str(k)] for c in curves if c.get(str(k)) is not None]
            means[str(k)] = dict(auc=fmean(values) if values else None, n=len(values))
        report["means"][space] = dict(top1_auc=means["1"]["auc"], topk_auc=means)
    write(path, report)
    return dict(ok=len(items), requested=24)


def knee_summary(rows):
    batches = {}
    for b in sorted({r["batch_size"] for r in rows}):
        sweep = sorted((r for r in rows if r["batch_size"] == b), key=lambda r: r["K"])
        require(sweep[0]["K"] == 32 and sweep[0]["median_ms"] > 0, "Missing 32-token baseline")
        base = sweep[0]["median_ms"]
        index = next((i for i, r in enumerate(sweep) if r["median_ms"] > 1.05 * base), None)
        batches[str(b)] = dict(baseline_median_ms=base, K_knee=sweep[index]["K"] if index is not None else None,
                               last_plateau_K=sweep[-1 if index is None else index - 1]["K"])
    return dict(criterion="First sampled K whose median exceeds 1.05 times the B-specific K=32 median",
                batches=batches)


@torch.inference_mode()
def roofline(adapter, directory):
    path = directory / "roofline_batch_sweep.csv"
    rows = []
    if path.exists():
        with path.open(newline="") as f:
            for raw in csv.DictReader(f):
                rows.append({k: (int(v) if k in ("batch_size", "K", "L_text", "total_tokens",
                                                  "warmup", "iterations") else float(v)) for k, v in raw.items()})
    done = {(r["batch_size"], r["K"]) for r in rows}
    points = set(itertools.product((1, 2, 4), KS))
    require(len(done) == len(rows) and done <= points and all(
        r["iterations"] == 10 and r["warmup"] == 3 and r["L_text"] == 40
        and r["total_tokens"] == r["batch_size"] * (r["K"] + 40) and r["median_ms"] > 0 for r in rows),
        "Incompatible roofline checkpoint")
    dim = adapter.model.config.text_config.hidden_size
    for b, k in sorted(points - done):
        length = k + 40
        device = adapter.device
        embeds = torch.randn((b, length, dim), device=device, dtype=torch.bfloat16)
        mask = torch.ones((b, length), device=device, dtype=torch.long)
        pos = torch.arange(length, device=device).view(1, 1, -1).expand(3, b, -1)
        visual = torch.zeros_like(mask, dtype=torch.bool)
        visual[:, 20:20 + k] = True
        deep = [torch.randn((b * k, dim), device=device, dtype=embeds.dtype) for _ in adapter.taps]
        def prefill():
            out = adapter.text(inputs_embeds=embeds, attention_mask=mask, position_ids=pos,
                               visual_pos_masks=visual, deepstack_visual_embeds=deep, use_cache=True,
                               return_dict=True)
            return adapter.model.lm_head(out.last_hidden_state[:, -1:])[:, -1].argmax(-1)
        for _ in range(3):
            prefill()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(10)]
        for start, end in events:
            start.record()
            prefill()
            end.record()
        events[-1][1].synchronize()
        times = [s.elapsed_time(e) for s, e in events]
        q1, _, q3 = quantiles(times, method="inclusive")
        rows.append(dict(batch_size=b, K=k, L_text=40, total_tokens=b * length, warmup=3, iterations=10,
                         median_ms=median(times), q1_ms=q1, q3_ms=q3, iqr_ms=q3 - q1, mean_ms=fmean(times)))
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["batch_size"], r["K"])))
        atomic(path, stream.getvalue())
    summary = knee_summary(rows)
    write(directory / "roofline_knee_summary.json", summary)
    return summary


def calibration(adapter, samples, folder):
    path = folder / "pixelprune_calibration.json"
    identity = hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()
    saved = read(path)
    if saved:
        if saved["manifest_sha256"] != identity or [s["id"] for s in saved["samples"]] != [
            s.key for s in samples[:CALIBRATION_N]
        ]:
            raise ResumeMismatch(f"Calibration population changed at {path}")
        return saved
    pages = []
    for sample in samples[:CALIBRATION_N]:
        with sample.image() as image:
            batch = prepare_cpu(adapter.processor, image, sample.question)
        pixels = pixel_library().normalize_pixel_values_for_selector(batch["pixel_values"])
        pages.append((sample.key, pixels, batch["image_grid_thw"]))
    require(len(pages) == CALIBRATION_N, "Expected 24 calibration images")
    result = dict(calibrate_tau(pages), manifest_sha256=identity)
    write(path, result)
    return result


def evaluate_dataset(out, stage_name, ds, count, methods, samples, source, manifest, state, adapter, mode,
                     warmup_errors=None):
    folder = out / stage_name / ds
    freeze(folder / "manifest.json", manifest)
    info = state["datasets"].setdefault(ds, {})
    info.update(status="running", requested=count, source=source)
    info.pop("error", None)
    tau = None
    unavailable = dict(warmup_errors or {})
    if PIXEL50 not in unavailable and any(m.name == PIXEL50 for m in methods):
        try:
            report = calibration(adapter, samples, folder)
            tau = report["tau"]
            info["pixelprune_calibration"] = {k: report[k] for k in ("tau", "mean_retention", "status")}
        except ResumeMismatch:
            raise
        except Exception as exc:
            unavailable[PIXEL50] = "PixelPrune calibration failed: " + error_text(exc)
            info["pixelprune_calibration"] = {"error": unavailable[PIXEL50]}
    rows = {}
    for start in range(0, count, 10):
        group = samples[start:start + 10]
        path = folder / f"predictions_{start:05d}.json"
        shard = read(path, {})
        if shard.keys() - {s.key for s in group}:
            raise ResumeMismatch(f"Unexpected sample ID in {path}")
        dirty = False
        for i, sample in enumerate(group, start):
            cells = shard.setdefault(sample.key, {})
            previous = cells.get(PIXEL50, {})
            if "score" in previous and tau is not None and previous.get("tau") != tau:
                raise ResumeMismatch(f"PixelPrune threshold differs for {ds}/{sample.key} in {path}")
            pending = [m for m in methods if "score" not in cells.get(m.name, {})]
            if not pending:
                continue
            dirty = True
            fresh = not cells
            random.Random(SEED + i).shuffle(pending)
            started = time.perf_counter()
            try:
                with sample.image() as image:
                    inputs = SampleInputs(adapter, image, sample.question)
                    for m in pending:
                        if m.name in unavailable:
                            cells[m.name] = {"error": unavailable[m.name]}
                            continue
                        try:
                            cell = evaluate_method(inputs, m, i, tau, mode)
                            cell["score"] = score_answer(ds, cell["prediction"], sample)
                            cells[m.name] = cell
                        except Exception as exc:
                            reason = error_text(exc)
                            cells[m.name] = {"error": reason}
                            print(f"{ds}/{sample.key}/{m.name}: {reason}", file=sys.stderr, flush=True)
                            if isinstance(exc, torch.OutOfMemoryError):
                                torch.cuda.empty_cache()
                    del inputs
            except (ValueError, OSError) as exc:
                for m in pending:
                    if "score" not in cells.get(m.name, {}):
                        cells[m.name] = {"error": error_text(exc)}
            if fresh and all("score" in cells.get(m.name, {}) for m in methods):
                cells["_evaluation_seconds"] = time.perf_counter() - started
        if dirty:
            write(path, shard)
        rows.update(shard)
        info["metrics"] = metrics(ds, count, methods, rows)
        if dirty:
            save_stage(out, stage_name, state)
            print(f"{stage_name} {ds} {start + len(group)}/{count}", flush=True)
    timings = [r["_evaluation_seconds"] for r in rows.values() if "_evaluation_seconds" in r]
    if timings:
        info.update(timed_complete_samples=len(timings), projected_full_seconds=count * fmean(timings))
    info["status"] = "complete" if all(r["ok"] == count for r in info["metrics"]) else "partial"
    save_stage(out, stage_name, state)


def check_post(adapter, samples, ds, out):
    """Replay ten night-01 GeoPrune outputs per dataset, outside the paired method table."""
    path = out / "geoprune_space/geoprune_post_check.json"
    report = read(path, dict(method=POST.name, datasets={}))
    cells = report["datasets"].setdefault(ds, {})
    base = read(reference(NIGHT, Path(MAIN) / ds / "predictions_00000.json"))
    for i, sample in enumerate(samples[:10]):
        expected = base[sample.key][POST.name]
        if cells.get(sample.key, {}).get("match"):
            continue
        with sample.image() as image:
            cell = evaluate_method(SampleInputs(adapter, image, sample.question), POST, i, None, None)
        cell["score"] = score_answer(ds, cell["prediction"], sample)
        keys = ("original_tokens", "kept_tokens", "generated_tokens", "score", "prediction")
        differences = {k: [expected[k], cell[k]] for k in keys if expected[k] != cell[k]}
        cells[sample.key] = dict(match=not differences, differences=differences)
        write(path, report)
    return dict(ok=sum(c["match"] for c in cells.values()), requested=10)


def code_identity():
    files = [Path(__file__), *(ROOT / "exp_v2" / (n + ".py") for n in
             ("adapters", "benchmark_plan", "datasets_eval", "scorers", "checkpoints", "spectral_audit",
              "run_overnight_suite")), *sorted((VENDOR / "pixelprune").rglob("*.py"))]
    digest = hashlib.sha256()
    for p in files:
        digest.update(str(p.resolve().relative_to(ROOT)).encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def sync(args):
    if args.gcs_uri:
        subprocess.run(["gcloud", "storage", "rsync", "-r", str(args.out_dir), args.gcs_uri, "--quiet"],
                       stdin=subprocess.DEVNULL, check=True, timeout=240)


def summary_litmus(out, status):
    lines = ["# ClearExit L4 litmus", "", "| Part | Status | Wall time (min) |", "|---|---|---:|"]
    for name, s in status.items():
        lines.append(f"| {name} | {s['status']} | {s.get('seconds', 0) / 60:.1f} |")
    for name, s in status.items():
        if s.get("error"):
            lines.extend(["", f"{name} failed with {s['error']}"])
    knees = read(out / "roofline/roofline_knee_summary.json", {}).get("batches", {})
    if knees:
        lines.extend(["", "## Decoder prefill", ""])
        for b, row in knees.items():
            k = row["K_knee"]
            lines.append(f"- Batch {b}, first K above the 5% threshold: {k if k is not None else 'no crossing'}.")
    audit = read(out / "geoprune_space/geoprune_space_audit.json", {})
    if audit.get("means"):
        lines.extend(["", "## Foreground AUROC on 24 seeded, glyph-annotated synthetic pages", ""])
        for space, values in audit["means"].items():
            lines.append(f"- {space}: {values['top1_auc']} after rank-one deflation.")
        lines.extend(["", "[Per-page AUROCs for every deflation rank](geoprune_space/geoprune_space_audit.json)"])
    saved = read(out / MAIN / "stage.json", {})
    replay = read(out / GEO / "stage.json", {})
    for ds, info in replay.get("datasets", {}).items():
        if check := info.get("post_check"):
            lines.extend(["", f"GeoPrune reproduced the night-01 output and budget on "
                              f"{check['ok']}/{check['requested']} {ds} replay questions."])
    for ds, info in saved.get("datasets", {}).items():
        cal = info.get("pixelprune_calibration")
        if cal and "tau" in cal:
            lines.extend(["", f"{ds} PixelPrune calibration used τ={cal['tau']:.6g} "
                              f"and retained {cal['mean_retention']:.1%} on its first 24 images."])
    bench_summary = out / "summary_overnight.md"
    if bench_summary.exists():
        lines.extend(["", *bench_summary.read_text().splitlines()[2:]])
    atomic(out / "summary_litmus.md", "\n".join(lines) + "\n")


def run_stage(args, name, adapter, environment, sample_cache):
    is_geo = name == GEO
    datasets, methods = (GEO_DATASETS, (PRE,)) if is_geo else (BENCHMARKS, METHODS)
    out = args.out_dir
    config = dict(environment, methods=[m.configuration() for m in methods], datasets=datasets)
    backend = None if is_geo else pixel_backend(adapter)
    if backend:
        config["pixelprune"] = dict(backend, selector="pred_2d", metric="max", anchored=True,
                                    vit_prune_layer=0, selector_device="cpu", calibration_images=CALIBRATION_N)
        config["resize"] = dict(area_ratio=0.5, group_pixels=32, adaptive_min_tokens=ADAPTIVE.min_tokens)
    freeze(out / name / "configuration.json", config)
    state = read(out / name / "stage.json", {"datasets": {}})
    state.update(model=CATALOG[MAIN].model, status="running")
    state.pop("error", None)
    mode = backend["mode"] if backend else None
    started = time.monotonic()
    try:
        image, mask = audit_page(SEED)
        with image, mask:
            inputs = SampleInputs(adapter, image, "Read the text.")
            batch, _ = inputs.original()
            state["equivalence"] = adapter.equivalence_test(batch)
            state["warmup_errors"] = {}
            if backend:
                print("PixelPrune HF protocol " + json.dumps(backend), flush=True)
                try:
                    state["pixelprune_equivalence"] = pixel_equivalence(adapter, batch, mode)
                except Exception as exc:
                    reason = error_text(exc)
                    state["warmup_errors"].update({PIXEL0: reason, PIXEL50: reason})
                    print(reason, file=sys.stderr, flush=True)
            for method in methods:
                if method.name not in state["warmup_errors"]:
                    try:
                        evaluate_method(inputs, method, 0, 0.5, mode, max_new_tokens=2)
                    except Exception as exc:
                        reason = f"transformers {environment['transformers']}: {error_text(exc)}"
                        state["warmup_errors"][method.name] = reason
                        print(f"{method.name}: {reason}", file=sys.stderr, flush=True)
        del batch, inputs
        if is_geo:
            audit_path = out / "geoprune_space/geoprune_space_audit.json"
            try:
                state["geoprune_space_audit"] = space_audit(adapter, audit_path, reference(NIGHT, "qwen3_8b/audit.json"))
            except Exception as exc:
                state["geoprune_space_audit"] = dict(requested=24, ok=len(read(audit_path, {}).get("images", {})),
                                                     error=error_text(exc))
                print(f"GeoPrune audit: {error_text(exc)}", file=sys.stderr, flush=True)
        for ds, count in datasets.items():
            try:
                if ds not in sample_cache:
                    total = BENCHMARKS[ds] if "litmus_eval" in args.parts else count
                    samples, source = load_samples(ds, total, SEED)
                    require(len(samples) == total, f"{ds}: {source}")
                    sample_cache[ds] = samples, source
                samples, source = sample_cache[ds]
                samples = samples[:count]
                rel = Path(ds) / "manifest.json"
                refs = [reference(NIGHT, Path(MAIN) / rel),
                        reference(ADDON, Path("qwen3_4b_plateau_fair") / rel)]
                manifest = paired_manifest(samples, source, count, refs)
                state["datasets"].setdefault(ds, {})["reference_manifests"] = {
                    run: dict(sha256=hashlib.sha256(ref.read_bytes()).hexdigest(), compared_prefix=count)
                    for run, ref in zip((NIGHT, ADDON), refs, strict=True)
                }
                evaluate_dataset(out, name, ds, count, methods, samples, dict(source, requested=count, loaded=count),
                                 manifest, state, adapter, mode, state["warmup_errors"])
                if is_geo:
                    check = check_post(adapter, samples, ds, out)
                    state["datasets"][ds]["post_check"] = check
                    if check["ok"] != check["requested"]:
                        state["datasets"][ds].update(status="partial", error="GeoPrune replay differs from night-01")
            except ResumeMismatch:
                raise
            except Exception as exc:
                state["datasets"].setdefault(ds, {}).update(status="failed", requested=count, error=error_text(exc))
                print(f"{ds}: {error_text(exc)}", file=sys.stderr, flush=True)
            finally:
                # Keep only the two prefixes used again by the selected next stage.
                if not (is_geo and "litmus_eval" in args.parts):
                    sample_cache.pop(ds, None)
            save_stage(out, name, state)
        complete = all(state["datasets"][ds]["status"] == "complete" for ds in datasets)
        if is_geo:
            complete &= "error" not in state["geoprune_space_audit"] and state["geoprune_space_audit"]["ok"] == 24
        state["status"] = "complete" if complete else "partial"
    except Exception as exc:
        state.update(status="failed", error=f"transformers {environment['transformers']}: {error_text(exc)}")
        raise
    finally:
        state["last_attempt_seconds"] = time.monotonic() - started
        save_stage(out, name, state)
    return state["status"]


def run(args):
    if args.dry_run:
        print(json.dumps(dict(run_id=args.run_id, out_dir=str(args.out_dir), cache_dir=str(args.cache_dir),
                              gcs_uri=args.gcs_uri, parts=args.parts, model=CATALOG[MAIN].model, seed=SEED,
                              roofline_points=len(KS) * 3, annotated_audit_seeds=[42, 65],
                              geoprune_space=GEO_DATASETS, litmus_eval=BENCHMARKS,
                              baselines=[m.name for m in METHODS], calibration_images=CALIBRATION_N), indent=2))
        return 0
    os.environ.update(HF_HOME=str(args.cache_dir), HF_HUB_CACHE=str(args.cache_dir / "hub"),
                      HF_DATASETS_CACHE=str(args.cache_dir / "datasets"))
    # Import HF Hub/datasets after setting HF_HOME so their module-level caches use the hot disk.
    import transformers
    from .run_overnight_suite import load_model

    require(torch.cuda.is_available(), "The litmus suite requires a CUDA GPU")
    require(torch.cuda.is_bf16_supported(), "GPU does not support BF16")
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    identity = dict(run_id=args.run_id, seed=SEED, quick_smoke=False, backend="sdpa", code_sha256=code_identity())
    freeze(args.out_dir / "run_configuration.json", identity)
    print(f"Loading {CATALOG[MAIN].model} in BF16/SDPA with transformers {transformers.__version__}", flush=True)
    base = load_model(CATALOG[MAIN], "sdpa")
    a = LitmusAdapter(base.model, base.processor)
    require(a.model.dtype == torch.bfloat16, "The model must use BF16")
    require(not any(getattr(mod, "__patch_selector_patched__", False) for mod in (a.model, a.core, a.visual)),
            "Pre-existing process-wide PixelPrune patch detected on the benchmark model")
    env = dict(identity, model=CATALOG[MAIN].model, revision=getattr(a.model.config, "_commit_hash", None),
               depth=len(a.blocks), taps=tuple(a.taps), vision_feature_layer=None, dtype=str(a.model.dtype),
               device=str(a.device), torch=str(torch.__version__), cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(a.device), transformers=transformers.__version__,
               processor=type(a.processor).__name__, sdpa_kernel="FLASH_ATTENTION", max_new_tokens=32)
    freeze(args.out_dir / "environment.json", env)
    status_path = args.out_dir / "litmus_status.json"
    status = read(status_path, {})
    sample_cache = {}
    success = True
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        for part in args.parts:
            started = time.monotonic()
            status[part] = dict(status="running")
            write(status_path, status)
            try:
                if part == "roofline":
                    roofline(a, args.out_dir / part)
                    result = "complete"
                else:
                    result = run_stage(args, GEO if part == "geoprune_space" else MAIN, a, env, sample_cache)
                status[part]["status"] = result
            except Exception as exc:
                status[part].update(status="failed", error=f"transformers {transformers.__version__}: {error_text(exc)}")
                print(f"{part}: {status[part]['error']}", file=sys.stderr, flush=True)
            status[part]["seconds"] = time.monotonic() - started
            success &= status[part]["status"] == "complete"
            write(status_path, status)
            summary_litmus(args.out_dir, status)
            try:
                sync(args)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"GCS sync: {error_text(exc)}", file=sys.stderr, flush=True)
                if part == args.parts[-1]:
                    success = False
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(run(arguments()))
