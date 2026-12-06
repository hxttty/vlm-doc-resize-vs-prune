"""Offline native Transformers CPU regression tests. No checkpoint download."""

import math
import unittest
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import torch
import transformers as hf

from . import scorers
from .adapters import InternVL3Adapter, Qwen3VLAdapter, patch_indices
from .scorers import Grid, Method, Selection


def qwen_fixture(taps=(0, 2, 3)):
    depth = {(5, 11, 17): 24, (8, 16, 24): 27}.get(taps, taps[-1] + 2)
    cfg = hf.Qwen3VLConfig(
        text_config=dict(
            vocab_size=96,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3], mrope_interleaved=True),
        ),
        vision_config=dict(
            depth=depth,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=64,
            deepstack_visual_indexes=list(taps),
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
        ),
        image_token_id=90,
        video_token_id=91,
        vision_start_token_id=88,
        vision_end_token_id=89,
        attn_implementation="sdpa",
    )
    model = hf.Qwen3VLForConditionalGeneration(cfg).eval()
    ids = torch.tensor([[10, 88] + [90] * 80 + [89, 12]])
    batch = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        mm_token_type_ids=(ids == 90).int(),
        image_grid_thw=torch.tensor([[1, 16, 20]]),
        pixel_values=torch.randn(320, 24),
    )
    adapter = Qwen3VLAdapter(model)
    if "mm_token_type_ids" not in adapter.native_sig.parameters:
        del batch["mm_token_type_ids"]
    return adapter, batch


def intern_fixture(feature_layer=-1, tiles=2, side=32, patch_size=2, depth=9):
    groups = (side // (2 * patch_size)) ** 2
    cfg = hf.InternVLConfig(
        text_config=dict(
            model_type="qwen2",
            vocab_size=96,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            pad_token_id=0,
        ),
        vision_config=dict(
            image_size=[side, side],
            patch_size=[patch_size, patch_size],
            hidden_size=16,
            num_hidden_layers=depth,
            intermediate_size=32,
            num_attention_heads=2,
            use_mean_pooling=False,
            layer_scale_init_value=0.5,
            initializer_range=0.10,
        ),
        image_token_id=90,
        downsample_ratio=0.5,
        image_seq_length=groups,
        vision_feature_layer=feature_layer,
        attn_implementation="sdpa",
    )
    model = hf.InternVLForConditionalGeneration(cfg).eval()
    ids = torch.tensor([[10] + [90] * (groups * tiles) + [12, 13]])
    return InternVL3Adapter(model), dict(
        input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(tiles, 3, side, side)
    )


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    @torch.inference_mode()
    def test_native_equivalence(self):
        for adapter, batch in [
            qwen_fixture((5, 11, 17)),
            qwen_fixture((8, 16, 24)),
            intern_fixture(-1),
            intern_fixture(-2),
        ]:
            with self.subTest(type=type(adapter).__name__, depth=len(adapter.blocks)):
                report = adapter.equivalence_test(batch)
                for key in ("max_abs_logit_error", "cached_step_max_abs_error"):
                    self.assertEqual(report[key], 0.0)

    @torch.inference_mode()
    def test_qwen_sync(self):
        a, b = qwen_fixture()
        self.assertTrue(a.synchronization_test(b)["deepstack_values_verified"])

    @torch.inference_mode()
    def test_qwen_single_stage_cache_and_deepstack(self):
        for taps in ((5, 11, 17), (8, 16, 24)):
            adapter, batch = qwen_fixture(taps)
            for target in taps[1:]:
                for cached in (True, False):
                    with self.subTest(taps=taps, target=target, cached=cached):
                        self.check_delayed_pruning(adapter, batch, target, cached)

    def check_delayed_pruning(self, adapter, batch, target, cached):
        total = adapter.grid(batch).groups
        taps = tuple(adapter.taps)
        choose = Selection.choose
        visits, reads, scores, kept = [], [], {}, {}
        tap_outputs, text = {}, {}

        def trace(selection, layer, lucid, grouped):
            visits.append(layer)

            def features():
                reads.append(layer)
                x = grouped()
                # Independent reference from the actual layer's group embeddings.
                _, _, vh = torch.linalg.svd(x[0], full_matrices=False)
                scores[layer] = scorers.residual_norm(x[0], vh[0])
                return x

            result = choose(selection, layer, lucid, features)
            kept[layer] = selection.ids[0].clone()
            return result

        def capture_tap(layer):
            def save(module, args, output):
                tap_outputs[layer] = output

            return save

        with ExitStack() as hooks:
            for layer, merger in adapter.taps.items():
                hooks.callback(merger.register_forward_hook(capture_tap(layer)).remove)
            hooks.callback(
                adapter.text.register_forward_pre_hook(
                    lambda mod, args, kwargs: text.update(kwargs), with_kwargs=True
                ).remove
            )
            hooks.enter_context(patch.object(Selection, "choose", trace))
            hooks.enter_context(patch.object(Grid, "gradient", side_effect=AssertionError))
            hooks.enter_context(patch.object(scorers, "spatial_order", side_effect=AssertionError))
            method = Method(
                "isolated",
                "clearexit_v2",
                ((target, 0.5),),
                use_early_window=cached,
                use_grad=False,
                use_anchors=False,
                min_tokens=0,
                snap_32=False,
            )
            state = adapter.prefill(batch, method)
        scored_layer = taps[0] if cached else target
        self.assertEqual(visits, [taps[0], target])
        self.assertEqual(reads, [scored_layer])
        self.assertEqual(kept[taps[0]].tolist(), list(range(total)))
        expected = scores[scored_layer].argsort(descending=True)[: total // 2].sort().values
        self.assertEqual(kept[target].tolist(), expected.tolist())
        self.assertEqual(state.groups, len(expected))
        for layer, injected in zip(taps, text["deepstack_visual_embeds"], strict=True):
            raw = tap_outputs[layer]
            self.assertEqual(len(raw), total if layer <= target else len(expected))
            aligned = raw[expected] if layer <= target else raw
            self.assertTrue(torch.equal(injected, aligned), layer)
        ids = batch["input_ids"][0]
        slots = (ids != adapter.image_id).nonzero().flatten()
        image_slots = (ids == adapter.image_id).nonzero().flatten()
        compact = torch.cat((slots, image_slots[expected])).sort().values
        self.assertTrue(torch.equal(text["position_ids"], adapter.original_positions(batch)[..., compact]))
        self.assertTrue(torch.equal(text["visual_pos_masks"], ids[None, compact] == adapter.image_id))

    @torch.inference_mode()
    def test_post_plateau_skips_selection_and_matches_native(self):
        for adapter, batch in (qwen_fixture(), intern_fixture(tiles=4)):
            grid = adapter.grid(batch)
            total = grid.groups * grid.tiles
            ref = adapter.prefill(batch, Method("full"), all_logits=True)
            token = ref.logits[:, -1].argmax(-1)
            mask = torch.nn.functional.pad(ref.mask, (0, 1), value=1)
            ref_next, _ = adapter.decode_step(token, ref.cache, mask, ref.next_position)
            with (
                patch("exp_v2.adapters.post_indices", side_effect=AssertionError("Ranked a full grid")),
                patch.object(adapter, "native_features", side_effect=AssertionError("Compacted a full grid")),
            ):
                for kind in sorted(scorers.POST):
                    method = Method(kind, kind, ((len(adapter.blocks) - 1, 0.50),), min_tokens=256)
                    with self.subTest(adapter=type(adapter).__name__, kind=kind):
                        phases = []
                        state = adapter.prefill(batch, method, all_logits=True, mark=phases.append)
                        self.assertEqual(phases, ["vision_start", "vision_end", "llm_start"])
                        self.assertEqual(state.groups, total)
                        self.assertEqual((ref.logits - state.logits).abs().max().item(), 0.0)
                        next_logits, _ = adapter.decode_step(token, state.cache, mask, state.next_position)
                        self.assertEqual((ref_next - next_logits).abs().max().item(), 0.0)

    @torch.inference_mode()
    def test_post_plateau_preserves_zero_deepstack(self):
        adapter, batch = qwen_fixture()
        total = adapter.grid(batch).groups
        method = Method(
            "zero", "geoprune", ((len(adapter.blocks) - 1, 0.5),), min_tokens=256, deepstack_mode="zero"
        )
        with ExitStack() as hooks:
            taps = []

            def capture(module, args, kwargs):
                taps.extend(kwargs["deepstack_visual_embeds"])

            hooks.callback(adapter.text.register_forward_pre_hook(capture, with_kwargs=True).remove)
            hooks.enter_context(patch("exp_v2.adapters.post_indices", side_effect=AssertionError))
            state = adapter.prefill(batch, method)
        self.assertEqual(state.groups, total)
        self.assertEqual(len(taps), len(adapter.taps))
        for tap in taps:
            self.assertEqual(len(tap), total)
            self.assertEqual(tap.count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_post_adaptive_multitile_budget(self):
        adapter, batch = intern_fixture(tiles=3, side=40, depth=2)
        # 300 groups. A 256-token image floor rounds each tile from 86 to 96.
        clear = Method("clear", "clearexit_v2", ((adapter.lucid, 0.5),), min_tokens=256)
        expected = adapter.prefill(batch, clear).groups
        self.assertEqual(expected, 288)
        for kind in sorted(scorers.POST):
            method = replace(clear, name=kind, scorer=kind)
            with patch("exp_v2.adapters.post_indices", wraps=scorers.post_indices) as rank:
                self.assertEqual(adapter.prefill(batch, method).groups, expected)
                rank.assert_called_once()
                scorer, groups, count = rank.call_args.args
                self.assertEqual((scorer, len(groups), count), (kind, 300, expected))

    @torch.inference_mode()
    def test_all_scorers(self):
        for adapter, batch in (qwen_fixture(), intern_fixture(-1), intern_fixture(-2)):
            grid = adapter.grid(batch)
            total = grid.groups * grid.tiles
            for name in sorted(scorers.EARLY | scorers.POST | {"previt_grad"}):
                stages = ((adapter.lucid, 0.75), (adapter.lucid + 1, 0.35))
                if name in scorers.POST:
                    stages = ((len(adapter.blocks) - 1, 0.35),)
                if name == "previt_grad":
                    stages = ((-1, 0.35),)
                m = Method(name, name, stages, min_tokens=0, snap_32=False)
                with self.subTest(family=type(adapter).__name__, method=name):
                    lengths = []

                    def capture(module, args, kwargs, out):
                        lengths.append(tuple(out.shape[:-1]))

                    handle = adapter.blocks[0].register_forward_hook(capture, with_kwargs=True)
                    try:
                        state = adapter.prefill(batch, m, all_logits=True)
                    finally:
                        handle.remove()
                    expected = (
                        math.ceil(total * 0.35)
                        if name in scorers.POST
                        else grid.tiles * math.ceil(grid.groups * 0.35)
                    )
                    first_groups = math.ceil(grid.groups * 0.35) if name == "previt_grad" else grid.groups
                    first_shape = (
                        (first_groups * 4,)
                        if isinstance(adapter, Qwen3VLAdapter)
                        else (grid.tiles, first_groups * 4 + 1)
                    )
                    self.assertEqual(lengths, [first_shape])
                    self.assertEqual(state.groups, expected)
                    self.assertEqual(
                        state.logits.shape, (1, batch["input_ids"].numel() - total + expected, 96)
                    )
                    self.assertTrue(state.logits.isfinite().all())
                    self.assertEqual(state.next_position, adapter.original_positions(batch).max() + 1)

    @torch.inference_mode()
    def test_intern_shuffle_and_positions(self):
        a, b = intern_fixture()
        grid = a.grid(b)
        original = torch.arange(grid.groups * 4 * 3).view(1, 2 * grid.height, 2 * grid.width, 3)
        native = a.core.pixel_shuffle(original).reshape(grid.groups, 12)
        grouped = original.reshape(-1, 3)[patch_indices(grid, "cpu") - 1].reshape_as(native)
        self.assertTrue(torch.equal(native, grouped))
        m = Method("uniform", "vit_uniform", ((5, 0.75), (6, 0.35)), min_tokens=0, snap_32=False)
        capture = {}

        def inspect_text(module, args, kwargs):
            capture.update(kwargs)

        h = a.text.register_forward_pre_hook(inspect_text, with_kwargs=True)
        try:
            state = a.prefill(b, m)
        finally:
            h.remove()
        ids = torch.arange(grid.groups)
        for k in (48, 23):
            ids = ids[scorers.spatial_order(grid, ids)[:k]].sort().values
        positions = torch.cat((torch.tensor([0]), ids + 1, ids + 65, torch.tensor([129, 130])))
        self.assertTrue(torch.equal(capture["position_ids"][0], positions))
        self.assertEqual(state.groups, 46)

    @torch.inference_mode()
    def test_intern_native_tile_geometry(self):
        adapter, batch = intern_fixture(side=448, patch_size=14, depth=24)
        adapter.model.to(torch.bfloat16)
        self.assertLess(adapter.equivalence_test(batch)["max_abs_logit_error"], 1e-3)
        for method in (
            Method("previt", "previt_grad", ((-1, 0.35),)),
            Method("v2", "clearexit_v2", ((5, 0.75), (11, 0.50), (17, 0.35))),
        ):
            state = adapter.prefill(batch, method)
            self.assertEqual(state.groups, 192)  # Two tiles, 96 groups each.
            self.assertTrue(state.logits.isfinite().all())

    def test_cache_and_budget(self):
        g = Grid(10, 10, 1)
        method = Method("v2", "clearexit_v2", ((2, 0.8), (4, 0.5)), min_tokens=0, snap_32=False)
        state = Selection(g, method, torch.randn(400, 3))
        with patch.object(scorers, "spectrum", wraps=scorers.spectrum) as sp:
            state.choose(2, 2, lambda: torch.randn(1, 100, 16))
            state.choose(4, 2, lambda: self.fail("Cached method read collapsed layer"))
            self.assertEqual(sp.call_count, 1)
        self.assertEqual(state.ids.shape, (1, 50))
        self.assertEqual(replace(method, min_tokens=192, snap_32=True).count(256, 0.35, 2), 96)
        self.assertEqual(replace(method, min_tokens=192, snap_32=True).count(80, 0.35), 80)

    def test_sobel_layouts(self):
        grid = Grid(3, 5, 2, 2)
        rgb = torch.rand(1, 3, 12, 20)
        packed = rgb.reshape(3, 3, 2, 2, 5, 2, 2).permute(1, 4, 2, 5, 0, 3, 6)
        packed = packed.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(60, -1)
        torch.testing.assert_close(grid.gradient(packed), grid.gradient(rgb))
        self.assertTrue(torch.equal(grid.gradient(packed), grid.gradient(packed).clamp_min(0)))


if __name__ == "__main__":
    unittest.main()
