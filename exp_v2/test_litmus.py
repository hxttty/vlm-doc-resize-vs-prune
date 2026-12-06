"""Offline litmus tests using native HF Qwen SDPA, the vendored selector and temporary checkpoints."""

import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers as hf
from PIL import Image, ImageDraw
from tokenizers import Tokenizer
from tokenizers.models import BPE

from . import analyze_results, litmus_suite as lit
from .adapters import Qwen3VLAdapter
from .checkpoints import ResumeMismatch, freeze, read, write
from .datasets_eval import Sample, sample_manifest
from .scorers import Method, Selection, post_indices
from .spectral_audit import auc
from .test_adapters import qwen_fixture


def real_processor():
    names = ["<unk>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>", "x", "<|endoftext|>"]
    tokenizer = hf.Qwen2TokenizerFast(tokenizer_object=Tokenizer(BPE(dict(zip(names, range(len(names)))), [])),
                                      additional_special_tokens=names[1:5])
    ip = hf.Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                  size=dict(shortest_edge=65536, longest_edge=32 * 32 * 2048),
                                  image_mean=[0.5] * 3, image_std=[0.5] * 3)
    return hf.Qwen3VLProcessor(image_processor=ip, video_processor=hf.Qwen3VLVideoProcessor(),
                               tokenizer=tokenizer, chat_template="<|vision_start|><|image_pad|><|vision_end|>x")


def ramp(values):
    return torch.tensor(values, dtype=torch.float).repeat_interleave(4).unsqueeze(-1)


def red_page():
    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((64, 0, 127, 127), fill="red")
    draw.rectangle((32, 96, 159, 159), fill=(130, 160, 80))
    return image


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(42)
        original, cls.batch = qwen_fixture((5, 11, 17))
        cls.a = lit.LitmusAdapter(original.model)
        cls.processor = real_processor()
        # Production pixel normalization expects 16x16 patches and two temporal frames.
        cfg = copy.deepcopy(original.model.config)
        cfg.vision_config.patch_size = 16
        cfg.image_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id, cfg.video_token_id = 2, 1, 3, 4
        cls.p = lit.LitmusAdapter(hf.Qwen3VLForConditionalGeneration(cfg).to(torch.bfloat16).eval(), cls.processor)
        cls.mode = lit.pixel_backend(cls.p)["mode"]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_resize_never_exceeds_original_and_adaptive_floor(self):
        for h, w in ((1, 1), (1, 157), (8, 8), (16, 16), (17, 16), (3, 97), (18, 31),
                     (32, 64), (99, 117), (128, 128)):
            for adaptive in (False, True):
                with self.subTest(h=h, w=w, adaptive=adaptive):
                    rh, rw = lit.resize_grid(h, w, adaptive)
                    n = h * w
                    target = min(n, max(256, 32 * math.ceil(n / 64))) if adaptive else math.ceil(n / 2)
                    self.assertTrue(1 <= rh <= h and 1 <= rw <= w)
                    self.assertLessEqual(abs(rh * rw - target), max(1, math.ceil(0.1 * target)))
                    if adaptive:
                        self.assertGreaterEqual(rh * rw, min(256, n))
                        if n <= 256:
                            self.assertEqual((rh, rw), (h, w))
        with self.assertRaises(ValueError):
            lit.resize_grid(0, 7)

    @torch.inference_mode()
    def test_resize_real_processor_grid_metadata_and_plateau(self):
        for size in ((51, 37), (512, 512), (787, 901), (2200, 1600)):
            with self.subTest(size=size), Image.new("RGB", size) as im:
                inputs = lit.SampleInputs(self.p, im, "Read x.")
                native, _ = inputs.original()
                g = self.p.grid(native)
                self.assertEqual(lit.original_grid(self.processor, im), (g.height, g.width))
                for adaptive in (False, True):
                    batch, original, ms = inputs.resized(adaptive)
                    grid = self.p.grid(batch)
                    self.assertEqual(original, g.groups)
                    self.assertEqual((grid.height, grid.width), lit.resize_grid(g.height, g.width, adaptive))
                    self.assertEqual(int((batch["input_ids"] == self.p.image_id).sum()), grid.groups)
                    self.assertGreaterEqual(ms["preprocess_ms"], ms["resize_ms"])
                    if adaptive and original <= 256:
                        self.assertIs(batch, native)
                        self.assertEqual(ms["resize_ms"], 0.0)
                    if size == (51, 37) and not adaptive:
                        self.assertLess(grid.groups, 64)  # Processor default minimum must not upsample it back.

    @torch.inference_mode()
    def test_uniform_grid_spread_counts_and_block_schedule(self):
        a, b = self.a, self.batch
        grid = a.grid(b)
        lengths = []
        with contextlib.ExitStack() as hooks:
            for block in a.blocks:
                hooks.callback(block.register_forward_hook(lambda m, args, out: lengths.append(len(out))).remove)
            merged, deep, ids = a.pruned_features(b, grid, lit.UNIFORM)
        self.assertEqual(lit.UNIFORM.stages, ((5, 0.8), (11, 0.5)))
        self.assertEqual(lengths, [320] * 6 + [256] * 6 + [160] * 12)
        self.assertTrue(torch.equal(ids, ids.unique(sorted=True)))
        self.assertTrue(all(len(t) == 40 for t in [merged, *deep]))
        # Half of an even rectangular lattice is a 2-D checkerboard, not alternating flat IDs.
        row, col = ids // grid.width, ids % grid.width
        self.assertEqual(int(((row + col) % 2).unique().numel()), 1)
        self.assertEqual(torch.bincount(row).tolist(), [5] * 8)
        self.assertEqual(torch.bincount(col).tolist(), [4] * 10)
        self.assertTrue(torch.equal(ids, a.pruned_features(b, grid, lit.UNIFORM)[2]))

    @torch.inference_mode()
    def test_random_seed_nested_ids_deepstack_and_mrope(self):
        a, b = self.a, self.batch
        grid = a.grid(b)
        ref = torch.Generator().manual_seed(2026 + 19)
        first = torch.randperm(80, generator=ref)[:64].sort().values
        second = torch.randperm(64, generator=ref)[:40].sort().values
        expected = first[second]
        tap_outputs, text, lengths = {}, {}, []
        def record(layer):
            def hook(module, args, out):
                tap_outputs[layer] = out.clone()
            return hook
        with contextlib.ExitStack() as stack:
            for i, tap in a.taps.items():
                stack.callback(tap.register_forward_hook(record(i)).remove)
            for block in a.blocks:
                stack.callback(block.register_forward_hook(lambda m, args, out: lengths.append(len(out))).remove)
            stack.callback(a.text.register_forward_pre_hook(
                lambda m, args, kwargs: text.update(kwargs), with_kwargs=True).remove)
            state = a.prefill(dict(b, _sample_idx=19), lit.RANDOM)
        self.assertEqual(state.groups, 40)
        self.assertEqual(lengths, [320] * 6 + [256] * 6 + [160] * 12)
        for injected, ref_tap in zip(text["deepstack_visual_embeds"],
                                     (tap_outputs[5][expected], tap_outputs[11][second], tap_outputs[17]), strict=True):
            self.assertTrue(torch.equal(injected, ref_tap))
        slots = (b["input_ids"][0] == a.image_id).nonzero().flatten()
        kept = b["input_ids"][0] != a.image_id
        kept[slots[expected]] = True
        self.assertTrue(torch.equal(text["position_ids"], a.original_positions(b)[..., kept]))
        for index in (19, 19, 20):
            actual = a.pruned_features(dict(b, _sample_idx=index), grid, lit.RANDOM)[2]
            self.assertEqual(torch.equal(actual, expected), index == 19)

    @torch.inference_mode()
    def test_geoprune_sees_block_output_and_physically_shrinks_merger(self):
        a, b = self.a, self.batch
        grid = a.grid(b)
        raw, merged_inputs = [], []
        handle = a.blocks[-1].register_forward_hook(lambda m, args, out: raw.append(out))
        try:
            full, original_deep = a.native_features(b)
        finally:
            handle.remove()
        expected = post_indices("geoprune", raw[0].float().reshape(80, 4, -1).mean(1), 40)
        h = a.visual.merger.norm.register_forward_pre_hook(lambda m, args: merged_inputs.append(len(args[0])))
        try:
            merged, deep, ids = a.pruned_features(b, grid, lit.PRE)
        finally:
            h.remove()
        self.assertEqual(merged_inputs, [160])
        self.assertTrue(torch.equal(ids, expected))
        torch.testing.assert_close(merged, full[expected])
        for d, original in zip(deep, original_deep, strict=True):
            self.assertTrue(torch.equal(d, original[expected]))
        self.assertEqual(a.prefill(b, lit.PRE).groups, a.prefill(b, lit.POST).groups)
        self.assertEqual(len(a.visual.merger._forward_pre_hooks), 0)
        with patch("exp_v2.litmus_suite.post_indices", side_effect=RuntimeError("rank error")):
            with self.assertRaisesRegex(RuntimeError, "rank error"):
                a.pruned_features(b, grid, lit.PRE)
        self.assertEqual(len(a.visual.merger._forward_pre_hooks), 0)

    def test_geo_auc_multiple_ranks_ties_and_missing_class(self):
        gen = torch.Generator().manual_seed(39)
        for shape in ((11, 5), (9, 16)):
            x = torch.randn(shape, generator=gen)
            fg = torch.arange(len(x)) % 3 == 0
            bg = ~fg
            result = lit.geo_space_auc(x, fg, bg)
            _, _, v = torch.linalg.svd(x.double(), full_matrices=False)
            for k in range(1, min(shape)):
                rank = v[:k]
                scores = (x.double() - (x.double() @ rank.T) @ rank).norm(dim=-1)
                self.assertAlmostEqual(result["topk_auc"][str(k)], auc(scores, fg, bg), places=6)
            self.assertEqual(result["top1_auc"], result["topk_auc"]["1"])
            self.assertIsNone(lit.geo_space_auc(x, fg & False, bg)["top1_auc"])
        ties = lit.geo_space_auc(torch.zeros(4, 3), torch.tensor([0, 1]), torch.tensor([2, 3]))
        self.assertEqual(ties["top1_auc"], 0.5)
        self.assertEqual(ties["topk_auc"]["2"], 0.5)

    @torch.inference_mode()
    def test_audit_uses_24_seeded_masks_three_spaces_and_archived_hash(self):
        image = red_page()
        mask = Image.new("RGB", image.size, "black")
        ImageDraw.Draw(mask).rectangle((32, 32, 63, 63), fill="white")
        rec = dict(image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                   groups=64, foreground=1, background=63)
        def fixture(seed):
            return image.copy(), mask.copy()
        with tempfile.TemporaryDirectory() as tmp:
            reference, output = Path(tmp) / "reference.json", Path(tmp) / "audit.json"
            write(reference, {"images": {str(seed): rec for seed in range(42, 66)}})
            with patch.object(lit, "audit_page", side_effect=fixture) as gen:
                stat = lit.space_audit(self.p, output, reference)
                self.assertEqual([c.args[0] for c in gen.call_args_list], list(range(42, 66)))
                self.assertEqual(stat, {"ok": 24, "requested": 24})
                lit.space_audit(self.p, output, reference)
                self.assertEqual(gen.call_count, 24)
            audit = read(output)
            self.assertEqual(set(audit["means"]), {"pre_merger_raw", "pre_merger_norm", "post_merger"})
            with patch.object(lit, "audit_page", side_effect=fixture):
                write(reference, {"images": {"42": dict(rec, image_sha256="changed")}})
                with self.assertRaisesRegex(ValueError, "differs from night-01"):
                    lit.space_audit(self.p, output, reference)
        mask.close()
        image.close()

    @torch.inference_mode()
    def test_real_vendor_selector_legacy_or_native_bridge_and_cached_decode(self):
        a = self.p
        with red_page() as im:
            inputs = lit.SampleInputs(a, im, "x")
            batch, _ = inputs.original()
            pixel = lit.pixel_library()
            norm = pixel.normalize_pixel_values_for_selector(batch["pixel_values"])
            for tau in (0.0, 0.55):
                kept = lit.pixel_indices(norm, batch["image_grid_thw"], tau)
                self.assertTrue(0 < len(kept) < a.grid(batch).groups)
                patches, = pixel.merged_indices_to_patch_indices([kept], 4, a.device)
                # Independent reference through the original overnight pre-ViT path.
                # Only its selection IDs are supplied from the official predictor.
                def select(s, layer, lucid, grouped):
                    s.ids = kept[None]
                    return s.ids
                budget = Method("oracle", "previt_grad", ((-1, (len(kept) - 0.25) / 64),),
                                min_tokens=0, snap_32=False)
                with patch.object(Selection, "choose", select):
                    ref = Qwen3VLAdapter(a.model).prefill(batch, budget, all_logits=True)
                with lit.pixel_patch(a, self.mode):
                    prepared = dict(batch, _pixel_patches=patches)
                    out = a.native(prepared, all_logits=True)
                    cand = a.full_state(prepared, out, a.grid(batch))
                    if self.mode == "official_hf":
                        # Run the upstream conditional-generation wrapper itself, with selection inside forward.
                        with patch.object(pixel, "_orig_cg_forward", type(a.model).forward), patch.dict(
                            os.environ, PIXELPRUNE_ENABLED="true", PIXELPRUNE_METHOD="pred_2d",
                            PIXELPRUNE_METRIC="max", PIXELPRUNE_ANCHORED="true", PIXELPRUNE_THRESHOLD=str(tau)
                        ):
                            official = pixel._cg_forward(a.model, **batch, use_cache=True, logits_to_keep=0)
                        torch.testing.assert_close(cand.logits, official.logits, rtol=0, atol=0)
                if self.mode == "official_hf":
                    # Same weights and exact upstream logits also validate the 5.x adapter on
                    # an installation where both vision protocols can actually run.
                    with lit.pixel_patch(a, "native_hf_bridge"):
                        bridged = a.native(prepared, all_logits=True)
                    torch.testing.assert_close(bridged.logits, official.logits, rtol=0, atol=0)
                torch.testing.assert_close(cand.logits, ref.logits, rtol=0, atol=0)
                self.assertTrue(torch.equal(cand.mask, ref.mask))
                self.assertEqual(cand.next_position.item(), ref.next_position.item())
                token = ref.logits[:, -1].argmax(-1)
                def decode(st):
                    return a.decode_step(token, st.cache, F.pad(st.mask, (0, 1), value=1), st.next_position)[0]
                torch.testing.assert_close(decode(cand), decode(ref), rtol=0, atol=0)
            self.assertEqual(lit.pixel_equivalence(a, batch, self.mode)["max_abs_logit_error"], 0.0)
            self.assertNotIn("forward", vars(a.visual))
            self.assertNotIn("get_image_features", vars(a.core))

    @torch.inference_mode()
    def test_all_six_methods_keep_schema_native_timing_and_processor_boundary(self):
        a = self.p
        required = {"prediction", "score", "original_tokens", "kept_tokens", "kept_ratio", "model_ttft_ms",
                    "prefill_wall_ms", "vit_ms", "llm_prefill_ms", "generation_wall_ms", "generated_tokens",
                    "peak_vram_mib", "preprocess_ms"}
        with red_page() as im:
            inputs = lit.SampleInputs(a, im, "x")
            in_timer = False
            run = a.run_prepared
            predictor = lit.pixel_indices
            def timed(*args, **kwargs):
                nonlocal in_timer
                in_timer = True
                try:
                    return run(*args, **kwargs)
                finally:
                    in_timer = False
            def guarded(*args):
                self.assertFalse(in_timer, "Pixel selection ran inside pure-model TTFT")
                return predictor(*args)
            with patch.object(a, "run_prepared", timed), patch.object(lit, "pixel_indices", guarded):
                for method in lit.METHODS:
                    with self.subTest(method=method.name):
                        cell = lit.evaluate_method(inputs, method, 7, 0.4, self.mode, max_new_tokens=2)
                        self.assertTrue((required - {"score"}) <= cell.keys())
                        self.assertEqual(cell["orig_tokens"], cell["original_tokens"])
                        self.assertEqual(cell["original_tokens"], 64)
                        self.assertAlmostEqual(cell["kept_ratio"], cell["kept_tokens"] / 64)
                        self.assertGreater(cell["model_ttft_ms"], 0)
                        self.assertGreater(cell["preprocess_ms"], 0)
                        if method.name == lit.RANDOM.name:
                            self.assertEqual(cell["random_seed"], 2033)
                        if method.name in (lit.PIXEL0, lit.PIXEL50):
                            self.assertEqual(cell["tau"], 0.0 if method.name == lit.PIXEL0 else 0.4)
                            self.assertGreater(cell["selector_ms"], 0)
                        elif method.name == lit.ADAPT:
                            self.assertEqual(cell["kept_tokens"], 64)
                            self.assertEqual(cell["resize_ms"], 0.0)
                        else:
                            self.assertLessEqual(abs(cell["kept_tokens"] - 32), 3)
        self.assertNotIn("forward", vars(a.visual))


    @torch.inference_mode()
    def test_stage_entry_point_samples_scores_and_resumes_all_six(self):
        with tempfile.TemporaryDirectory() as tmp, red_page() as page, contextlib.ExitStack() as stack:
            out = Path(tmp) / "run"
            samples = [Sample(str(500 - i), f"What is item {i}?\nAnswer with just the answer.", ["x"],
                              "fixture", "", page, hashlib.sha256(page.tobytes()).hexdigest()) for i in range(24)]
            source = dict(repo="fixture", config=None, split="validation", fingerprint="f",
                          requested=24, loaded=24)
            manifest = dict(seed=42, requested=24, repo="fixture", config=None, split="validation",
                            fingerprint="f", rows=sample_manifest(samples))
            for name, stage in ((lit.NIGHT, lit.MAIN), (lit.ADDON, "qwen3_4b_plateau_fair")):
                write(Path(tmp) / name / stage / "DocVQA/manifest.json", manifest)
            stack.enter_context(patch.object(lit, "reference", lambda run, rel: Path(tmp) / run / rel))
            stack.enter_context(patch.object(lit, "BENCHMARKS", {"DocVQA": 24}))
            load = stack.enter_context(patch.object(lit, "load_samples", return_value=(samples, source)))
            score = stack.enter_context(patch.object(lit, "score_answer", wraps=lit.score_answer))
            stack.enter_context(patch.object(self.p.model.generation_config, "eos_token_id", list(range(96))))
            args = SimpleNamespace(out_dir=out, parts=("litmus_eval",))
            env = dict(model=lit.CATALOG[lit.MAIN].model, transformers=hf.__version__)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(lit.run_stage(args, lit.MAIN, self.p, env, {}), "complete")
                self.assertEqual(lit.run_stage(args, lit.MAIN, self.p, env, {}), "complete")
            self.assertTrue(all(c.args == ("DocVQA", 24, 42) for c in load.call_args_list))
            self.assertEqual(score.call_count, 6 * 24)
            folder = out / lit.MAIN
            self.assertEqual(read(folder / "stage.json")["warmup_errors"], {})
            self.assertEqual(read(folder / "configuration.json")["pixelprune"]["mode"], self.mode)
            records = analyze_results.load_source(folder / "DocVQA/manifest.json", lit.MAIN, "qwen3_4b",
                                                  [m.name for m in lit.METHODS])
            self.assertEqual(len(records.rows), 24)
            self.assertTrue(all(len(cells) == 24 for cells in records.methods.values()))
            tau = read(folder / "DocVQA/pixelprune_calibration.json")["tau"]
            self.assertEqual(set(records.methods), {m.name for m in lit.METHODS})
            for shard in (folder / "DocVQA").glob("predictions_*.json"):
                for cells in read(shard).values():
                    self.assertEqual(cells[lit.PIXEL50]["tau"], tau)
                    self.assertEqual(cells[lit.PIXEL0]["tau"], 0.0)


class PixelTests(unittest.TestCase):
    def test_official_import_normalization_tau_units_and_anchored_path(self):
        from exp_v2.litmus_suite import pixel_indices, pixel_library
        lib = pixel_library()
        self.assertTrue(Path(lib.__file__).resolve().is_relative_to(lit.VENDOR))
        frame = torch.zeros(16, 3, 2, 16, 16)
        frame[:, :, 0] = -0.5
        frame[:, :, 1] = 1.0
        self.assertTrue((lib.normalize_pixel_values_for_selector(frame.flatten(1)) == 0.25).all())
        thw = torch.tensor([[1, 2, 8]])
        with patch.dict(os.environ, PIXELPRUNE_METHOD="random", PIXELPRUNE_ANCHORED="false"):
            self.assertEqual(pixel_indices(ramp([0, 0, 1, 1]), thw, 0).tolist(), [0, 2])
            self.assertEqual(pixel_indices(ramp([0, .09, .18, .27]), thw, .10).tolist(), [0, 2])
        with self.assertRaises(ValueError):
            pixel_indices(ramp([0]), torch.tensor([[1, 2, 2]]), 1.01)

    def test_calibration_exact_macro_retention_and_unreachable_endpoints(self):
        pages = [(str(i), ramp([0, .2, .4, .6, .8, 1]), torch.tensor([[1, 2, 12]])) for i in range(24)]
        chosen = lit.calibrate_tau(pages)
        self.assertGreater(chosen["tau"], 0)
        self.assertAlmostEqual(chosen["mean_retention"], .5)
        self.assertEqual(chosen["status"], "bracketed")
        self.assertEqual([x["id"] for x in chosen["samples"]], [str(i) for i in range(24)])
        for row, (_, p, g) in zip(chosen["samples"], pages, strict=True):
            self.assertEqual(row["kept_tokens"], len(lit.pixel_indices(p, g, chosen["tau"])))
        one = [("tiny", ramp([0]), torch.tensor([[1, 2, 2]]))]
        upper = lit.calibrate_tau(one)
        self.assertEqual((upper["status"], upper["tau"]), ("at_maximum_tau", 1.0))
        flat = [("flat", ramp([0] * 4), torch.tensor([[1, 4, 4]]))]
        result = lit.calibrate_tau(flat)
        self.assertEqual(result["status"], "at_minimum_tau")
        self.assertGreater(result["tau"], 0)
        mixed = lit.calibrate_tau(one + flat)
        self.assertEqual(mixed["mean_retention"], (1 + .25) / 2)

    def test_scoped_patch_restores_classes_instances_globals_environment_on_exception(self):
        class MockVision:
            def forward(self): pass
        class MockCore:
            rope_deltas = None
            def forward(self): pass
            def get_image_features(self): pass
        class MockConditional:
            def forward(self): pass
        lib = lit.pixel_library()
        orig = {k: v for k, v in vars(lib).items() if k.startswith("_orig_")}
        classes = [MockVision, MockCore, MockConditional]
        class_dicts = [dict(vars(c)) for c in classes]
        a = SimpleNamespace(core=MockCore(), visual=MockVision(), model=MockConditional())
        other = MockVision()
        custom = object()
        a.core.get_image_features = custom
        for mode in ("official_hf", "native_hf_bridge"):
            with patch.dict(os.environ, PIXELPRUNE_VIT_LAYER="4", PIXELPRUNE_LOG_FILE="example.jsonl"):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    with lit.pixel_patch(a, mode):
                        self.assertEqual(a.pixel_backend, mode)
                        self.assertIs(a.core.get_image_features.__func__, lib._model_get_image_features)
                        self.assertIs(other.forward.__func__, MockVision.forward)
                        self.assertEqual(os.environ["PIXELPRUNE_LOG_FILE"], "")
                        raise RuntimeError("injected")
                self.assertEqual(os.environ["PIXELPRUNE_VIT_LAYER"], "4")
                self.assertEqual(os.environ["PIXELPRUNE_LOG_FILE"], "example.jsonl")
            self.assertEqual(vars(a.core), {"get_image_features": custom})
            self.assertEqual(vars(a.visual), {})
            self.assertFalse(hasattr(a, "pixel_backend"))
            self.assertEqual([dict(vars(c)) for c in classes], class_dicts)
            self.assertEqual(orig, {k: v for k, v in vars(lib).items() if k.startswith("_orig_")})


class RooflineAndCheckpointTests(unittest.TestCase):
    def test_knee_uses_strict_batch_specific_threshold_and_no_crossing(self):
        rows = [dict(batch_size=b, K=k, median_ms=t) for b, series in
                [(1, ((32, 100), (64, 105), (96, 105.1))), (2, ((32, 80), (64, 76), (96, 84)))]
                for k, t in series]
        knees = lit.knee_summary(rows[::-1])["batches"]
        self.assertEqual(knees["1"]["K_knee"], 96)
        self.assertEqual(knees["1"]["last_plateau_K"], 64)
        self.assertIsNone(knees["2"]["K_knee"])
        self.assertEqual(knees["2"]["last_plateau_K"], 96)
        with self.assertRaisesRegex(ValueError, "32-token baseline"):
            lit.knee_summary([dict(batch_size=2, K=64, median_ms=1.0)])

    def test_sweep_uses_fresh_prefills_events_and_resumes_points(self):
        class Event:
            def __init__(self, enable_timing):
                assert enable_timing
            def record(self): pass
            def synchronize(self): pass
            def elapsed_time(self, other):
                return 1.0
        calls = []
        def text(**kwargs):
            embeds = kwargs["inputs_embeds"]
            b, length, _ = embeds.shape
            calls.append((b, length - 40))
            self.assertIs(kwargs["use_cache"], True)
            self.assertNotIn("past_key_values", kwargs)
            self.assertEqual(embeds.dtype, torch.bfloat16)
            self.assertEqual(kwargs["position_ids"].shape, (3, b, length))
            self.assertEqual(int(kwargs["visual_pos_masks"].sum()), b * (length - 40))
            for d in kwargs["deepstack_visual_embeds"]:
                self.assertEqual(d.size(), (b * (length - 40), 2))
            return SimpleNamespace(last_hidden_state=embeds)
        def head(hidden):
            self.assertEqual(hidden.shape[1], 1)
            return hidden
        adapter = SimpleNamespace(text=text, device=torch.device("cpu"), taps=(5, 11, 17),
                                  model=SimpleNamespace(lm_head=head, config=SimpleNamespace(
                                      text_config=SimpleNamespace(hidden_size=2))))
        with tempfile.TemporaryDirectory() as tmp, patch.object(torch.cuda, "Event", Event):
            path = Path(tmp)
            lit.roofline(adapter, path)
            with (path / "roofline_batch_sweep.csv").open(newline="") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(len(table), 54)
            for row in table:
                b, k = int(row["batch_size"]), int(row["K"])
                self.assertEqual(calls.count((b, k)), 13)
                self.assertEqual(int(row["total_tokens"]), b * (k + 40))
                self.assertEqual(float(row["iqr_ms"]), 0.0)
            self.assertTrue((path / "roofline_knee_summary.json").is_file())
            calls.clear()
            lit.roofline(adapter, path)
            self.assertEqual(calls, [])

    def test_manifests_require_byte_equivalent_source_and_ordered_prefix(self):
        samples = [Sample(str(i), "Read x.", ["x"], "test", "", b"fixture", f"sha{i}") for i in (81, 4, 96)]
        source = dict(repo="org/test", config=None, split="test", fingerprint="fingerprint")
        base = dict(seed=42, requested=3, **source, rows=sample_manifest(samples))
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{name}.json" for name in (lit.NIGHT, lit.ADDON)]
            for path in paths:
                write(path, base)
            manifest = lit.paired_manifest(samples, source, 3, paths)
            result = Path(tmp) / "copy"
            freeze(result, manifest)
            self.assertEqual(result.read_bytes(), paths[0].read_bytes())
            self.assertEqual(lit.paired_manifest(samples[:2], source, 2, paths)["rows"], base["rows"][:2])
            for changed in (dict(base, seed=2026), dict(base, rows=base["rows"][::-1]),
                            dict(base, rows=[dict(base["rows"][0], image_sha256="different"), *base["rows"][1:]]),
                            dict(base, fingerprint="other")):
                write(paths[1], changed)
                with self.assertRaises(ResumeMismatch):
                    lit.paired_manifest(samples, source, 3, paths)
            with self.assertRaisesRegex(ValueError, "Loaded 2/3"):
                lit.paired_manifest(samples[:2], source, 3, paths)

    def test_checkpoint_retry_partial_and_missing_shard_with_real_analysis_merge(self):
        methods = (lit.METHODS[0], lit.METHODS[1])
        src = dict(repo="fixture", config=None, split="test", fingerprint="f")
        image = Image.new("RGB", (8, 8))
        samples = [Sample(str(30 - i), f"Read {i}.", [str(i)], "", "", image, str(i)) for i in range(11)]
        manifest = dict(seed=42, requested=11, **src, rows=sample_manifest(samples))
        def cell(i):
            return dict(prediction=str(i), original_tokens=80, kept_tokens=40, kept_ratio=.5, model_ttft_ms=5.,
                        prefill_wall_ms=5.1, vit_ms=2., llm_prefill_ms=2.8, generation_wall_ms=9.,
                        generated_tokens=1, peak_vram_mib=10., preprocess_ms=.2, resize_ms=.1)
        def evaluate(inputs, method, index, tau, mode):
            if (index, method.name) == (0, methods[1].name):
                raise RuntimeError("fixture failure")
            return cell(index)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out, prior, ds = tmp / "litmus", tmp / "night", "DocVQA"
            directory = out / lit.MAIN / ds
            frozen = prior / lit.MAIN / ds
            write(frozen / "manifest.json", manifest)
            write(prior / lit.MAIN / "configuration.json", {"methods": [{"name": "full"}]})
            write(out / lit.MAIN / "configuration.json", {"methods": [{"name": m.name} for m in methods]})
            for j in (0, 10):
                write(frozen / f"predictions_{j:05d}.json", {
                    s.key: {"full": dict(cell(i), kept_tokens=80, score=1., model_ttft_ms=10.)}
                    for i, s in enumerate(samples[j:j + 10], j)})
            state = dict(model=lit.CATALOG[lit.MAIN].model, datasets={}, status="running")
            def run():
                lit.evaluate_dataset(out, lit.MAIN, ds, len(samples), methods, samples, src,
                                     manifest, state, None, None)
            with patch.object(lit, "evaluate_method", side_effect=evaluate):
                run()
            self.assertEqual(state["datasets"][ds]["status"], "partial")
            p = directory / "predictions_00000.json"
            saved = read(p)[samples[0].key][methods[0].name]
            self.assertIn("error", read(p)[samples[0].key][methods[1].name])
            # An out-of-order GCS restore claims completion while one cell and a shard are absent.
            state["datasets"][ds]["status"] = "complete"
            (directory / "predictions_00010.json").unlink()
            with patch.object(lit, "evaluate_method", side_effect=lambda a, m, i, t, b: cell(i)) as retry:
                run()
                self.assertEqual(retry.call_count, 3)
                run()
                self.assertEqual(retry.call_count, 3)
            self.assertEqual(saved, read(p)[samples[0].key][methods[0].name])
            self.assertEqual(state["datasets"][ds]["status"], "complete")
            self.assertEqual((directory / "manifest.json").read_bytes(), (frozen / "manifest.json").read_bytes())
            with (out / lit.MAIN / "metrics.csv").open(newline="") as f:
                table = list(csv.DictReader(f))
            self.assertEqual(list(table[0]), list(lit.metrics(ds, 11, methods, {})[0]))
            self.assertTrue(all(int(row["paired_n"]) == 11 for row in table))
            merged = analyze_results.report([prior, out], None)["comparisons"][lit.MAIN]["datasets"][ds]
            self.assertEqual(merged["paired_ids"], sorted(s.key for s in samples))
            self.assertEqual(merged["methods"][methods[0].name]["speedup_vs_full"], 2.0)
            self.assertEqual(merged["methods"][methods[1].name]["score"], 1.0)
            lit.summary_litmus(out, {"litmus_eval": {"status": "complete", "seconds": 60}})
            self.assertIn(lit.ADAPT, (out / "summary_litmus.md").read_text())
            bad = dict(manifest, seed=2)
            with self.assertRaises(ResumeMismatch):
                lit.evaluate_dataset(out, lit.MAIN, ds, 11, methods, samples, src, bad, state, None, None)
        image.close()

    def test_calibration_persists_ids_and_rejects_changed_manifest(self):
        samples = [SimpleNamespace(key=str(i), question="x", image=lambda: Image.new("RGB", (32, 32)))
                   for i in range(26)]
        fake = dict(pixel_values=torch.zeros(4, 1536), image_grid_thw=torch.tensor([[1, 2, 2]]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(lit, "prepare_cpu", return_value=fake) as prep:
            path = Path(tmp)
            write(path / "manifest.json", {"rows": [s.key for s in samples]})
            out = lit.calibration(SimpleNamespace(processor=None), samples, path)
            self.assertEqual([s["id"] for s in out["samples"]], [str(i) for i in range(24)])
            self.assertEqual(lit.calibration(None, samples, path), out)
            self.assertEqual(prep.call_count, 24)
            write(path / "manifest.json", {"rows": []})
            with self.assertRaises(ResumeMismatch):
                lit.calibration(None, samples, path)

    def test_geoprune_replay_checks_twenty_archived_outputs_and_retries_a_difference(self):
        def sample(i):
            return SimpleNamespace(key=str(900 - i), question="x", answers=["x"], source="test",
                                   image=lambda: Image.new("RGB", (32, 32)))
        samples = [sample(i) for i in range(12)]
        gold = dict(prediction="x", original_tokens=9, kept_tokens=5, generated_tokens=1, score=1.)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "predictions_00000.json"
            write(path, {s.key: {lit.POST.name: gold} for s in samples[:10]})
            with patch.object(lit, "reference", return_value=path), patch.object(
                lit, "evaluate_method", side_effect=lambda *args: dict(gold)
            ) as run:
                for ds in ("DocVQA", "OCRBench"):
                    self.assertEqual(lit.check_post(None, samples, ds, root), {"ok": 10, "requested": 10})
                self.assertEqual(run.call_count, 20)
                report_path = root / "geoprune_space/geoprune_post_check.json"
                saved = read(report_path)
                del saved["datasets"]["DocVQA"][samples[0].key]
                write(report_path, saved)
                run.side_effect = lambda *args: dict(gold, prediction="wrong")
                self.assertEqual(lit.check_post(None, samples, "DocVQA", root)["ok"], 9)
                replay = read(report_path)["datasets"]["DocVQA"][samples[0].key]
                self.assertEqual(replay["differences"]["score"], [1.0, 0.0])
                run.side_effect = lambda *args: dict(gold)
                self.assertEqual(lit.check_post(None, samples, "DocVQA", root)["ok"], 10)
                self.assertEqual(run.call_count, 22)

    def test_offline_cli_and_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "untouched"
            args = lit.arguments(["--out-dir", str(dest), "--cache-dir", tmp, "--run-id", "r1",
                                  "--parts", "litmus_eval,roofline", "--gcs-uri", "gs://bucket/p/r1", "--dry-run"])
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(lit.run(args), 0)
            data = json.loads(output.getvalue())
            self.assertEqual(data["parts"], ["roofline", "litmus_eval"])
            self.assertEqual(data["litmus_eval"], dict(DocVQA=200, ChartQA=200, OCRBench=400, TextVQA=200))
            self.assertEqual(data["geoprune_space"], dict(DocVQA=100, OCRBench=200))
            self.assertFalse(dest.exists())
        script = lit.ROOT / "scripts/overnight/launch_litmus_l4.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        proc = subprocess.run(["bash", str(script), "--run-id", "offline", "--parts", "roofline", "--dry-run"],
                              check=True, capture_output=True, text=True)
        for value in ("asia-east1-a", "vlm-paper-l4", "offline", "3h"):
            self.assertIn(value, proc.stdout)
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["--parts", "bad"], ["--run-id", "../invalid"], ["--gcs-uri", "bucket"]):
                with self.assertRaises(SystemExit):
                    lit.arguments(args)

    def test_guest_final_sync_and_shutdown_even_on_failure(self):
        # Hermetic guest account. Its PATH contains only mock cloud/privileged
        # commands plus the few unprivileged tools the guest worker needs.
        script = lit.ROOT / "scripts/overnight/launch_litmus_l4.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            commands = root / "bin"
            commands.mkdir()
            for name in ("date", "mkdir", "mv", "sleep"):
                (commands / name).symlink_to(shutil.which(name))
            def stub(path, body):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("#!/bin/bash\n" + body)
                path.chmod(0o755)
            stub(commands / "sudo", 'echo "sudo $*" >> "$TRACE"\n')
            stub(commands / "curl", "exit 1\n")
            stub(commands / "gcloud", 'echo "gcloud $*" >> "$TRACE"\n'
                 'if [[ $* == *--skip-if-dest-has-newer-mtime* ]]; then exit "$RESTORE_RC"; fi\n')
            stub(commands / "timeout", 'while [[ $1 == -* ]]; do [[ $1 != -k ]] || shift; shift; done\n'
                 'shift\nexec "$@"\n')
            for job_rc, restore_rc in ((0, 0), (7, 0), (0, 8)):
                account = root / f"guest-{job_rc}-{restore_rc}"
                trace = account / "trace"
                stub(account / "vlm_venv/bin/python", '[[ $1 != -c ]] || exit 0\n'
                     'echo "suite $*" >> "$TRACE"\nexit "$JOB_RC"\n')
                proc = subprocess.run(["/bin/bash", str(script), "--guest", "test", "roofline", "attempt"],
                                      cwd=account, capture_output=True, text=True, timeout=15,
                                      env=dict(HOME=str(account), PATH=str(commands), TRACE=str(trace),
                                               JOB_RC=str(job_rc), RESTORE_RC=str(restore_rc)))
                self.assertEqual(proc.returncode, restore_rc or job_rc, proc.stderr)
                actions = trace.read_text().splitlines()
                self.assertEqual(actions[-1], "sudo -n poweroff")
                uploads = [s for s in actions if s.startswith("gcloud storage rsync -r /")]
                self.assertEqual(len(uploads), int(restore_rc == 0))
                self.assertEqual(any(s.startswith("suite ") for s in actions), restore_rc == 0)
                marker = read(account / "vlm_overnight_logs/test.json")
                self.assertEqual(marker["status"], "failed" if job_rc or restore_rc else "completed")


if __name__ == "__main__":
    unittest.main()
