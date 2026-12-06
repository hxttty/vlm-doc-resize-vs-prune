"""Offline tests of the frozen cohort, live request paths, publication artifacts and restart protocol."""

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from . import rebuttal_suite as r
from .checkpoints import ResumeMismatch, read, write
from .datasets_eval import Sample, rgb_digest


class FloorTests(unittest.TestCase):
    def test_resize_policy_matches_frozen_endpoints_and_all_intermediate_floors(self):
        for native in ((1, 1), (1, 63), (8, 8), (8, 12), (8, 16), (16, 16),
                       (1, 257), (17, 17), (17, 31), (68, 104)):
            n = math.prod(native)
            for budget in (25, 50):
                raw = math.ceil(n * budget / 100)
                for floor in r.FLOORS:
                    for snap32 in (False, True):
                        with self.subTest(native=native, budget=budget, floor=floor, snap32=snap32):
                            arm = r.FloorArm("naive_resize", budget, floor, snap32)
                            plan, mask = r.realize(arm, native)
                            base = max(raw, floor)
                            target = min(n, 32 * math.ceil(base / 32) if snap32 else base)
                            grid = r.lit.resize_grid(*native, target=target, minimum=max(1, min(n, floor)))
                            self.assertEqual((plan["requested_k"], plan["grid"]), (target, list(grid)))
                            self.assertEqual(plan["kept_tokens"], math.prod(grid))
                            self.assertEqual(plan["bypass_native_full"], grid == native)
                            self.assertIsNone(mask)
                            no_min = r.lit.resize_grid(*native, target=target, minimum=1)
                            self.assertEqual(plan["floor_triggered"], min(n, floor) > raw or
                                             math.prod(no_min) < min(n, floor))
                            if floor in (0, 256):
                                self.assertEqual(target, r.shield.budget_k(n, budget, bool(floor), snap32))

    def test_pixel_floor_is_unsnapped_retains_all_official_ids_and_bypasses_only_native(self):
        for n in (63, 64, 95, 96, 127, 128, 255, 256, 257, 511):
            raw = torch.arange(1, n, 7)
            for floor in r.FLOORS:
                with self.subTest(n=n, floor=floor):
                    plan, mask = r.realize(r.FloorArm("pixelprune_tau", 25, floor), (1, n), raw)
                    self.assertEqual(plan["tau"], 0.695312503046875)
                    self.assertEqual(plan["kept_tokens"], min(n, max(len(raw), floor)))
                    self.assertEqual(plan["bypass_native_full"], n <= floor)
                    self.assertEqual(plan["floor_triggered"], n <= floor or floor > len(raw))
                    if n <= floor:
                        self.assertIsNone(mask)
                        self.assertIsNone(plan["official_k"])
                    else:
                        omitted = sorted(set(range(n)) - set(raw.tolist()))
                        wanted = sorted(raw.tolist() + omitted[:max(0, floor - len(raw))])
                        self.assertEqual(mask.tolist(), wanted)
                        self.assertEqual(plan["kept_mask_sha256"], r.mask_sha(torch.tensor(wanted)))
                        if floor in (0, 256):
                            frozen, _ = r.shield.restore_groups([raw], n, floor=bool(floor))
                            self.assertTrue(torch.equal(mask, frozen[0]))

    def test_exact_signature_uses_shape_mask_action_and_threshold(self):
        native = (1, 320)
        raw = torch.arange(0, 320, 4)
        def pixel(b, f, ids=raw):
            return r.realize(r.FloorArm("pixelprune_tau", b, f), native, ids)[0]
        base = pixel(50, 0)
        self.assertEqual(base["execution_signature"], pixel(50, 64)["execution_signature"])
        signatures = [base, pixel(25, 0), pixel(50, 0, raw + 1), pixel(50, 96), pixel(50, 128)]
        self.assertEqual(len({p["execution_signature"] for p in signatures}), len(signatures))
        for field, value in (("grid", [2, 160]), ("native_grid", [320, 1]), ("kept_tokens", 81),
                             ("method_family", "naive_resize"), ("effective_floor_action", "restore")):
            self.assertNotEqual(r.execution_signature(base | {field: value}), r.execution_signature(base))
        native = (1, 64)
        raw = torch.arange(64)
        full_mask, _ = r.realize(r.FloorArm("pixelprune_tau", 50, 0), native, raw)
        bypass, _ = r.realize(r.FloorArm("pixelprune_tau", 50, 64), native, raw)
        self.assertEqual(full_mask["kept_tokens"], bypass["kept_tokens"])
        self.assertNotEqual(full_mask["execution_signature"], bypass["execution_signature"])
        self.assertNotEqual(r.execution_signature(full_mask | {"bypass_native_full": True}), r.execution_signature(full_mask))

    def test_one_live_per_signature_with_page_local_shuffling_and_honest_metadata(self):
        arms = r.floor_arms(True)
        plans = [(a, r.realize(a, (16, 32), torch.arange(0, 512, 3))[0]) for a in arms]
        expected = len({p["execution_signature"] for _, p in plans})
        def run(key):
            cells, calls = {}, []
            def measure(arm, p):
                calls.append(p["execution_signature"])
                return dict(kept_tokens=p["kept_tokens"], prediction=arm.name, score=0.5, error=None,
                            e2e_ttft_ms=float(len(calls)))
            r.fill_page(key, plans, cells, measure)
            for a, p in plans:
                c = cells[a.name]
                self.assertEqual({k: c[k] for k in p}, p)
                donor = cells[c["score_source"]]
                self.assertTrue(donor["live_attempt"])
                self.assertEqual(c["prediction"], donor["method"])
                self.assertEqual(c["shared_observation"], not c["live_attempt"])
                self.assertEqual(c["shared_from"], None if c["live_attempt"] else donor["method"])
                self.assertEqual(c["e2e_ttft_ms"], donor["e2e_ttft_ms"])
            self.assertEqual(len(calls), expected)
            self.assertEqual(len(set(calls)), expected)
            self.assertGreater(len(cells), expected)
            return calls
        self.assertEqual(run("DocVQA/1"), run("DocVQA/1"))
        self.assertNotEqual(run("DocVQA/1"), run("DocVQA/2"))

    def test_oom_is_unscored_does_not_poison_aliases_or_remaining_cells(self):
        arms = r.floor_arms(False)
        plans = [(a, r.realize(a, (35, 41))[0]) for a in arms]
        cells, attempts = {}, []
        def measure(arm, p):
            attempts.append(arm.name)
            if len(attempts) == 1:
                raise torch.cuda.OutOfMemoryError("synthetic cell OOM")
            return dict(kept_tokens=p["kept_tokens"], score=0.0, prediction="", e2e_ttft_ms=10, error=None)
        with patch.object(torch.cuda, "empty_cache") as clear:
            r.fill_page("page", plans, cells, measure)
        clear.assert_called_once()
        self.assertEqual(set(cells), {a.name for a in arms})
        first = cells[attempts[0]]
        self.assertTrue(first["oom"] and first["live_attempt"])
        self.assertIn("synthetic cell OOM", first["error"])
        for k in ("score", "prediction", "score_source", "kept_tokens", "e2e_ttft_ms"):
            self.assertIsNone(first[k])
        for c in cells.values():
            if c is not first:
                self.assertIsNone(c["error"])
                self.assertNotEqual(c["score_source"], attempts[0])
        r.fill_page("page", plans, cells, lambda *_: self.fail("Should resume the recorded attempts"))

    def test_forged_mask_or_bypass_with_stale_signature_fails_before_inference(self):
        arm = r.FloorArm("pixelprune_tau", 50, 0)
        plan, _ = r.realize(arm, (1, 64), torch.arange(32))
        for change in ({"kept_mask_sha256": "0"*64}, {"bypass_native_full": True}, {"kept_tokens": 31}):
            with self.assertRaisesRegex(ValueError, "signature"):
                r.fill_page("one", [(arm, plan | change)], {}, lambda *_: self.fail("Unexpected inference"))


class ArchiveAndResumeTests(unittest.TestCase):
    def test_real_archive_pins_full_precision_workload_and_external_manifests(self):
        args = r.arguments(["--part", "r1_qwen8_floor"])
        r.source_pins(args)
        rows, archived = r.frozen_rows(args, "panel_160")
        self.assertEqual(Counter(row["dataset"] for row in rows),
                         {"DocVQA": 80, "ChartQA": 24, "OCRBench": 32, "TextVQA": 24})
        self.assertEqual(len(archived), 160)
        self.assertEqual(r.historical_estimate(archived, r.floor_arms(True))["live_calls"],
                         {"naive_resize": 616, "pixelprune_tau": 647})
        endpoints = [r.FloorArm("pixelprune_tau", b, f) for b in r.TAU for f in (0, 256)]
        self.assertEqual(r.historical_estimate(archived, endpoints)["live_calls"]["pixelprune_tau"], 469)
        with tempfile.TemporaryDirectory() as t:
            args.shield_root = Path(t)
            args.manifest = r.ARCHIVE / "p4/matrix/manifest.json"
            self.assertEqual(r.frozen_rows(args, "panel_160")[0], rows)
            args.manifest = None
            args.panel_cache = r.ARCHIVE / "panels"
            self.assertEqual(r.frozen_rows(args, "panel_160")[0], rows)
            args.manifest = Path(t) / "tampered.json"
            for bad in (list(reversed(rows)), [dict(rows[0], image_sha256="0"*64), *rows[1:]]):
                write(args.manifest, bad)
                with self.assertRaisesRegex(ValueError, "RGB hashes"):
                    r.frozen_rows(args, "panel_160")
            write(args.manifest, dict(order=[], pages_sha256=r.PANELS["panel_160"][1]))
            with self.assertRaisesRegex(ValueError, "order"):
                r.frozen_rows(args, "panel_160")
            args.manifest = None
            write(Path(t)/"p4/matrix/predictions_00000.json", {r.uid(rows[0]): dict(page=bad[0])})
            with self.assertRaisesRegex(ValueError, "prediction page differs"):
                r.frozen_rows(args, "panel_160")
        self.assertEqual(r.P0_TAUS, (0, 0.29687500703125))

    def test_real_sigterm_flushes_partial_active_shard_and_resumes_at_missing_cell(self):
        rows = [dict(id=str(i), source="DocVQA", dataset="DocVQA", image_sha256=str(i)) for i in range(21)]
        arms = [r.FloorArm("naive_resize", b, 0) for b in (25, 50)]
        plans = [(a, r.realize(a, (20, 20))[0]) for a in arms]
        calls = Counter()
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            def page(row, entry):
                def measure(a, p):
                    key = (row["id"], a.name)
                    if row["id"] == "12" and len(entry["cells"]) == 1 and not stopped[0]:
                        stopped[0] = True
                        self.assertTrue((out/"predictions_00000.json").exists())
                        self.assertFalse((out/"predictions_00010.json").exists())
                        signal.raise_signal(signal.SIGTERM)
                    calls[key] += 1
                    return dict(kept_tokens=p["kept_tokens"], prediction="x", score=1, e2e_ttft_ms=10, error=None)
                r.fill_page(r.uid(row), plans, entry["cells"], measure)
            def run(_):
                r.floor_pages(out, rows, {"seed": 42}, arms, page)
            stopped = [False]
            old = signal.getsignal(signal.SIGTERM)
            with patch.object(r, "run_live", run), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(r.main(["--part", "r1_qwen8_floor", "--resume", "--out-dir", t]), 143)
                self.assertEqual(signal.getsignal(signal.SIGTERM), old)
                partial = read(out/"predictions_00010.json")
                self.assertEqual(list(partial), ["DocVQA/10", "DocVQA/11", "DocVQA/12"])
                self.assertEqual(len(partial["DocVQA/12"]["cells"]), 1)
                self.assertEqual(r.main(["--part", "r1_qwen8_floor", "--resume", "--out-dir", t]), 0)
            self.assertEqual(set(calls.values()), {1})
            self.assertEqual(len(calls), 42)
            files = sorted(out.glob("predictions_*.json"))
            self.assertEqual([len(read(f)) for f in files], [10, 10, 1])
            with self.assertRaises(ResumeMismatch):
                r.floor_pages(out, rows, {"seed": 43}, arms, page)
            self.assertFalse(list(out.glob(".*")))
            first = files[0].read_bytes()
            with patch("os.replace", side_effect=OSError("interrupted replace")), self.assertRaises(OSError):
                write(files[0], {"invalid": True})
            self.assertEqual(files[0].read_bytes(), first)
            self.assertFalse(list(out.glob(".*")))

    def test_completed_checksum_and_resume_identity(self):
        with tempfile.TemporaryDirectory() as t:
            args = SimpleNamespace(out_dir=Path(t), resume=False)
            meta = {"identity": {"dtype": "float16"}, "clocks": {"sm": 600}}
            self.assertFalse(r.start_output(args, meta))
            with self.assertRaises(ValueError):
                r.start_output(args, meta)

            args.resume = True
            self.assertFalse(r.start_output(args, dict(meta, clocks={"sm": 1000})))
            with self.assertRaises(ValueError):
                r.start_output(args, dict(identity={"dtype": "bfloat16"}))
            write(Path(t)/"summary.json", dict(n=160))
            r.atomic(Path(t)/"checksums.sha256", r.checksum_text(Path(t)))
            self.assertTrue(r.start_output(args, meta))
            write(Path(t)/"summary.json", dict(n=159))
            with self.assertRaisesRegex(ValueError, "checksum"):
                r.start_output(args, meta)

    def test_direct_writers_are_serialized_without_a_lockfile(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            with r.output_lock(out), self.assertRaisesRegex(RuntimeError, "already owns"):
                with r.output_lock(out):
                    self.fail("Two writers acquired the same output")
            with r.output_lock(out):
                self.assertEqual(list(out.iterdir()), [])


class LiveProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import transformers as hf
        from .test_adapters import qwen_fixture
        from .test_litmus import real_processor

        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(42)
        tiny, _ = qwen_fixture()
        cfg = copy.deepcopy(tiny.model.config)
        cfg.vision_config.patch_size = 16
        cfg.image_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id, cfg.video_token_id = 2, 1, 3, 4
        cls.adapter = r.lit.LitmusAdapter(hf.Qwen3VLForConditionalGeneration(cfg).to(torch.bfloat16).eval(),
                                          real_processor())
        cls.adapter.shield_pixel_backend = r.lit.pixel_backend(cls.adapter)["mode"]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.inference_mode()
    def test_live_resize_pixel_restore_and_bypass_match_frozen_paths(self):
        a = self.adapter
        sample = Sample("0", "x", ["x"], "fixture", "text", None)
        taus = {str(b): dict(tau=tau) for b, tau in r.TAU.items()}
        with Image.new("RGB", (640, 512), "white") as im:
            arms = [r.FloorArm("naive_resize", 25, 0), r.FloorArm("naive_resize", 50, 256, True),
                    *(r.FloorArm("pixelprune_tau", 50, f) for f in (0, 96, 256))]
            plans = r.plan_page(a, im, "x", arms)
            for arm, p in plans:
                with self.subTest(name=arm.name):
                    live = r.observe(a, im, sample, "ChartQA", arm, p)
                    self.assertEqual(live["kept_tokens"], p["kept_tokens"])
                    self.assertGreater(live["e2e_ttft_ms"], live["preprocess_ms"])
                    self.assertGreater(live["preprocess_ms"], 0)
                    if arm.floor == 96:
                        self.assertEqual((p["effective_floor_action"], live["kept_tokens"]), ("restore", 96))
                        continue
                    kind = "resize" if arm.family == "naive_resize" else "pixel"
                    frozen_arm = r.shield.Arm(arm.name, kind, arm.budget, bool(arm.floor), arm.snap32)
                    frozen = r.shield.evaluate(a, im, "x", sample, "ChartQA", frozen_arm, taus)
                    self.assertIsNone(frozen["error"])
                    for k in ("kept_tokens", "original_tokens", "score", "first_token_id", "prediction"):
                        self.assertEqual(live[k], frozen[k])
                    if arm.floor == 0:
                        r.verify_anchors([(arm, p)], {f"{arm.family}_{arm.budget}": frozen})
        with Image.new("RGB", (256, 256), "white") as im:
            arm = r.FloorArm("pixelprune_tau", 50, 64)
            with patch.object(r.shield, "official_masks", side_effect=AssertionError("bypass invoked selector")):
                (_, p), = r.plan_page(a, im, sample.question, [arm])
                live = r.observe(a, im, sample, "ChartQA", arm, p)
            self.assertTrue(p["bypass_native_full"])
            self.assertEqual((live["kept_tokens"], live["input_selector_ms"]), (64, 0.0))

    @torch.inference_mode()
    def test_outer_clock_includes_live_preprocess_and_selector_excludes_continuation(self):
        a = self.adapter
        s = Sample("0", "x", ["x"], "fixture", "text", None)
        arm = r.FloorArm("pixelprune_tau", 50, 0)
        with Image.new("RGB", (256, 256), "white") as im:
            (_, plan), = r.plan_page(a, im, "x", [arm])
            clock = [10.]
            prepare, select = r.shield.prepare_cpu, r.shield.official_masks
            def prep(*args, **kwargs):
                clock[0] += 0.25
                return prepare(*args, **kwargs)
            def pick(*args, **kwargs):
                clock[0] += 0.5
                return select(*args, **kwargs)
            def decode(batch, method, limit, on_first_token, reset_peak):
                self.assertEqual(limit, 32)
                self.assertFalse(reset_peak)
                clock[0] += 0.125
                on_first_token(torch.tensor(42))
                clock[0] += 1000
                return dict(prediction="x", kept_tokens=plan["kept_tokens"], model_ttft_ms=125)
            with (patch.object(r.time, "perf_counter", lambda: clock[0]), patch.object(r.shield, "prepare_cpu", prep),
                  patch.object(r.shield, "official_masks", pick), patch.object(a, "run_prepared", decode)):
                result = r.observe(a, im, s, "ChartQA", arm, plan)
            self.assertEqual([result[k] for k in ("input_selector_ms", "selector_ms", "preprocess_ms", "e2e_ttft_ms")],
                             [500, 500, 750, 875])

    @torch.inference_mode()
    def test_floor_driver_creates_paired_reports_and_checksummed_resume(self):
        with tempfile.TemporaryDirectory() as t, Image.new("RGB", (256, 256), "white") as image:
            out = Path(t)
            args = r.arguments(["--part", "r1_qwen8_floor", "--out-dir", t, "--resume"])
            sample = Sample("0", "x", ["x"], "fixture", "text", image, rgb_digest(image))
            row = dict(id="0", source="ChartQA", dataset="ChartQA", image_sha256=sample.image_sha256)
            meta = {"identity": {"test": True}}
            with (patch.object(r, "load_adapter", return_value=self.adapter) as load,
                  patch.object(r, "catalog_for", return_value=SimpleNamespace(sample=lambda _: sample)),
                  patch.object(r, "frozen_rows", return_value=([row], {})),
                  contextlib.redirect_stdout(io.StringIO())):
                r.run_floor(args, meta)
                r.run_floor(args, meta)
                load.assert_called_once_with(r.M8, "bfloat16")
            self.assertEqual({p.name for p in out.iterdir()}, {"meta.json", "manifest.json",
                             "predictions_00000.json", "summary.json", "summary.md", "checksums.sha256"})
            cells = read(out/"predictions_00000.json")["ChartQA/0"]["cells"]
            report = read(out/"summary.json")["panel_160"]
            self.assertEqual(len(report), 22)
            self.assertLess(sum(r["live_attempts"] for r in report.values()), 22)
            for name, cell in cells.items():
                self.assertEqual(report[name]["paired_n"], 1)
                self.assertEqual(report[name]["paired_mean_score"], cell["score"])
                self.assertEqual(report[name]["paired_mean_e2e_ttft_ms"], cell["e2e_ttft_ms"])
                self.assertEqual(cell["score_source"], cell["shared_from"] or name)
            self.assertEqual((out/"checksums.sha256").read_text(), r.checksum_text(out))


class RooflineTests(unittest.TestCase):
    def test_strict_first_crossing_and_censoring(self):
        ks = (32, 64, 96, 128)
        def check(latencies, expected):
            rows = [dict(K=k, median_ms=t, error="OOM" if t is None else None)
                    for k, t in zip(ks, latencies)]
            result = r.knee(rows[::-1], ks)
            self.assertEqual((result["K_cross"], result["K_plat"], result["status"]), expected)
        check([100, 105, 106, 90], (96, 64, "crossed"))
        check([100, 106, None, 120], (64, 32, "crossed"))
        check([100, 101, 102, 103], (None, 128, "no_crossing"))
        check([100], (None, 32, "censored_at_gap"))
        check([100, 102, None, 140], (None, 64, "censored_at_gap"))
        check([None, 104], (None, None, "missing_baseline"))
        check([], (None, None, "missing_baseline"))
        with self.assertRaises(ValueError):
            r.knee([dict(K=32, median_ms=0)], ks)

    def test_real_roof_point_tensor_layout_cache_lm_head_and_event_counts(self):
        # CPU tensors with instrumented CUDA events; exercise the actual callable sent to the decoder.
        b, k, calls = 2, 96, []
        dim = 4
        def decoder(**kw):
            x = kw["inputs_embeds"]
            self.assertEqual((x.shape, x.dtype), ((b, k + 40, dim), torch.float16))
            self.assertTrue(kw["use_cache"] and kw["return_dict"])
            self.assertEqual(kw["position_ids"].shape, (3, b, k + 40))
            self.assertTrue(kw["attention_mask"].all())
            self.assertEqual(kw["visual_pos_masks"].nonzero()[:, 1].tolist(), list(range(20, 20+k))*b)
            self.assertEqual([d.shape for d in kw["deepstack_visual_embeds"]], [(b*k, dim)]*3)
            calls.append("decoder")
            return SimpleNamespace(last_hidden_state=x)
        def head(x):
            self.assertEqual(x.shape, (b, 1, dim))
            calls.append("lm_head")
            return x
        class Event:
            def __init__(self, enable_timing):
                self.enabled = enable_timing
            def record(self):
                calls.append("event")
            def synchronize(self):
                calls.append("end_sync")
            def elapsed_time(self, end):
                self_time = calls.count("elapsed") + 1
                calls.append("elapsed")
                return self_time
        a = SimpleNamespace(device=torch.device("cpu"), taps=(5, 11, 17), text=decoder,
             model=SimpleNamespace(dtype=torch.float16, lm_head=head,
                                   config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=dim))))
        with (patch.object(torch.cuda, "Event", Event), patch.object(r.lit, "synchronize",
              side_effect=lambda _: calls.append("wall_sync"))):
            row = r.roof_point(a, b, k)
        self.assertEqual(calls[:7], ["decoder", "lm_head"]*3 + ["wall_sync"])
        self.assertEqual((calls.count("decoder"), calls.count("event"), calls.count("end_sync")), (13, 20, 1))
        self.assertEqual(row["times_ms"], list(range(1, 11)))
        self.assertEqual((row["median_ms"], row["mean_ms"], row["iqr_ms"]), (5.5, 5.5, 4.5))

    def test_sweep_oom_continuation_and_resume_use_frozen_grid_and_unique_points(self):
        calls = []
        def measure(a, b, k):
            calls.append((b, k))
            if b == 2 and k == 64:
                raise torch.cuda.OutOfMemoryError("roof OOM")
            return dict(times_ms=[float(k)]*10, median_ms=float(k), mean_ms=float(k), error=None, oom=False)
        with (tempfile.TemporaryDirectory() as t, patch.object(r, "load_adapter", return_value=object()) as load,
              patch.object(r, "roof_point", measure), patch.object(torch.cuda, "empty_cache")):
            path = Path(t)/"roofline_t4.json"
            report = r.roofline(path, [(r.M4, "float16")])
            self.assertEqual(set(calls), {(b, k) for b in (1, 2, 4) for k in r.lit.KS})
            self.assertEqual(len(report["rows"]), len(calls))
            self.assertEqual(report["knees"][1]["status"], "censored_at_gap")
            failed, = [row for row in report["rows"] if row["oom"]]
            self.assertEqual(failed["times_ms"], [])
            self.assertIsNone(failed["median_ms"])
            self.assertEqual(report, r.roofline(path, [(r.M4, "float16")]))
            load.assert_called_once()

    def test_metadata_records_actual_device_versions_sdpa_policy_and_clocks(self):
        props = SimpleNamespace(name="Tesla V100-SXM2-16GB", total_memory=16*2**30, major=7, minor=0)
        smi = SimpleNamespace(stdout="Tesla V100-SXM2-16GB, 999.1, P0, 1200 MHz, 875 MHz, 1530 MHz, 875 MHz")
        with (patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_properties", return_value=props),
              patch.object(torch.cuda, "get_arch_list", return_value=["sm_70"]),
              patch.object(r.subprocess, "run", return_value=smi)):
            meta = r.gpu_meta("v100")
            self.assertEqual(meta["capability"], [7, 0])
            self.assertEqual(meta["total_memory_bytes"], props.total_memory)
            self.assertEqual(meta["driver_version"], "999.1")
            self.assertEqual(meta["clocks"]["clocks.current.sm"], "1200 MHz")
            self.assertEqual(set(meta["sdpa_flags"]), {"flash", "mem_efficient", "math", "cudnn"})
            self.assertTrue({"name", "torch", "cuda", "transformers", "arch_list"} <= meta.keys())
            with self.assertRaisesRegex(ValueError, "gpu-tag"):
                r.gpu_meta("t4")


class PackAndSelectorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.rows = []
        for i in range(32):
            with self.image_for(dict(id=str(i))) as im:
                self.rows.append(dict(id=str(i), dataset="DocVQA", source="DocVQA", image_sha256=rgb_digest(im)))
        pins = patch.dict(r.PANELS, {"legacy_32": (32, r.digest(self.rows), "p0/legacy")})
        pins.start()
        self.addCleanup(pins.stop)
        self.pack = self.folder/r.PACK
        r.write_pack(self.pack, self.rows, self.image_for, self.reference_for)

    @staticmethod
    def image_for(row):
        return Image.new("RGB", (9, 11), (int(row["id"]), 15, 43))

    @staticmethod
    def reference_for(row, im):
        sha = r.mask_sha(torch.tensor([int(row["id"])]))
        return {str(tau): dict(cpu_mask_sha256=sha, gpu_mask_sha256=sha, cpu_k=1, gpu_k=1) for tau in r.P0_TAUS}

    def test_roundtrip_checks_every_encoded_and_decoded_image_and_order(self):
        manifest, pngs = r.read_pack(self.pack)
        self.assertEqual([entry["page"] for entry in manifest["images"]], self.rows)
        self.assertEqual(len(pngs), 32)
        entry = manifest["images"][-1]
        original = copy.deepcopy(manifest)
        last = entry["member"]
        pngs[last] = pngs["images/00.png"]
        def repack():
            with tarfile.open(self.pack, "w:gz") as tar:
                for name, payload in pngs.items():
                    r.tar_member(tar, name, payload)
                r.tar_member(tar, "manifest.json", json.dumps(manifest).encode())
        repack()
        with self.assertRaisesRegex(ValueError, "PNG checksum.*31"):
            r.read_pack(self.pack)
        entry["png_sha256"] = hashlib.sha256(pngs[last]).hexdigest()
        repack()
        with self.assertRaisesRegex(ValueError, "RGB checksum.*31"):
            r.read_pack(self.pack)
        entry["page"]["image_sha256"] = original["images"][0]["page"]["image_sha256"]
        repack()
        with self.assertRaisesRegex(ValueError, "RGB hashes"):
            r.read_pack(self.pack)
        manifest["images"] = list(reversed(original["images"]))
        repack()
        with self.assertRaisesRegex(ValueError, "Ordered"):
            r.read_pack(self.pack)
        pngs.pop(last)
        repack()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            r.read_pack(self.pack)

    def test_interrupted_pack_keeps_previous_verified_tar(self):
        before = r.file_sha(self.pack)
        def bad(row):
            return self.image_for({"id": "0"}) if row["id"] == "31" else self.image_for(row)
        with self.assertRaisesRegex(ValueError, "RGB drift"):
            r.write_pack(self.pack, self.rows, bad, self.reference_for)
        self.assertEqual(r.file_sha(self.pack), before)
        self.assertFalse(list(self.folder.glob(".*")))

    def test_l4_export_checks_original_p0_counts_and_attests_replayed_masks(self):
        out = self.folder/"export"
        args = r.arguments(["--part", "export_p0_images", "--out-dir", str(out), "--shield-root", str(self.folder)])
        timing = {r.uid(row): {str(t): dict(cpu_k=1, gpu_k=1, exact_mask=True) for t in r.P0_TAUS}
                  for row in self.rows}
        path = self.folder/"p0/selector_timing.json"
        last = timing[r.uid(self.rows[-1])][str(r.TAU[50])]
        last["cpu_k"] = 2
        write(path, timing)
        def measure(_, im):
            ref = self.reference_for(dict(id=im.getpixel((0, 0))[0]), im)
            return {t: dict(v, exact_mask=True) for t, v in ref.items()}
        catalog = SimpleNamespace(sample=lambda row: SimpleNamespace(image=lambda: self.image_for(row)))
        with (patch.object(r, "selector_page", measure), patch.object(r, "selector_adapter"),
              patch.object(r, "catalog_for", return_value=catalog)):
            with self.assertRaisesRegex(ValueError, "p0 counts.*31"):
                r.export_pack(args, self.rows)
            self.assertFalse((out/r.PACK).exists())
            last["cpu_k"] = 1
            write(path, timing)
            r.export_pack(args, self.rows)
            manifest, _ = r.read_pack(out/r.PACK)
            self.assertEqual(manifest["p0_timing_sha256"], r.digest(timing))
            self.assertIn("replay", manifest["mask_reference"])

    def test_selector_stats_exact_counts_l4_digest_and_raw_order(self):
        def measure(adapter, im):
            i = im.getpixel((0, 0))[0]
            refs = self.reference_for(dict(id=str(i)), im)
            for t, row in refs.items():
                row.update(exact_mask=True, cpu_ms=i+1 if i else 1000, gpu_ms=i+1)
                if i == 31 and t != "0.0":
                    # Same K, different indices on both devices vs L4.
                    row.update(cpu_mask_sha256="f"*64, gpu_mask_sha256="f"*64)
            return refs
        path = self.folder/"selector_32_v100.json"
        with patch.object(r, "selector_page", measure):
            report = r.selector_replay(path, self.pack, None)
        self.assertEqual(report, read(path))
        self.assertEqual([row["call"] for row in report["rows"]], list(range(1, 33)))
        zero, calibrated = (report["thresholds"][str(t)] for t in r.P0_TAUS)
        self.assertEqual([zero["exact_mask_matches"], zero["l4_mask_matches"], calibrated["exact_mask_matches"],
                          calibrated["l4_mask_matches"]], [32, 32, 32, 31])
        cpu = zero["cpu"]
        self.assertEqual(cpu["first_call_ms"], 1000)
        self.assertEqual(cpu["warm_2_to_32"], dict(n=31, mean_ms=17, median_ms=17, p95_ms=30.5))
        self.assertEqual(cpu["all_32"]["mean_ms"], (1000+sum(range(2, 33)))/32)
        self.assertEqual(cpu["all_32"]["median_ms"], 17.5)
        self.assertAlmostEqual(cpu["all_32"]["p95_ms"], 31.45)
        self.assertEqual(zero["gpu"]["first_call_ms"], 1)
        with self.assertRaises(ValueError):
            r.timing_stats([0]*31)

    def test_two_devices_both_thresholds_use_official_selector_in_p0_order(self):
        class Packed:
            def to(self, dev):
                return str(dev)
        calls = []
        def official(pixels, grid, tau):
            calls.append(("cpu" if isinstance(pixels, Packed) else pixels, tau))
            return [torch.tensor([0, 2, 5])]
        a = SimpleNamespace(processor=object(), device=torch.device("cuda:0"))
        with (patch.object(r.shield, "prepare_cpu"), patch.object(r.shield, "selector_inputs",
              return_value=(Packed(), Packed())), patch.object(r.shield, "official_masks", official),
              patch.object(r.lit, "synchronize") as sync):
            result = r.selector_page(a, object())
        self.assertEqual(calls, [(d, t) for t in r.P0_TAUS for d in ("cpu", "cuda:0")])
        self.assertEqual(sync.call_count, 8)
        self.assertTrue(all(row["exact_mask"] and row["cpu_mask_sha256"] == row["gpu_mask_sha256"]
                            for row in result.values()))

    def test_cross_driver_uses_only_pack_preserves_mismatch_and_independent_roofline(self):
        out = self.folder/"v100"
        args = r.arguments(["--part", "r2_cross_gpu", "--gpu-tag", "v100", "--image-tar", str(self.pack),
                            "--out-dir", str(out), "--resume"])
        def measured(_, im):
            i = im.getpixel((0, 0))[0]
            result = self.reference_for(dict(id=i), im)
            for cell in result.values():
                cell.update(exact_mask=True, cpu_ms=1, gpu_ms=2)
                if i == 7:
                    cell.update(exact_mask=False, gpu_mask_sha256="1"*64)
            return result
        def roof(path, specs):
            self.assertEqual(specs, [(r.M4, "float16")])
            result = dict(rows=[dict(oom=True)], knees=[])
            write(path, result)
            return result
        meta = dict(gpu={"name": "fixture"}, identity={})
        with (patch.object(r, "selector_page", measured), patch.object(r, "selector_adapter"),
              patch.object(r, "roofline", side_effect=roof) as sweep,
              patch.object(r, "catalog_for", side_effect=AssertionError("HF evaluation dataset accessed"))):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "parity failed"):
                    r.run_decoder(args, meta)
            self.assertEqual(sweep.call_count, 1)
        self.assertEqual({p.name for p in out.iterdir()}, {"meta.json", "selector_32_v100.json", "roofline_v100.json",
                                                          "summary.md", "checksums.sha256"})
        self.assertIn("31/32", (out/"summary.md").read_text())


class CliTests(unittest.TestCase):
    def test_dry_run_all_parts_offline_writes_nothing(self):
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as t:
            def dry(part, *extra):
                p = subprocess.run([sys.executable, "-B", "-m", "exp_v2.rebuttal_suite", "--part", part,
                    "--dry-run", "--out-dir", t, *extra], cwd=r.ROOT, env=env, text=True,
                    capture_output=True, check=True)
                return json.loads(p.stdout)
            floor = dry("r1_qwen8_floor")
            self.assertEqual((floor["scheduled_cells"], len(floor["arms"])), (3520, 22))
            self.assertEqual(dry("r1_qwen8_floor", "--no-include-pixelprune")["scheduled_cells"], 1920)
            roof = dry("r1_l4_roofline")
            self.assertEqual(roof["B"], [1, 2, 4])
            self.assertEqual(roof["K"], list(r.lit.KS))
            self.assertEqual((roof["L_text"], roof["warmup"], roof["timed"], roof["roofline_points"]), (40, 3, 10, 162))
            self.assertEqual(roof["model_dtypes"], [[r.M4, "bfloat16"], [r.M4, "float16"], [r.M8, "bfloat16"]])
            self.assertEqual(dry("export_p0_images")["pages"], 32)
            for tag in ("v100", "t4"):
                cross = dry("r2_cross_gpu", "--gpu-tag", tag, "--dtypes", "float16", "--image-tar", t+"/unused")
                self.assertEqual((cross["roofline_points"], cross["selector_calls"]), (54, 128))
            self.assertEqual(list(Path(t).iterdir()), [])

    def test_launchers_bash_syntax_dry_run_and_volta_wheel_guard(self):
        scripts = r.ROOT/"scripts/overnight"
        l4, cross = scripts/"launch_rebuttal_l4.sh", scripts/"run_cross_gpu_sweep.sh"
        for script in (l4, cross):
            subprocess.run(["bash", "-n", str(script)], check=True)
        def command(script, *args):
            return subprocess.run(["bash", str(script), "--dry-run", *args], capture_output=True, text=True)
        self.assertIn("vlm-paper-l4", command(l4, "--poweroff").stdout)
        self.assertIn("sm_70", command(cross, "--gpu-tag", "v100").stdout)
        self.assertIn("sm_75", command(cross, "--gpu-tag", "t4", "--cuda-wheel", "cu128").stdout)
        self.assertNotEqual(command(cross, "--gpu-tag", "v100", "--cuda-wheel", "cu128").returncode, 0)

    def test_l4_code_and_vendor_bundles_import_in_isolation(self):
        # gcloud is an exported Bash function throughout this process tree. SSH is only recorded.
        stub = """
gcloud() {
  case "$1 $2" in
    'compute instances') [[ $3 == describe ]] && echo 'RUNNING g2-standard-8 SPOT STOP' ;;
    'compute ssh'|'compute scp') return 0 ;;
    'storage cp') cp "$3" "$4" "$5" "$MOCK_REBUTTAL_BUCKET/" ;;
    *) return 97 ;;
  esac
}
export -f gcloud
bash scripts/overnight/launch_rebuttal_l4.sh --poweroff
"""
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            env = dict(os.environ, MOCK_REBUTTAL_BUCKET=t, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
            subprocess.run(["bash", "-c", stub], cwd=r.ROOT, env=env, capture_output=True, text=True, check=True)
            for line in (root/"bundles.sha256").read_text().splitlines():
                sha, name = line.split()
                self.assertEqual(r.file_sha(root/name), sha)
                subprocess.run(["tar", "-xzf", name], cwd=root, check=True)
            code = ("from exp_v2 import rebuttal_suite as r; "
                    "a = r.arguments(['--part', 'r1_qwen8_floor']); r.source_pins(a); "
                    "assert len(r.frozen_rows(a, 'panel_160')[1]) == 160; r.lit.pixel_library()")
            subprocess.run([sys.executable, "-B", "-c", code], cwd=root, env=env,
                           capture_output=True, text=True, check=True)


if __name__ == "__main__":
    unittest.main()
