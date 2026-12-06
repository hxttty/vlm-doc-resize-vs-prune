"""Offline regression tests for the actual shield request paths, frozen panels and checkpoints."""

import copy
import contextlib
import io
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
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import BPE

from . import litmus_suite as lit
from . import shield_diagnostics as diag
from . import shield_methods as methods
from . import shield_suite as suite
from .checkpoints import ResumeMismatch, read
from .datasets_eval import Sample
from .shield_panels import Catalog, digest, frozen_panels, load_legacy, select_panels
from .shield_report import runtime_estimate, summary
from .test_adapters import intern_fixture, qwen_fixture
from .test_litmus import real_processor


def intern_processor():
    names = ["<unk>", "<img>", "<IMG_CONTEXT>", "</img>", "<video>", "x"]
    tok = hf.Qwen2TokenizerFast(
        tokenizer_object=Tokenizer(BPE(dict(zip(names, range(len(names)))), [])),
        additional_special_tokens=names[1:5],
    )
    for field, value in (
        ("start_image_token", names[1]),
        ("end_image_token", names[3]),
        ("context_image_token", names[2]),
        ("video_token", names[4]),
    ):
        setattr(tok, field, value)
        setattr(tok, field + "_id", names.index(value))
    ip = hf.GotOcr2ImageProcessor(
        size=dict(height=448, width=448),
        min_patches=1,
        max_patches=12,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    return hf.InternVLProcessor(
        image_processor=ip,
        tokenizer=tok,
        video_processor=hf.InternVLVideoProcessor(),
        chat_template="<IMG_CONTEXT>x",
        image_seq_length=256,
    )


def mock_catalog(large):
    data = {}
    for ds, count in (
        ("DocVQA", large + 130),
        ("ChartQA", 140),
        ("TextVQA", 160),
        ("OCRBench", 1000),
        ("ChartQA_val", 44),
    ):
        data[ds] = [
            dict(
                dataset=ds.removesuffix("_val"),
                source=ds,
                id=str(i),
                image_sha256=f"{ds}/{i}",
                image_size=[320, 640],
                block_contrast_density=0.5,
                native_qwen4_n=5000 if ds == "DocVQA" and i < large else (400, 700)[i % 2],
            )
            for i in range(count)
        ]
    data["DocVQA"][2]["image_sha256"] = data["DocVQA"][1]["image_sha256"]
    data["ChartQA_val"][1]["image_sha256"] = "OCRBench/899"
    data["OCRBench"][850]["image_sha256"] = "OCRBench/32"
    data["TextVQA"][2]["image_sha256"] = "DocVQA/4"
    legacy = {
        "OCRBench": {str(i): f"OCRBench/{i}" for i in range(400)},
        "DocVQA": {"0": "DocVQA/0"},
        "ChartQA": {"0": "ChartQA/0"},
        "Other": {"79": "TextVQA/1"},
    }
    return SimpleNamespace(records=lambda ds: iter(data[ds])), legacy


class PlanTests(unittest.TestCase):
    def test_real_legacy_manifests_and_exact_reconstruction_guard(self):
        main, union = load_legacy(suite.ROOT / "results/overnight")
        self.assertEqual(
            [len(main[k]["rows"]) for k in ("DocVQA", "ChartQA", "OCRBench", "TextVQA")], [200, 200, 400, 200]
        )
        self.assertEqual(len(set(union["OCRBench"].values())), 383)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("exp_v2.shield_panels.load_samples", return_value=([], {})),
        ):
            with self.assertRaisesRegex(ValueError, "reconstruction differs"):
                load_legacy(Path(tmp))

    def test_panels_exact_disjointness_duplicates_and_short_tails(self):
        for large, panel_high, tail_n in ((145, 48, 80), (64, 48, 14), (13, 11, 0)):
            cat, legacy = mock_catalog(large)
            panels = select_panels(cat, legacy)
            self.assertEqual(digest(panels), digest(select_panels(cat, legacy)))
            panel, tail, cal = (panels[k] for k in ("panel_160", "docvqa_tail_extra", "cal_64"))
            self.assertEqual(
                [
                    sum(r["dataset"] == ds for r in panel)
                    for ds in ("DocVQA", "ChartQA", "OCRBench", "TextVQA")
                ],
                [80, 24, 32, 24],
            )
            self.assertEqual(sum(r["native_qwen4_n"] > 4096 for r in panel), panel_high)
            self.assertEqual(len(tail), tail_n)
            self.assertTrue(all(r["native_qwen4_n"] > 4096 and r["dataset"] == "DocVQA" for r in tail))
            ids = {r["image_sha256"] for r in panel + tail + cal}
            self.assertEqual(len(ids), 160 + 64 + tail_n)
            self.assertFalse(ids & {sha for entries in legacy.values() for sha in entries.values()})
            for r in panel + tail + cal:
                self.assertNotIn(r["id"], legacy.get(r["source"], {}))
            self.assertEqual(
                [sum(r["source"] == ds for r in cal) for ds in ("DocVQA", "ChartQA_val", "TextVQA")],
                [22, 21, 21],
            )
            self.assertFalse(any("answers" in r or "question" in r for r in cal))
            self.assertFalse(
                {r["image_sha256"] for r in cal} & {r["image_sha256"] for r in panels["ocrbench_1000"]}
            )
            self.assertEqual(sum(r["in_fresh_600"] for r in panels["ocrbench_1000"]), 600)
            overlap = next(r for r in panels["ocrbench_1000"] if r["id"] == "850")
            self.assertTrue(overlap["in_fresh_600"])
            self.assertFalse(overlap["image_disjoint_from_legacy_400"])
            factor = panels["factorial_128"]
            self.assertEqual(len({r["image_sha256"] for r in factor}), 128)
            self.assertEqual(sum(257 <= r["native_qwen4_n"] <= 512 for r in factor), 64)
            self.assertEqual(len(panels["attribution_96"]), 96)
            self.assertEqual(len(panels["replay_32"]), 32)

    def test_controller_boundaries_and_integer_budgets(self):
        for n, tiles, b, expected in [
            (255, 4, 25, "full"),
            (256, 1, 50, "full"),
            (257, 1, 50, "resize"),
            (257, 2, 50, "clearexit"),
            (731, 1, 35, "resize"),
            (732, 1, 35, "clearexit"),
            (1023, 1, 25, "resize"),
            (1024, 1, 25, "clearexit"),
            (4096, 1, 50, "resize"),
            (4097, 1, 50, "clearexit"),
        ]:
            self.assertEqual(methods.controller_branch(n, tiles, b), expected)
        self.assertEqual(
            [methods.budget_k(385, 50, f, s) for f in (False, True) for s in (False, True)],
            [193, 224, 256, 256],
        )

    def test_official_scorer_preserves_math_case_tabs_and_fullwidth(self):
        s = Sample("1", "x", ["A + x"], "HME100k", "", None)
        self.assertEqual(methods.official_ocr_score(s, "A+\nx"), 1)
        self.assertEqual(methods.official_ocr_score(s, "a+x"), 0)
        self.assertEqual(methods.official_ocr_score(s, "A\t+x"), 0)
        s.source, s.answers = "textVQA", ["two cats", "１２"]
        self.assertEqual(methods.official_ocr_score(s, "TWO\nCATS."), 1)
        self.assertEqual(methods.official_ocr_score(s, "12"), 0)

    def test_matrix_population_and_parts(self):
        self.assertEqual(len(suite.ocr_jobs()), 9)
        for model in set(suite.MODEL.values()):
            jobs = suite.matrix_jobs(model)
            self.assertEqual(len(set(a.name for a, _ in jobs)), 20)
            self.assertEqual(sum(a.kind == "full" for a, _ in jobs), 1)
            for a, dep in jobs:
                if a.kind in ("clearexit", "previt"):
                    self.assertEqual(dep, suite.method_names(model, a.budget)["adapt"])
        self.assertEqual(len(suite.matrix_jobs(lit.MAIN, (50,), tail=True)), 6)
        self.assertEqual(suite.arguments(["--parts", "p4,p0"]).parts, ("p0", "p4"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            suite.arguments(["--parts", "p5"])

    def test_shards_roundtrip_and_changed_manifest(self):
        rows = [dict(source="OCRBench", id=str(i)) for i in range(21)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            book = suite.Book(folder, rows)
            for i, r in enumerate(rows):
                book.page(r, writable=True)["cells"]["full"] = dict(score=i)
                if (i + 1) % 10 == 0:
                    book.flush()
            self.assertEqual(len(read(book.path(0))), 10)
            self.assertFalse(book.path(20).exists())
            book.flush()
            resumed = suite.Book(folder, rows)
            self.assertEqual(resumed.page(rows[20]), {"full": {"score": 20}})
            with self.assertRaises(ResumeMismatch):
                suite.Book(folder, rows[::-1])

    def test_missing_panel_restored_from_frozen_identity(self):
        cat, legacy = mock_catalog(91)
        sources = ("DocVQA", "ChartQA", "TextVQA", "OCRBench")
        cat.sources = {ds: {"fingerprint": ds} for ds in sources}
        cat.record = lambda ds, i: list(cat.records(ds))[i]
        main = {ds: {"rows": list(cat.records(ds))[:8]} for ds in sources}
        main["OCRBench"]["rows"] = list(cat.records("OCRBench"))[:400]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            before = frozen_panels(folder, cat, main, legacy)
            (folder / "cal_64.json").unlink()
            self.assertEqual(before, frozen_panels(folder, cat, main, legacy))

    def test_launch_dry_run_and_archived_budget(self):
        launcher = suite.ROOT / "scripts/overnight/launch_shield_l4.sh"
        subprocess.run(["bash", "-n", launcher], check=True)
        dry = subprocess.check_output(["bash", launcher, "--parts", "p0,p3", "--dry-run"], text=True)
        self.assertIn("27000s", dry)
        self.assertIn("via IAP", dry)
        estimate = runtime_estimate(suite.ROOT / "results/overnight")
        self.assertEqual(estimate["evaluations"]["p1"], 9000)
        self.assertLess(estimate["plus_20pct_hours"], estimate["ceiling_hours"])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(42)
        base, _ = qwen_fixture((5, 11, 17))
        cfg = copy.deepcopy(base.model.config)
        cfg.vision_config.patch_size = 16
        cfg.image_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id, cfg.video_token_id = (
            2,
            1,
            3,
            4,
        )
        cls.q = lit.LitmusAdapter(
            hf.Qwen3VLForConditionalGeneration(cfg).to(torch.bfloat16).eval(), real_processor()
        )
        cls.q.shield_pixel_backend = lit.pixel_backend(cls.q)["mode"]
        cls.taus = {"50": {"tau": 0.5}, "35": {"tau": 0.6}, "25": {"tau": 0.8}}
        cls.sample = Sample("0", "x", ["x"], "test", "fixture", None)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def evaluate(self, image, arm, **kwargs):
        return methods.evaluate(self.q, image, "x", self.sample, "ChartQA", arm, self.taus, **kwargs)

    @torch.inference_mode()
    def test_intern_native_resize_layout_thumbnail_slots_and_minimum(self):
        p = intern_processor()
        with Image.new("RGB", (1792, 448), "red") as im:
            im.paste("blue", (895, 0, 1792, 448))
            grid = methods.intern_canvas(p, im)
            native, meta = methods.prepare_intern(p, im, "x", grid)
            small, reduced = methods.prepare_intern(p, im, "x", grid, 768)
            self.assertEqual(meta["tiles"], 5)
            self.assertEqual(reduced["tiles"], 3)
            self.assertEqual(native["pixel_values"].shape[0], 5)
            self.assertEqual((small["input_ids"] == p.image_token_id).sum().item(), 768)
            self.assertTrue(reduced["thumbnail"])
            self.assertTrue(torch.equal(native["pixel_values"][-1], small["pixel_values"][-1]))
            _, impossible = methods.prepare_intern(p, im, "x", grid, 63)
            self.assertTrue(impossible["unattainable_target"])
            self.assertEqual(impossible["tiles"], 1)

    @torch.inference_mode()
    def test_tile_port_group_integrity_irregular_keep_and_decode(self):
        for feature_layer in (-1, -2):
            a, b = intern_fixture(feature_layer, tiles=3, depth=12)
            a.processor = SimpleNamespace(
                image_processor=SimpleNamespace(image_mean=[0.5] * 3, image_std=[0.5] * 3)
            )
            self.assertEqual(diag.tile_parity(a, b)["cached_step_max_abs_error"], 0)
            g = a.grid(b)
            pixels = b["pixel_values"].clone()
            pixels[0].zero_()
            pixels[1].fill_(0.5)
            packed, thw = methods.selector_inputs(a, dict(b, pixel_values=pixels))
            masks = methods.official_masks(packed, thw, 0)
            self.assertEqual([len(v) for v in masks], [1, 1, g.groups])
            # Inspect exact spatial RGB patches in the packed selector stream.
            y = (pixels * 0.5 + 0.5)[2]
            view = packed.reshape(3, g.groups, 4, 3, g.patch, g.patch)
            group = g.width + 1
            for part, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                top, left = (2 + dy) * g.patch, (2 + dx) * g.patch
                self.assertTrue(
                    torch.equal(view[2, group, part], y[:, top : top + g.patch, left : left + g.patch])
                )
            k = sum(map(len, masks))
            method = methods.matched_method(a, methods.Arm("tile", "tile_mask"), k)
            merged, _, ids = a.pruned_features(dict(b, _tile_keep=masks), g, method)
            self.assertEqual(ids.tolist(), [0, g.groups] + list(range(2 * g.groups, 3 * g.groups)))
            # Independent one-tile reference: retain CLS + original raster patches, run
            # each native block, then gather in pixel-shuffle channel order.
            from .adapters import patch_indices

            layout = patch_indices(g, a.device)
            check = []
            for i, keep in enumerate(masks):
                patches = layout[keep].flatten()
                native_ids = patches.sort().values
                seq = torch.cat([torch.zeros(1, dtype=torch.long), native_ids])
                h = a.visual.embeddings(b["pixel_values"][i : i + 1])[:, seq]
                for layer, block in enumerate(a.blocks):
                    h = block(h)
                    if layer == len(a.blocks) - 2:
                        penultimate = h
                h = a.visual.layernorm(h) if feature_layer == -1 else penultimate
                restored = h[:, torch.searchsorted(seq, patches)].reshape(1, len(keep), -1)
                check.append(a.projector(restored)[0])
            torch.testing.assert_close(merged, torch.cat(check), rtol=1e-5, atol=1e-6)
            state = a.prefill(dict(b, _tile_keep=masks), method)
            token = state.logits[:, -1].argmax(-1)
            next_logits, _ = a.decode_step(
                token, state.cache, F.pad(state.mask, (0, 1), value=1), state.next_position
            )
            slots = (b["input_ids"][0] == a.image_id).nonzero().flatten()
            retain = b["input_ids"][0] != a.image_id
            retain[slots[ids]] = True
            tokens = torch.cat((b["input_ids"][:, retain], token.view(1, 1)), 1)
            embeds = a.model.get_input_embeddings()(tokens)
            embeds[tokens == a.image_id] = torch.cat(check)
            pos = torch.cat((retain.nonzero().flatten(), torch.tensor([b["input_ids"].numel()])))
            ref = a.text(
                inputs_embeds=embeds,
                position_ids=pos[None],
                attention_mask=torch.ones_like(tokens),
                use_cache=False,
                return_dict=True,
            )
            torch.testing.assert_close(
                next_logits, a.model.lm_head(ref.last_hidden_state[:, -1:]), rtol=1e-5, atol=1e-6
            )

    @torch.inference_mode()
    def test_same_schedule_ragged_counts_and_absent_never_solves(self):
        a, b = intern_fixture(tiles=3, depth=13)
        grid = a.grid(b)
        for mode, calls in (("absent", 0), ("cached_L5", 1), ("recomputed", 2)):
            for grad in (False, True):
                for anchors in (False, True):
                    arm = methods.Arm("attribution", "clearexit", residual=mode, sobel=grad, anchors=anchors)
                    method = methods.matched_method(a, arm, 65)
                    with patch("torch.linalg.eigh", wraps=torch.linalg.eigh) as eigen:
                        _, _, ids = a.pruned_features(b, grid, method)
                        self.assertEqual(eigen.call_count, calls)
                    self.assertEqual(torch.bincount(ids // grid.groups).tolist(), [22, 22, 21])
                    if mode == "absent" and not grad and not anchors:
                        self.assertEqual(
                            ids.tolist(), list(range(22)) + list(range(64, 86)) + list(range(128, 149))
                        )
        pre = methods.matched_method(a, methods.Arm("previt", "previt"), 65)
        self.assertEqual(a.prefill(b, pre).groups, 65)

    def test_raw_floor_restore_and_optional_alignment(self):
        mask = [torch.tensor([1, 3, 91, 253, 260, 271])]
        kept, stats = methods.restore_groups(mask, 272, floor=True)
        missing = [i for i in range(272) if i not in mask[0].tolist()]
        self.assertEqual(kept[0].tolist(), sorted(mask[0].tolist() + missing[:250]))
        self.assertEqual(stats["floor_added"], 250)
        self.assertEqual(stats["snap32_added"], 0)
        raw = [torch.arange(257)]
        self.assertEqual(len(methods.restore_groups(raw, 300, floor=True)[0][0]), 257)
        self.assertEqual(methods.restore_groups(raw, 300, floor=True, snap=True)[1]["snap32_added"], 31)

    def test_real_outer_clock_hooks_floor_bypass_and_matched_geo(self):
        with Image.new("RGB", (512, 512), "white") as im:
            with patch.object(
                methods, "official_masks", side_effect=AssertionError("small bypass invoked selector")
            ):
                small = self.evaluate(im, methods.Arm("pixelprune_adapt_50", "pixel", 50, True))
            self.assertTrue(small["bypass_native_full"])
            self.assertEqual(small["kept_tokens"], 256)
        with Image.new("RGB", (544, 512), "white") as im:
            for kind in ("resize", "clearexit", "previt", "geo_pre", "geo_post", "pixel"):
                arm = methods.Arm(
                    "geoprune_pre_merger_adapt_50" if kind == "geo_pre" else kind, kind, 50, True
                )
                cell = self.evaluate(
                    im, arm, target_k=259 if kind in ("clearexit", "previt", "geo_pre", "geo_post") else None
                )
                self.assertIsNone(cell["error"])
                self.assertGreaterEqual(
                    cell["e2e_ttft_ms"] + 1e-7, cell["preprocess_ms"] + cell["model_ttft_ms"]
                )
                self.assertAlmostEqual(
                    cell["e2e_ttft_ms"], cell["preprocess_ms"] + cell["model_wall_to_first_ms"], places=6
                )
                self.assertGreaterEqual(cell["preprocess_ms"], cell["resize_ms"])
                self.assertGreaterEqual(cell["model_ttft_ms"], cell["vit_ms"] + cell["llm_prefill_ms"])
                if kind in ("clearexit", "previt", "geo_pre", "geo_post"):
                    self.assertEqual(cell["kept_tokens"], 259)
                if kind == "pixel":
                    self.assertEqual((cell["kept_tokens"], cell["official_k"]), (256, 1))
            arm = methods.Arm("geoprune_pre_merger_adapt_50", "geo_pre", 50, True, True)
            self.assertEqual(self.evaluate(im, arm)["kept_tokens"], methods.budget_k(272, 50, True, True))

    def test_live_dispatch_replay_and_oom_isolation(self):
        with Image.new("RGB", (544, 512), "white") as im:
            arm = methods.Arm("naive_resize_adapt_50", "resize", 50, True, True)
            full = self.evaluate(im, arm, dispatch=True)
            self.assertEqual((full["dispatch_budget"], full["chosen_branch"]), (50, "resize"))
            live = self.evaluate(
                im, methods.Arm("controller_50", "controller", 50, True, True), replay={"resize": full}
            )
            self.assertEqual(live["first_token_id"], full["first_token_id"])
            self.assertEqual(live["prediction"], full["prediction"])
            self.assertEqual(live["decode_limit"], 1)
            with (
                patch.object(self.q, "run_prepared", side_effect=torch.OutOfMemoryError("fixture OOM")),
                patch("torch.cuda.empty_cache") as clear,
            ):
                cell = self.evaluate(im, methods.Arm("full", "full"))
                self.assertTrue(cell["oom"])
                self.assertIsNone(cell["e2e_ttft_ms"])
                clear.assert_called_once()
            self.assertIsNone(self.evaluate(im, arm)["error"])

    def test_glyph_deflation_matches_svd_and_paired_page_bootstrap(self):
        x = torch.randn(11, 4, 8)
        fg = torch.arange(11) % 3 == 0
        for z in (x, x.mean(1, keepdim=True)):
            result = diag.rank_curve(z, fg, ~fg)
            y = z.flatten(0, 1).double()
            _, _, v = torch.linalg.svd(y, full_matrices=False)
            for rank in (0, 1, 2, 4):
                resid = y - (y @ v[:rank].T) @ v[:rank]
                ref = diag.auc(resid.norm(dim=-1).reshape(11, -1).mean(1), fg, ~fg)
                self.assertAlmostEqual(result[str(rank)], ref)
        layers = diag.glyph_page(self.q, 42)["layers"]
        self.assertEqual(len(layers), len(self.q.blocks) + 3)
        results = diag.paired_curves({"42": {"layers": layers}, "43": {"layers": layers}}, draws=128)
        self.assertEqual(results["final_merger"]["group_minus_patch"]["1"]["ci95"], [0, 0])
        self.assertEqual(results["block_0"]["patch_first"]["0"]["paired_delta_from_raw"]["ci95"], [0, 0])

    @torch.inference_mode()
    def test_full_glyph_probe_both_archive_identities_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "glyph_layers.json"
            diag.glyph_probe(path, self.q)
            doc = read(path)
            self.assertEqual(doc["reference_pages_sha256"], diag.GLYPH_DIGEST)
            for name in ("qwen3_8b", "internvl3_8b"):
                ref = read(suite.ROOT / "results/overnight" / lit.NIGHT / name / "audit.json")["images"]
                self.assertEqual(set(doc["pages"]), set(ref))
                for seed, actual in doc["pages"].items():
                    self.assertEqual(actual["image_sha256"], ref[seed]["image_sha256"])
                    if name == "qwen3_8b":
                        self.assertEqual(
                            [actual[k] for k in ("foreground", "background", "groups")],
                            [ref[seed][k] for k in ("foreground", "background", "groups")],
                        )
            with patch.object(
                diag, "glyph_page", side_effect=AssertionError("Repeated a frozen vision forward")
            ):
                diag.glyph_probe(path, self.q)

    def test_unlabeled_calibration_frozen_before_scoring(self):
        rows = [{"source": "DocVQA", "id": str(i), "image_sha256": str(i)} for i in range(64)]
        cat = SimpleNamespace(image=lambda row: Image.new("RGB", (32, 32), "white"))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = diag.calibrate(folder, self.q, cat, rows)
            self.assertEqual(set(result), {"50", "35", "25"})
            self.assertTrue(all(v["tau"] > 0 and len(v["kept"]) == 64 for v in result.values()))
            with patch.object(cat, "image", side_effect=AssertionError("Calibrated a second time")):
                self.assertEqual(result, diag.calibrate(folder, self.q, cat, rows))
                with self.assertRaises(ResumeMismatch):
                    diag.calibrate(folder, self.q, cat, rows[::-1])

    def test_encoded_scan_cache_preserves_rgb_and_unlabeled_reads(self):
        data = io.BytesIO()
        Image.new("RGB", (101, 73), "white").save(data, format="PNG")
        item = {"image": {"bytes": data.getvalue()}}
        cat = Catalog.__new__(Catalog)
        cat.processor, cat.images = self.q.processor, {"DocVQA": [item, item]}
        cat.cache, cat.encoded_geometry = {}, {}
        with patch.object(cat, "geometry", wraps=cat.geometry) as geometry:
            one, two = [cat.record("DocVQA", i) for i in (0, 1)]
            geometry.assert_called_once()
        self.assertEqual(one["image_sha256"], two["image_sha256"])
        self.assertNotEqual(one["id"], two["id"])
        with cat.image(one) as im:
            self.assertEqual(im.size, (101, 73))
        with self.assertRaisesRegex(ValueError, "image changed"):
            cat.image(dict(two, image_sha256="different"))

    def test_partial_ocr_checkpoint_and_cross_part_reuse(self):
        row = dict(dataset="OCRBench", source="OCRBench", id="1", native_qwen4_n=256, image_sha256="fixture")
        panels = dict(
            panel_160=[row],
            ocrbench_1000=[
                dict(row, in_legacy_400=False, in_fresh_600=True, image_disjoint_from_legacy_400=True)
            ],
        )
        with Image.new("RGB", (512, 512), "white") as im, tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(out_dir=Path(tmp))
            cat = SimpleNamespace(sample=lambda r: replace(self.sample, payload=im))
            books = {}
            stage = suite.Stage("p1", args, self.q, panels, cat, self.taus, books)

            def interrupt(*args, **kw):
                if books["p1/ocrbench"].page(row):
                    raise suite.Preempted()
                return methods.evaluate(*args, **kw)

            with patch.object(suite, "evaluate", side_effect=interrupt), self.assertRaises(suite.Preempted):
                stage.run()
            books["p1/ocrbench"].flush()
            with patch.object(suite, "evaluate", wraps=methods.evaluate) as calls:
                suite.Stage("p1", args, self.q, panels, cat, self.taus, {}).run()
                self.assertEqual(calls.call_count, 8)
            books = {}
            matrix = suite.Stage("p2", args, self.q, panels, cat, self.taus, books)
            with patch.object(suite, "evaluate", wraps=methods.evaluate) as calls:
                matrix.cohort("matrix", "panel_160", suite.matrix_jobs(lit.MAIN))
                self.assertEqual(calls.call_count, 14)
            self.assertEqual((matrix.counts["attempted"], matrix.counts["shared"]), (14, 6))
            self.assertTrue(books["p2/matrix"].page(row)["full"]["reused_observation"])

    @torch.inference_mode()
    def test_qwen8_first_cut_uses_l8_and_the_realized_k(self):
        base, batch = qwen_fixture((8, 16, 24))
        a = lit.LitmusAdapter(base.model)
        arm = methods.Arm("clearexit_L8_matched_35", "clearexit", 35)
        m = methods.matched_method(a, arm, 31)
        self.assertEqual(m.stages, ((8, 0.35),))
        lengths = []
        with contextlib.ExitStack() as hooks:
            for block in a.blocks:
                hooks.callback(
                    block.register_forward_hook(lambda mod, args, out: lengths.append(len(out))).remove
                )
            self.assertEqual(a.prefill(batch, m).groups, 31)
        self.assertEqual(lengths, [320] * 9 + [124] * 18)

    @torch.inference_mode()
    def test_both_knee_decoder_protocols_and_resume(self):
        intern, _ = intern_fixture()
        with tempfile.TemporaryDirectory() as tmp, patch.object(lit, "KS", (32, 64, 288)):
            for label, adapter in (("internvl3_8b", intern), ("qwen3_8b", self.q)):
                path = Path(tmp) / f"roofline_{label}.json"
                diag.knee(path, adapter)
                report = read(path)
                self.assertEqual(report["timing_backend"], "perf_counter_cpu_fixture")
                self.assertEqual([r["K"] for r in report["rows"]], [32, 64, 288])
                self.assertTrue(all(r["batch_size"] == 1 and r["median_ms"] > 0 for r in report["rows"]))
                with patch.object(adapter.text, "forward", side_effect=AssertionError("Repeated knee")):
                    diag.knee(path, adapter)

    def test_live_matrix_and_all_auxiliaries_resume_through_real_qwen(self):
        row = dict(
            dataset="DocVQA",
            source="DocVQA",
            id="0",
            image_sha256="fixture",
            native_qwen4_n=272,
            image_size=[544, 512],
            block_contrast_density=0,
        )
        panels = {p: [row] for p in ("panel_160", "replay_32", "factorial_128")}
        panels["docvqa_tail_extra"] = []
        with Image.new("RGB", (544, 512), "white") as image, tempfile.TemporaryDirectory() as tmp:
            cat = SimpleNamespace(sample=lambda r: replace(self.sample, payload=image))
            args = SimpleNamespace(out_dir=Path(tmp), legacy_root=Path(tmp))
            books = {}
            stage = suite.Stage("p2", args, self.q, panels, cat, self.taus, books)
            stage.run()
            matrix = books["p2/matrix"].page(row)
            self.assertEqual(len(matrix), 20)
            for b in methods.BUDGETS:
                names = suite.method_names(lit.MAIN, b)
                self.assertEqual(matrix[names["clear"]]["kept_tokens"], matrix[names["adapt"]]["kept_tokens"])
                self.assertEqual(
                    matrix[names["previt"]]["kept_tokens"], matrix[names["adapt"]]["kept_tokens"]
                )
                live = books["p2/controller"].page(row)[f"controller_{b}"]
                self.assertTrue(live["reused_observation"])
                self.assertEqual(live["e2e_ttft_ms"], matrix[names["adapt"]]["e2e_ttft_ms"])
            repeats = books["p2/controller_repeats"].page(row)
            self.assertEqual(len(repeats), 9)
            self.assertTrue(all(c["decode_limit"] == 1 and c["score"] is not None for c in repeats.values()))
            for c in books["p2/pixel_k_replay"].page(row).values():
                self.assertEqual(c["requested_k"], matrix[c["target_source"]]["kept_tokens"])
            with patch.object(
                suite, "evaluate", side_effect=AssertionError("Repeated a completed evaluation")
            ):
                suite.Stage("p2", args, self.q, panels, cat, self.taus, {}).run()
            summary(args.out_dir, {"p2": {"status": "complete"}})
            self.assertIn("p2/controller", (args.out_dir / "summary_shield.md").read_text())

    @torch.inference_mode()
    def test_intern_controller_uses_live_native_canvas_and_matched_schedule(self):
        base, _ = intern_fixture(-2, tiles=1, side=448, patch_size=14, depth=13)
        base.model.config.image_token_id = 2
        a = type(base)(base.model, intern_processor())
        with Image.new("RGB", (896, 448), "white") as im:

            def evaluate(arm, **kw):
                return methods.evaluate(a, im, "x", self.sample, "ChartQA", arm, self.taus, **kw)

            donor = evaluate(methods.Arm("internvl_resize_adapt_50", "resize", 50, True, True))
            self.assertEqual((donor["native_tiles"], donor["tiles"], donor["kept_tokens"]), (3, 1, 256))
            cut = evaluate(
                methods.Arm("clearexit_matched_50", "clearexit"), target_k=donor["kept_tokens"], dispatch=True
            )
            self.assertEqual(cut["chosen_branch"], "clearexit")
            self.assertEqual(cut["l11_per_tile"], [86, 85, 85])
            self.assertEqual(cut["actual_exit_quotas"], {5: [205] * 3, 11: [86, 85, 85]})
            self.assertEqual(cut["eigensolve_calls"], 1)
            repeat = evaluate(
                methods.Arm("controller_50", "controller", 50, True, True), replay={"clearexit": cut}
            )
            self.assertEqual(repeat["first_token_id"], cut["first_token_id"])
            pixel = evaluate(methods.Arm("pixelprune_tile_adapt_50", "pixel", 50, True))
            self.assertEqual(pixel["per_tile_kept"], [254, 1, 1])
            self.assertEqual(pixel["kept_tokens"], 256)


if __name__ == "__main__":
    unittest.main()
