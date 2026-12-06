"""Offline evaluator boundaries, scorer references, native audits and recovery."""

import contextlib
import io
import math
import py_compile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from . import run_overnight_suite as runner
from .adapters import InternVL3Adapter
from .benchmark_plan import plan
from .checkpoints import ResumeMismatch, read
from .datasets_eval import (
    Sample,
    extract_choice_letter,
    load_samples,
    parse_sample,
    sample_order,
    score_answer,
)
from .scorers import Grid, Method, Selection, post_indices, residual_norm, spatial_order, spectrum
from .spectral_audit import auc, audit_page
from .test_adapters import intern_fixture, qwen_fixture


class ProcessorFixture:
    """Scale pixels into the two real model fixtures' native layouts."""

    def __init__(self, template, intern):
        self.template, self.intern = template, intern
        self.tokenizer = SimpleNamespace(eos_token_id=1, decode=lambda ids, **kw: "A")

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"][1]["text"]

    def __call__(self, text, images, **kwargs):
        import numpy as np

        size = (64, 32) if self.intern else (40, 32)
        rgb = torch.from_numpy(np.array(images[0].resize(size))).permute(2, 0, 1).float() / 255
        if self.intern:
            pixels = torch.stack(rgb.chunk(2, dim=-1))
        else:
            rgb = rgb.reshape(3, 8, 2, 2, 10, 2, 2).permute(1, 4, 2, 5, 0, 3, 6)
            pixels = rgb.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(320, 24)
        return dict(self.template, pixel_values=pixels)


def with_processor(pair):
    adapter, batch = pair
    adapter.processor = ProcessorFixture(batch, isinstance(adapter, InternVL3Adapter))
    return adapter


class SuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(73)
        torch.set_num_threads(2)

    def test_compile(self):
        with tempfile.TemporaryDirectory() as folder:
            for source in Path(__file__).parent.glob("*.py"):
                py_compile.compile(str(source), cfile=str(Path(folder) / (source.name + "c")), doraise=True)

    def test_plan(self):
        stages = plan()
        main = "qwen3_4b_main"
        ablation = "qwen3_4b_ablation"
        core = (main, ablation, "qwen3_8b", "internvl3_8b")
        self.assertEqual(sum(sum(stages[k].datasets.values()) * len(stages[k].methods) for k in core), 27420)
        for stage in stages.values():
            for m in stage.methods:
                m.validate(stage.depth, stage.taps[0] if stage.taps else 5)
        ds4 = {
            "OCRBench": 400,
            "DocVQA": 200,
            "ChartQA": 200,
            "TextVQA": 200,
            "MMBench": 200,
            "CV-Bench-Count": 120,
        }
        small = {"OCRBench": 200, "DocVQA": 100, "ChartQA": 100}
        ds8 = {"OCRBench": 250, "DocVQA": 120, "ChartQA": 120, "MMBench": 120}
        for key, ds in zip(core, (ds4, small, ds8, dict(small, MMBench=100))):
            self.assertEqual(stages[key].datasets, ds)
        for key in core:
            stage = stages[key]
            first, mid, end = (8, 16, 24) if key == "qwen3_8b" else (5, 11, 17)
            eq50 = ((first, 0.80), (mid, 0.50))
            one = ((first, 0.50),)
            if key == ablation:
                schedules = dict.fromkeys(
                    (
                        "clearexit_eq_50",
                        "abl_no_ewsg_50",
                        "abl_no_grad_50",
                        "abl_no_anchors_50",
                        "abl_zero_ds_50",
                        "abl_uniform_50",
                        "clearexit_adapt_50",
                    ),
                    eq50,
                )
                schedules["clearexit_L5_adapt_50"] = one
            else:
                schedules = {"full": ()}
                for kind in ("divprune", "dart", "geoprune"):
                    if kind == "dart" and key == "internvl3_8b":
                        continue
                    for pct in (50, 35) if key == main else (50,):
                        schedules[f"{kind}_{pct}"] = ((26 if key == "qwen3_8b" else 23, pct / 100),)
                schedules.update(previt_grad_50=((-1, 0.50),), clearexit_eq_50=eq50)
                schedules[f"clearexit_L{first}_eq_50"] = one
                schedules["clearexit_eq_35"] = ((first, 0.75), (mid, 0.50), (end, 0.35))
                if key == main:
                    schedules["clearexit_adapt_50"] = eq50
            self.assertEqual({m.name: m.stages for m in stage.methods}, schedules)
            for m in stage.methods:
                if not m.stages:
                    continue
                adaptive = "adapt" in m.name
                self.assertEqual((m.min_tokens, m.snap_32), (256 if adaptive else 0, adaptive))
                for groups in (1, 18, 127, 197, 255, 256, 257, 499, 513, 1001):
                    for _, ratio in m.stages:
                        raw = math.ceil(groups * ratio)
                        for tiles in (1, 3):
                            k = 32 * math.ceil(max(256 / tiles, raw) / 32) if adaptive else raw
                            self.assertEqual(m.count(groups, ratio, tiles), min(groups, k), (key, m.name))

    def test_addon_plan(self):
        stages = plan()
        iso, fair, sens, eight = (
            stages[k]
            for k in ("qwen3_4b_ewsg_iso", "qwen3_4b_plateau_fair", "qwen3_4b_sensitivity", "qwen3_8b_adapt")
        )
        for stage, core in (
            (iso, "qwen3_4b_ablation"),
            (fair, "qwen3_4b_main"),
            (sens, "qwen3_4b_ablation"),
            (eight, "qwen3_8b"),
        ):
            ref = stages[core]
            self.assertEqual(
                (stage.model, stage.depth, stage.taps, stage.datasets),
                (ref.model, ref.depth, ref.taps, ref.datasets),
            )
        ref = Method("ref", "clearexit_v2", ((5, 0.80), (11, 0.50)), min_tokens=0, snap_32=False)
        self.assertEqual(
            iso.methods,
            tuple(
                replace(
                    ref,
                    name=f"iso_L{i}_{label}_50",
                    stages=((i, 0.50),),
                    use_early_window=label.startswith("ewsg"),
                    use_grad="full" in label,
                    use_anchors="full" in label,
                )
                for i in (11, 17)
                for label in (
                    ("cur_spec_only", "ewsg_only", "cur_full", "ewsg_full")
                    if i == 11
                    else ("cur_spec_only", "ewsg_only")
                )
            ),
        )
        expected = [
            replace(ref, name=f"sens_floor_{n}", min_tokens=n, snap_32=True) for n in (128, 192, 320, 384)
        ]
        expected.extend(
            replace(ref, name=name, **{field: value})
            for name, field, value in (
                ("sens_anchor_05", "anchor_ratio", 0.05),
                ("sens_anchor_20", "anchor_ratio", 0.20),
                ("sens_grad_05", "grad_weight", 0.5),
                ("sens_grad_20", "grad_weight", 2.0),
            )
        )
        self.assertEqual(list(sens.methods), expected)
        for stage, configs in (
            (
                fair,
                (
                    ("divprune_adapt_50", "divprune", ((23, 0.5),)),
                    ("geoprune_adapt_50", "geoprune", ((23, 0.5),)),
                    ("previt_grad_adapt_50", "previt_grad", ((-1, 0.5),)),
                    ("clearexit_L5_adapt_50", "clearexit_v2", ((5, 0.5),)),
                ),
            ),
            (
                eight,
                (
                    ("divprune_adapt_50", "divprune", ((26, 0.5),)),
                    ("previt_grad_adapt_50", "previt_grad", ((-1, 0.5),)),
                    ("clearexit_adapt_50", "clearexit_v2", ((8, 0.8), (16, 0.5))),
                    ("clearexit_L8_adapt_50", "clearexit_v2", ((8, 0.5),)),
                ),
            ),
        ):
            self.assertEqual(
                stage.methods,
                tuple(
                    Method(name, kind, schedule, min_tokens=256, snap_32=True)
                    for name, kind, schedule in configs
                ),
            )
            for groups, budget in (
                (80, 80),
                (255, 255),
                (256, 256),
                (257, 256),
                (512, 256),
                (513, 288),
                (1025, 544),
            ):
                for method in stage.methods:
                    self.assertEqual(method.count(groups, method.stages[-1][1]), budget, method.name)

    def test_stage_selection(self):
        core = ["qwen3_4b_main", "qwen3_4b_ablation", "qwen3_8b", "internvl3_8b"]
        addon = ["qwen3_4b_ewsg_iso", "qwen3_4b_plateau_fair", "qwen3_4b_sensitivity", "qwen3_8b_adapt"]
        self.assertEqual(list(plan()), core + addon)

        def complete(args, name, stage, adapter, state, healthy):
            state["status"] = "complete"

        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(runner, "stage_work", side_effect=complete) as work,
            patch.object(runner, "load_model"),
            patch.object(runner, "release"),
        ):
            for flags, expected in (
                ([], core),
                (["--stages", "all"], core),
                (["--stages", "addon"], addon),
                (["--stages", f"{addon[2]}, {core[1]}"], [core[1], addon[2]]),
            ):
                work.reset_mock()
                self.assertEqual(runner.run(runner.arguments(["--out-dir", tmp, *flags])), 0)
                self.assertEqual([call.args[1] for call in work.call_args_list], expected)
            with self.assertRaisesRegex(SystemExit, "Unknown stages"):
                runner.run(runner.arguments(["--stages", "typo"]))

    def test_scoring(self):
        def score(ds, pred, answers, source=""):
            return score_answer(ds, pred, Sample("s", "", answers, source, "", None))

        self.assertEqual(score("DocVQA", "ABXY", ["abcd"]), 0.5)
        self.assertEqual(score("DocVQA", "AXYZ", ["abcd"]), 0)
        self.assertEqual(score("ChartQA", "105", ["100"]), 1)
        self.assertEqual(score("ChartQA", "105.1", ["100"]), 0)
        self.assertEqual(score("ChartQA", "50%", ["0.5"]), 1)
        self.assertEqual(score("ChartQA", "0", ["0"]), 1)
        self.assertEqual(score("TextVQA", "The two!", ["2", "Two", "other"]), 2 / 3)
        self.assertEqual(score("TextVQA", "three", ["3"] * 4), 1)
        self.assertEqual(score("OCRBench", "Recognized ＡbＣ", ["abc"]), 1)
        self.assertEqual(score("OCRBench", "X + y", ["X+y"], "HME100k"), 1)
        self.assertEqual(score("OCRBench", "x+y", ["X+y"], "HME100k"), 0)
        self.assertEqual(score("MMBench", "B or A", ["B"]), 0)
        self.assertEqual(score("MMBench", "Option (B).", ["B"]), 1)
        row = dict(
            image=Image.new("RGB", (5, 7)),
            question="How many?",
            answer="(F)",
            task="Count",
            choices=list("012345"),
        )
        sample = parse_sample(row, 42, "CV-Bench-Count")
        self.assertIn("(F) 5", sample.question)
        self.assertEqual(score_answer("CV-Bench-Count", "(F)", sample), 1)

    def test_choice_extraction(self):
        cases = {
            " a ": "A",
            "(a)": "A",
            "[A]": "A",
            "A.": "A",
            "A)": "A",
            "A] text": "A",
            "A: sunny": "A",
            "A - sunny": "A",
            "C. Mountainous": "C",
            "A. sunny": "A",
            "(B) 3": "B",
            "The answer is C.": "C",
            "Answer: B. north": "B",
            "oPtIoN [d]": "D",
            "From the chart, the answer is (C).": "C",
            "I choose option B because it fits.": "B",
            "I choose option A because it fits.": "A",
            "  [f] 5": "F",
            "B!": "B",
            "": None,
            "A cat sits on the mat": None,
            "The answer is a cat": None,
            "Cat": None,
            "(B]": None,
            "[A": None,
            "B or A": None,
            "The mountains are high.": None,
            "adoption B": None,
            "Option Blue": None,
            "Answer: 3": None,
        }
        for pred, label in cases.items():
            with self.subTest(pred=pred):
                self.assertEqual(extract_choice_letter(pred), label)
                for ds in ("MMBench", "CV-Bench-Count"):
                    sample = Sample("id", "", [label or "A"], "", "", None)
                    self.assertEqual(score_answer(ds, pred, sample), float(label is not None))
                    sample.answers = ["Z"]
                    self.assertEqual(score_answer(ds, pred, sample), 0)

    def test_stratification(self):
        class Meta:
            column_names = ["question_type"]

            def __len__(self):
                return 50

            def select_columns(self, cols):
                return self

            def __getitem__(self, item):
                return {"question_type": ["small"] * 10 + ["large"] * 40}

        order = sample_order(Meta(), "OCRBench", 42)
        self.assertEqual(order, sample_order(Meta(), "OCRBench", 42))
        self.assertEqual(len(set(order)), 50)
        self.assertEqual(sum(i < 10 for i in order[:20]), 4)
        self.assertNotEqual(order, sample_order(Meta(), "OCRBench", 43))

    def test_split_loader_and_safe_sync(self):
        class Rows(list):
            features = {}
            _fingerprint = "test-fingerprint"

        rows = Rows(
            [
                dict(image=Image.new("RGB", (2, 2)), question="How many?", answer="2"),
                dict(question="corrupt row"),
                dict(image=Image.new("RGB", (3, 3)), query="Where?", label=["here"]),
            ]
        )

        def get_builder(repo, config):
            if repo == "lmms-lab/ChartQA":
                raise OSError("fixture mirror unavailable")
            return SimpleNamespace(
                info=SimpleNamespace(builder_name="parquet", features={}),
                config=SimpleNamespace(data_files={"train": ["train.parquet"], "test": ["test.parquet"]}),
            )

        def get_dataset(repo, *, data_files, features, split):
            self.assertEqual((repo, split, data_files), ("parquet", "test", {"test": ["test.parquet"]}))
            return rows

        fake = SimpleNamespace(
            Image=type("HFImage", (), {}), load_dataset_builder=get_builder, load_dataset=get_dataset
        )
        with patch.dict("sys.modules", {"datasets": fake}):
            samples, source = load_samples("ChartQA", 2, 42)
            self.assertEqual(len(samples), 2)
            self.assertEqual(source["repo"], "lmms-lab-encoder/ChartQA")
            self.assertEqual(len(source["prior_errors"]), 1)
            self.assertTrue(all(len(s.image_sha256) == 64 for s in samples))
        args = runner.arguments(
            ["--out-dir", "/tmp/suite with spaces", "--gcs-sync-uri", "gs://bucket/results"]
        )
        with (
            patch.object(runner.subprocess, "run", side_effect=FileNotFoundError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            runner.sync(args)
            call = runner.subprocess.run.call_args
            self.assertEqual(
                call.args[0],
                [
                    "gcloud",
                    "storage",
                    "rsync",
                    "-r",
                    str(args.out_dir.resolve()),
                    "gs://bucket/results",
                    "--quiet",
                ],
            )
            self.assertTrue(call.kwargs["check"])

    def test_exact_selections(self):
        x = torch.randn(50, 17)
        unit = torch.nn.functional.normalize(x, dim=-1)
        dist = 1 - unit @ unit.T
        dist.fill_diagonal_(torch.inf)
        selected = [dist.amin(1).argmax().item()]
        while len(selected) < 13:
            d = dist[:, selected].amin(1)
            d[selected] = -torch.inf
            selected.append(d.argmax().item())
        self.assertEqual(post_indices("divprune", x, 13).tolist(), sorted(selected))
        duplicate_ids = post_indices("divprune", torch.ones_like(x), 13)
        self.assertEqual(len(duplicate_ids.unique()), 13)
        pivots = x.norm(dim=1).argsort(descending=True)[:4]
        redund = (unit @ unit[pivots].T).amax(1)
        redund[pivots] = -torch.inf
        self.assertEqual(post_indices("dart", x, 13).tolist(), redund.argsort()[:13].sort().values.tolist())
        _, s, v = torch.linalg.svd(x, full_matrices=False)
        eig, lead = spectrum(x)
        torch.testing.assert_close(eig.flip(0), s.square(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(residual_norm(x, lead), residual_norm(x, v[0]))
        self.assertEqual(
            post_indices("geoprune", x, 13).tolist(),
            residual_norm(x, v[0]).argsort(descending=True)[:13].sort().values.tolist(),
        )

    def test_gated_collapse_and_anchors(self):
        grid = Grid(8, 8, 1)
        m = Method(
            "gated",
            "clearexit_v2",
            ((0, 0.75), (2, 0.5)),
            rank_gated=True,
            use_grad=False,
            use_anchors=False,
            min_tokens=0,
            snap_32=False,
        )
        lucid = torch.randn(1, 64, 8)
        for collapsed in (True, False):
            state = Selection(grid, m, torch.ones(256, 3))
            state.choose(0, 0, lambda: lucid)
            ids = state.ids.clone()
            later = torch.randn(48, 8)
            if collapsed:
                later[:, 0] += 100
            eig, direction = spectrum(later)
            energy = eig[-1] / eig.sum()
            self.assertEqual(energy.item() >= 0.6, collapsed)
            cached = state.cache.gather(1, ids).flatten()
            score = (cached - cached.mean()) / cached.std(unbiased=False)
            if not collapsed:
                local = residual_norm(later, direction)
                weight = (1 - energy) ** 2
                score = (1 - weight) * score + weight * (local - local.mean()) / local.std(unbiased=False)
            expected = ids[:, score.argsort(descending=True)[:32]].sort().values
            state.choose(2, 0, lambda: later.unsqueeze(0))
            self.assertTrue(torch.equal(expected, state.ids))

    def test_anchor_ratio_and_gradient_weight(self):
        grid = Grid(8, 8, 1)
        method = Method(
            "weights", "clearexit_v2", ((0, 0.5),), use_early_window=False, min_tokens=0, snap_32=False
        )
        self.assertEqual((method.anchor_ratio, method.grad_weight), (0.1, 1.0))
        for field, values in (("anchor_ratio", (-0.01, 1.01, math.nan)), ("grad_weight", (-0.01, math.nan))):
            for value in values:
                with self.assertRaises(ValueError):
                    replace(method, **{field: value}).validate(1, 0)
        pixels = torch.zeros(256, 3)
        residual = torch.arange(64, dtype=torch.float)
        gradient = residual.flip(0)[None, :]
        features = torch.zeros(1, 64, 4)
        # Opposing rankings give the lower half for weight > 1, the upper half for weight < 1.
        with (
            patch("exp_v2.scorers.residual_norm", return_value=residual),
            patch.object(Grid, "gradient", return_value=gradient),
        ):
            for weight in (0.0, 0.5, 2.0):
                m = replace(method, grad_weight=weight, use_anchors=False)
                m.validate(1, 0)
                state = Selection(grid, m, pixels)
                state.choose(0, 0, lambda: features)
                start = 32 if weight < 1 else 0
                self.assertEqual(state.ids.tolist(), [list(range(start, start + 32))])
            # Gradient-only ranking uses the gradient directly, even at weight zero.
            m = replace(method, scorer="previt_grad", stages=((-1, 0.5),), grad_weight=0.0, use_anchors=False)
            state = Selection(grid, m, pixels)
            state.choose(-1, 0, lambda: self.fail("Pre-ViT read spectral features"))
            self.assertEqual(state.ids.tolist(), [list(range(32))])

        order = spatial_order(grid, torch.arange(64))
        # Every anchor displaces a higher-scoring non-anchor.
        residual = torch.empty(64)
        residual[order] = torch.arange(64, dtype=torch.float)
        with patch("exp_v2.scorers.residual_norm", return_value=residual):
            for ratio, count in ((0.0, 0), (0.001, 1), (0.05, 2), (0.1, 3), (0.2, 6), (1.0, 32)):
                m = replace(method, use_grad=False, anchor_ratio=ratio)
                m.validate(1, 0)
                state = Selection(grid, m, pixels)
                state.choose(0, 0, lambda: features)
                expected = torch.cat((order[:count], order[32 + count :])).sort().values
                self.assertEqual(state.ids.tolist(), [expected.tolist()])

    def test_audit_metrics_and_generation(self):
        for adapter in (with_processor(qwen_fixture()), with_processor(intern_fixture())):
            image, _ = audit_page(48)
            # Make the annotated region broad enough to survive tiny test resizing.
            mask = Image.new("RGB", image.size)
            mask.paste("white", (0, 0, image.width // 3, image.height))
            (audit,) = adapter.layer_spectral_audit([(image, mask)])
            extra = 1 if isinstance(adapter, InternVL3Adapter) else len(adapter.taps) + 1
            self.assertEqual(len(audit["layers"]), len(adapter.blocks) + extra)
            for row in audit["layers"].values():
                self.assertTrue(0 < row["top1_energy"] <= 1)
                self.assertGreaterEqual(row["effective_rank"], 1)
                for key in ("raw_auc", "centered_auc", "residual_auc"):
                    self.assertTrue(0 <= row[key] <= 1)
            result = adapter.run_sample(image, "read", Method("full"), max_new_tokens=2)
            self.assertGreater(result["model_ttft_ms"], 0)
            self.assertEqual(result["kept_ratio"], 1.0)
        self.assertEqual(auc(torch.ones(4), [0, 1], [2, 3]), 0.5)

    def test_unattended_recovery(self):
        name = "qwen3_4b_main"
        a = with_processor(qwen_fixture())
        a.model.generation_config.eos_token_id = list(range(96))
        s = replace(
            plan()[name],
            depth=len(a.blocks),
            taps=tuple(a.taps),
            methods=(
                Method("full"),
                Method("divprune_50", "divprune", ((4, 0.5),), min_tokens=0, snap_32=False),
            ),
            datasets={"OCRBench": 12, "CV-Bench-Count": 4},
        )
        later = "qwen3_8b"
        source = {"repo": "fixture", "fingerprint": "v1"}
        samples = [Sample(str(i), str(i), ["A"], "", "", Image.new("RGB", (40, 32))) for i in range(12)]

        def load(ds, count, seed):
            return (samples[:count], source) if ds == "OCRBench" else ([], {"errors": ["offline"]})

        real = a.run_prepared
        calls = []

        def predict(batch, method, max_new_tokens=32):
            if max_new_tokens == 32:
                calls.append(method.name)
                if len(calls) == 3:
                    raise torch.OutOfMemoryError("fixture sample OOM")
            return real(batch, method, max_new_tokens)

        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as log,
            contextlib.redirect_stderr(io.StringIO()),
            patch.object(runner, "plan", return_value={name: s, later: replace(s, model="different")}),
            patch.object(runner, "load_samples", side_effect=load),
            patch.object(a, "run_prepared", side_effect=predict),
        ):
            args = runner.arguments(["--out-dir", tmp, "--stages", f"{name},{later}"])
            with patch.object(runner, "load_model", side_effect=[a, RuntimeError("fixture model failure")]):
                self.assertEqual(runner.run(args), 1)
            self.assertIn("[OVERNIGHT_HEALTHY]", log.getvalue())
            state = read(Path(tmp) / name / "stage.json")
            self.assertEqual(state["status"], "partial")
            self.assertEqual(state["datasets"]["CV-Bench-Count"]["status"], "skipped")
            self.assertEqual(len(calls), 24)
            self.assertEqual(read(Path(tmp) / later / "stage.json")["status"], "failed")
            folder = Path(tmp) / name / "OCRBench"
            self.assertEqual(len(read(folder / "predictions_00000.json")), 10)
            self.assertEqual(len(read(folder / "predictions_00010.json")), 2)
            with patch.object(runner, "load_model", return_value=a):
                args.stages = name
                self.assertEqual(runner.run(args), 0)
            self.assertEqual(len(calls), 25)
            self.assertEqual(
                read(Path(tmp) / name / "stage.json")["datasets"]["OCRBench"]["metrics"][0]["paired_n"], 12
            )
            self.assertIn("TTFT ms", (Path(tmp) / "summary_overnight.md").read_text())
            args.seed += 1
            with self.assertRaises(ResumeMismatch):
                runner.run(args)


if __name__ == "__main__":
    unittest.main()
