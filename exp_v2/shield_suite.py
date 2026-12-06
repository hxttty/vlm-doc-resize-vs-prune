#!/usr/bin/env python3
"""Frozen, resumable, batch-one ClearExit sealing experiments on a single L4."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
    __package__ = "exp_v2"

import torch
from PIL import Image

from . import litmus_suite as lit
from . import shield_diagnostics as diagnostics
from .adapters import InternVL3Adapter, require
from .checkpoints import freeze, read, write
from .datasets_eval import error_text, score_answer
from .shield_methods import Arm, BUDGETS, DECODE_LIMIT, empty_measurement, evaluate
from .shield_panels import Catalog, digest, frozen_panels, load_legacy

PARTS = ("p0", "p1", "p2", "p3", "p4")
MODEL = dict(p0=lit.MAIN, p1=lit.MAIN, p2=lit.MAIN, p3="internvl3_8b", p4="qwen3_8b")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts", default="all")
    p.add_argument("--run-id", default="clearexit-v2-shield-01")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--legacy-root", type=Path, default=ROOT / "results/overnight")
    p.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("HF_HOME", "~/hf_cache")))
    p.add_argument(
        "--dry-run", action="store_true", help="Offline workload and historical L4 budget estimate"
    )
    a = p.parse_args(argv)
    names = PARTS if a.parts == "all" else a.parts.split(",")
    if set(names) - set(PARTS):
        p.error("Expected all or comma-separated p0,p1,p2,p3,p4")
    a.parts = tuple(s for s in PARTS if s in names)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", a.run_id) or a.run_id in (
        lit.NIGHT,
        lit.ADDON,
        "clearexit-v2-litmus-01",
    ):
        p.error("Invalid or reserved run ID")
    a.out_dir = (a.out_dir or ROOT / "results/overnight" / a.run_id).expanduser().resolve()
    a.cache_dir = a.cache_dir.expanduser().resolve()
    return a


def uid(row):
    return row["source"] + "/" + row["id"]


def method_names(model, budget):
    intern = model == MODEL["p3"]
    resize = "internvl_resize" if intern else "naive_resize"
    pixel = "pixelprune_tile" if intern else "pixelprune"
    clear = "clearexit" if intern else "clearexit_L8" if model == MODEL["p4"] else "clearexit_L5"
    return dict(
        resize=f"{resize}_{budget}",
        adapt=f"{resize}_adapt_{budget}",
        clear=f"{clear}_matched_{budget}",
        previt=f"previt_grad_matched_{budget}",
        pixel=f"{pixel}_tau_{budget}",
        floor=f"{pixel}_adapt_{budget}",
        zero=pixel + "_tau0",
    )


def matrix_jobs(model, budgets=BUDGETS, tail=False):
    jobs = [(Arm("full", "full"), None)]
    if not tail:
        jobs.append((Arm(method_names(model, 50)["zero"], "pixel"), None))
    for b in budgets:
        m = method_names(model, b)
        if not tail:
            jobs.append((Arm(m["resize"], "resize", b), None))
        jobs.extend(
            [
                (Arm(m["adapt"], "resize", b, True, True), None),
                (Arm(m["clear"], "clearexit", b), m["adapt"]),
                (Arm(m["previt"], "previt", b), m["adapt"]),
                (Arm(m["pixel"], "pixel", b), None),
                (Arm(m["floor"], "pixel", b, True), None),
            ]
        )
    return jobs


def ocr_jobs():
    jobs = [
        (arm, None) for arm, _ in matrix_jobs(MODEL["p1"], (50,)) if arm.kind not in ("clearexit", "previt")
    ]
    return jobs + [
        (Arm(name, kind, 50, True, True), None)
        for name, kind in (
            ("clearexit_L5_adapt_50", "clearexit"),
            ("previt_grad_adapt_50", "previt"),
            ("geoprune_pre_merger_adapt_50", "geo_pre"),
        )
    ]


class Book:
    """An atomic shard holds ten ordered pages. Only dirty shards are written on interruption."""

    def __init__(self, folder, pages, identity=None):
        self.folder = folder
        freeze(
            folder / "manifest.json",
            dict(order=[uid(r) for r in pages], pages_sha256=digest(pages), identity=identity),
        )
        self.index = {uid(r): i // 10 * 10 for i, r in enumerate(pages)}
        require(len(self.index) == len(pages), "Repeated prompt in a cohort")
        self.shards, self.dirty = {}, set()

    def path(self, start):
        return self.folder / f"predictions_{start:05d}.json"

    def page(self, row, *, writable=False):
        key = uid(row)
        start = self.index[key]
        if start not in self.shards:
            self.shards[start] = read(self.path(start), {})
        shard = self.shards[start]
        if writable:
            self.dirty.add(start)
            return shard.setdefault(key, dict(page=row, cells={}))
        return shard.get(key, {}).get("cells", {})

    def flush(self):
        for start in sorted(self.dirty):
            write(self.path(start), self.shards[start])
        self.dirty.clear()


class Stage:
    def __init__(self, part, args, adapter, panels, catalog, taus, books, status=None):
        self.part, self.args, self.a = part, args, adapter
        self.panels, self.catalog, self.taus, self.books = panels, catalog, taus, books
        self.model = MODEL[part]
        self.counts = Counter()
        self.status = status
        env = read(args.out_dir / "environment.json", {})
        self.identity = dict(
            model=lit.CATALOG[self.model].model,
            calibration_sha256=digest(taus),
            code_sha256=env.get("code_sha256"),
            vendor_code_sha256=env.get("vendor_code_sha256"),
            revision=env.get("model_revisions", {}).get(lit.CATALOG[self.model].model),
        )

    def book(self, path, population):
        if path not in self.books:
            self.books[path] = Book(self.args.out_dir / path, self.panels[population], self.identity)
        return self.books[path]

    def previous(self, path, population, row):
        if not (self.args.out_dir / path / "manifest.json").is_file():
            return {}
        book = self.book(path, population)
        return book.page(row) if uid(row) in book.index else {}

    def cohort(self, label, population, jobs, *, external=None, parity=False):
        path = f"{self.part}/{label}"
        book = self.book(path, population)
        pages = self.panels[population]
        expected_names = {a.name for a, _ in jobs}
        require(len(expected_names) == len(jobs), "Duplicate method in experiment")
        for i, row in enumerate(pages):
            saved = book.page(row)
            if not expected_names.issubset(saved):
                started = time.monotonic()
                sample = self.catalog.sample(row)
                entry = book.page(row, writable=True)
                entry.setdefault("evaluation_seconds", 0.0)
                cells = entry["cells"]
                entry.update(
                    question=sample.question,
                    answers=sample.answers,
                    category=sample.category,
                    dataset_name=sample.source,
                )
                available = external(row) if external else {}
                continuations = {
                    c["execution_signature"]: c
                    for c in (*available.values(), *cells.values())
                    if c.get("execution_signature") and c.get("score") is not None
                }
                shared = {}
                if self.model == MODEL["p1"] and row["dataset"] == "OCRBench":
                    if label == "matrix":
                        shared = self.previous("p1/ocrbench", "ocrbench_1000", row)
                    elif label == "ocrbench":
                        shared = self.previous("p2/matrix", "panel_160", row)
                todo = [(a, dep) for a, dep in jobs if a.name not in cells]
                random.Random("shield42/" + uid(row)).shuffle(todo)
                with sample.image() as image:
                    while todo:
                        # Counterbalance method order with the measured K donors scheduled first.
                        arm, dep = next(
                            (j for j in todo if j[1] is None or j[1] in cells or j[1] in available),
                            (None, None),
                        )
                        require(arm is not None, f"Missing K donor in {path}/{uid(row)}")
                        todo.remove((arm, dep))
                        donor = cells.get(dep) or available.get(dep)
                        live = (
                            next(
                                (c for c in available.values() if c.get("dispatch_budget") == arm.budget),
                                None,
                            )
                            if label == "controller"
                            else None
                        )
                        if live is not None:
                            cell = dict(
                                live,
                                method=arm.name,
                                reused_observation=True,
                                observation_source=f"{self.part}/matrix/{uid(row)}/{live['method']}",
                            )
                        elif arm.name in shared:
                            cell = dict(
                                shared[arm.name],
                                reused_observation=True,
                                observation_source=f"{'p1/ocrbench' if label == 'matrix' else 'p2/matrix'}/{uid(row)}",
                            )
                        elif donor and donor["error"]:
                            cell = empty_measurement(arm)
                            cell.update(error="K donor failed: " + dep, dependency_error=True)
                        else:
                            replay = None
                            if arm.kind == "controller":
                                names = method_names(self.model, arm.budget)
                                replay = {
                                    branch: available[name]
                                    for branch, name in (
                                        ("full", "full"),
                                        ("resize", names["adapt"]),
                                        ("clearexit", names["clear"]),
                                    )
                                }
                            cell = evaluate(
                                self.a,
                                image,
                                sample.question,
                                sample,
                                row["dataset"],
                                arm,
                                self.taus,
                                target_k=donor["kept_tokens"] if donor else None,
                                replay=replay,
                                continuations=continuations,
                                dispatch=label == "matrix",
                            )
                        if dep:
                            cell["target_source"] = dep
                        if self.model == lit.MAIN and not cell["error"]:
                            require(
                                cell["original_tokens"] == row["native_qwen4_n"],
                                "Qwen4 native tokens differ from the frozen panel",
                            )
                        if (
                            self.model == MODEL["p3"]
                            and not cell["error"]
                            and "native_internvl3_tiles" in row
                        ):
                            require(
                                cell["native_tiles"] == row["native_internvl3_tiles"],
                                "InternVL processor geometry differs from the frozen panel",
                            )
                        if parity and not cell["error"]:
                            self.check_legacy(cell, sample, row)
                        cells[arm.name] = cell
                        if cell.get("execution_signature") and cell.get("score") is not None:
                            continuations[cell["execution_signature"]] = cell
                entry["evaluation_seconds"] += time.monotonic() - started
            for name in expected_names:
                cell = book.page(row)[name]
                reused = bool(cell.get("reused_observation"))
                skipped = bool(cell.get("dependency_error"))
                self.counts["scheduled"] += 1
                self.counts["attempted"] += int(not reused and not skipped)
                self.counts["shared"] += int(reused)
                self.counts["skipped"] += int(skipped)
                self.counts["failed"] += int(cell["error"] is not None)
                self.counts["oom"] += int(bool(cell.get("oom")) and not reused)
                self.counts["unexpected_errors"] += int(
                    bool(cell["error"]) and not cell.get("oom") and not cell.get("dependency_error")
                )
            if (i + 1) % 10 == 0 or i + 1 == len(pages):
                book.flush()
                if self.status is not None:
                    self.status[self.part].update(
                        self.counts, cohort=label, pages_processed=i + 1, cohort_pages=len(pages)
                    )
                    write(self.args.out_dir / "shield_status.json", self.status)
                print(f"{path} {i + 1}/{len(pages)}", flush=True)
            if i == 15:
                seconds = [book.shards[book.index[uid(r)]][uid(r)]["evaluation_seconds"] for r in pages[:16]]
                write(
                    book.folder / "pilot_16.json",
                    dict(
                        pages=[uid(r) for r in pages[:16]],
                        measured_seconds=sum(seconds),
                        projected_cohort_seconds=sum(seconds) * len(pages) / 16,
                    ),
                )
        if parity:
            require(
                all(book.page(r)["geoprune_50"].get("legacy_match") is not False for r in pages),
                "Legacy parity failed; see the paired replay cells",
            )

    def check_legacy(self, cell, sample, row):
        base = self.args.legacy_root / lit.NIGHT / lit.MAIN / row["dataset"] / "predictions_00000.json"
        ref = read(base, {}).get(row["id"], {}).get(lit.POST.name)
        cell["legacy_reference"] = "night-01" if ref else "deterministic_replay_only"
        cell["legacy_match"] = None
        if ref is not None:
            # Legacy OCR normalization differs from the official scorer. Compare like for like.
            historical = dict(cell, score=score_answer(row["dataset"], cell["prediction"], sample))
            fields = ("score", "prediction", "original_tokens", "kept_tokens", "generated_tokens")
            cell["differences"] = {k: [ref[k], historical[k]] for k in fields if ref[k] != historical[k]}
            cell["legacy_match"] = not cell["differences"]

    def run(self):
        p = self.part
        out = self.args.out_dir
        if p == "p0":
            self.cohort("legacy", "legacy_32", [(Arm("geoprune_50", "legacy"), None)], parity=True)
            diagnostics.selector_timing(
                out / p / "selector_timing.json",
                self.a,
                self.catalog,
                self.panels["legacy_32"],
                self.taus["50"]["tau"],
            )
            diagnostics.glyph_probe(out / p / "glyph_layers.json", self.a)
            return
        if p == "p1":
            self.cohort("ocrbench", "ocrbench_1000", ocr_jobs())
            return
        if p in ("p3", "p4"):
            diagnostics.knee(out / p / f"roofline_{self.model}.json", self.a)
        self.cohort("matrix", "panel_160", matrix_jobs(self.model))

        def matrix(row):
            return self.book(p + "/matrix", "panel_160").page(row)

        if p == "p2":
            self.cohort("tail", "docvqa_tail_extra", matrix_jobs(self.model, (50,), tail=True))
            self.panels["panel_docs"] = [r for r in self.panels["panel_160"] if r["dataset"] == "DocVQA"]
            donor = method_names(self.model, 50)["adapt"]
            self.cohort(
                "geo_paired",
                "panel_docs",
                [
                    (Arm(f"geoprune_{location}_merger_matched_50", kind), donor)
                    for location, kind in (("pre", "geo_pre"), ("post", "geo_post"))
                ],
                external=matrix,
            )
            factorial = [
                (Arm(f"resize_floor{f}_snap{s}", "resize", 50, bool(f), bool(s)), None)
                for f, s in itertools.product((0, 1), repeat=2)
            ]
            self.cohort("factorial", "factorial_128", factorial)
        if p in ("p2", "p4"):
            names = method_names(self.model, 50)
            jobs = [
                (Arm(f"{prefix}_at_{source}", kind), source)
                for prefix, kind in (
                    ("naive_resize", "resize"),
                    (names["clear"].split("_matched")[0], "clearexit"),
                )
                for source in (names["zero"], names["pixel"])
            ]
            self.cohort("pixel_k_replay", "replay_32", jobs, external=matrix)
        else:
            cells = [
                (
                    Arm(
                        f"residual_{mode}_sobel{g}_anchors{a}",
                        "clearexit",
                        residual=mode,
                        sobel=bool(g),
                        anchors=bool(a),
                    ),
                    method_names(self.model, 50)["adapt"],
                )
                for mode, g, a in itertools.product(("absent", "cached_L5", "recomputed"), (0, 1), (0, 1))
            ]
            self.cohort("attribution", "attribution_96", cells, external=matrix)
        live = [(Arm(f"controller_{b}", "controller", b, True, True), None) for b in BUDGETS]
        repeats = [
            (Arm(f"controller_{b}_repeat{r}", "controller", b, True, True), None)
            for r, b in itertools.product(range(1, 4), BUDGETS)
        ]
        self.cohort("controller", "panel_160", live, external=matrix)
        self.cohort("controller_repeats", "replay_32", repeats, external=matrix)


def git_commit(folder):
    result = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def source_identity():
    files = [p for p in sorted((ROOT / "exp_v2").glob("*.py")) if not p.name.startswith("test_")]
    files += [ROOT / "exp_v2/shield_glyph_masks.zip", ROOT / "scripts/overnight/launch_shield_l4.sh"]
    names = [str(f.relative_to(ROOT)) for f in files]
    hashes = {name: hashlib.sha256(f.read_bytes()).hexdigest() for name, f in zip(names, files, strict=True)}
    upstream = os.environ.get("SHIELD_SOURCE_COMMIT") or git_commit(ROOT)
    # This checkout is often distributed without .git. Pin the exact executable sources to a
    # reproducible Git commit in a temporary object store, without touching the user's repository.
    with tempfile.TemporaryDirectory() as tmp:
        git = ["git", "--git-dir=" + tmp, "--work-tree=" + str(ROOT)]
        subprocess.run(["git", "init", "--bare", "--quiet", tmp], check=True)
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME="ClearExit",
            GIT_COMMITTER_NAME="ClearExit",
            GIT_AUTHOR_EMAIL="shield@localhost",
            GIT_COMMITTER_EMAIL="shield@localhost",
            GIT_AUTHOR_DATE="2000-01-01T00:00:00Z",
            GIT_COMMITTER_DATE="2000-01-01T00:00:00Z",
        )
        subprocess.run(git + ["add", "-f", "--", *names], cwd=ROOT, check=True, env=env)
        tree = subprocess.check_output(git + ["write-tree"], env=env, text=True).strip()
        snapshot = subprocess.check_output(
            git + ["commit-tree", tree, "-m", "ClearExit shield executable sources"], env=env, text=True
        ).strip()
    vendor = os.environ.get("SHIELD_VENDOR_COMMIT")
    if not vendor and (lit.VENDOR / ".git").exists():
        vendor = git_commit(lit.VENDOR)
    require(vendor and re.fullmatch("[a-f0-9]{40}", vendor), "Missing PixelPrune vendor commit")
    vendor_files = {
        str(p.relative_to(lit.VENDOR)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((lit.VENDOR / "pixelprune").rglob("*.py"))
    }
    return dict(
        git_commit=upstream or snapshot,
        git_commit_source="repository" if upstream else "source snapshot",
        source_snapshot_commit=snapshot,
        code_sha256=digest(hashes),
        vendor_commit=vendor,
        vendor_code_sha256=digest(vendor_files),
    )


def model_revision(repo, saved):
    if saved:
        require(re.fullmatch("[a-f0-9]{40}", saved), f"Unpinned saved revision for {repo}")
        return saved
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo, "config.json", local_files_only=True)
    except FileNotFoundError:
        path = hf_hub_download(repo, "config.json")
    revision = Path(path).parent.name  # Keep snapshots/<sha>, before following the blob symlink.
    require(re.fullmatch("[a-f0-9]{40}", revision), f"Unresolved checkpoint revision for {repo} at {path}")
    return revision


class Preempted(BaseException):
    pass


def on_stop(signum, frame):
    raise Preempted()


def verify_model(adapter, folder):
    intern = isinstance(adapter, InternVL3Adapter)
    if not intern:
        adapter.shield_pixel_backend = lit.pixel_backend(adapter)["mode"]
    if (folder / "parity.json").exists():
        return
    if intern:
        with Image.new("RGB", (896, 448), "white") as image:
            batch = adapter.prepare(image, "Read the text.")
        report = diagnostics.tile_parity(adapter, batch)
    else:
        image, mask = diagnostics.audit_page(42)
        with image, mask:
            batch = adapter.prepare(image, "Read the text.")
        report = lit.pixel_equivalence(adapter, batch, adapter.shield_pixel_backend)
    freeze(folder / "parity.json", report)


def run(args):
    from .shield_report import runtime_estimate, summary

    if args.dry_run:
        print(
            json.dumps(
                dict(run_id=args.run_id, parts=args.parts, budget=runtime_estimate(args.legacy_root)),
                indent=2,
            )
        )
        return 0
    os.environ.update(
        HF_HOME=str(args.cache_dir),
        HF_HUB_CACHE=str(args.cache_dir / "hub"),
        HF_DATASETS_CACHE=str(args.cache_dir / "datasets"),
    )
    import transformers
    from .run_overnight_suite import load_model, release

    require(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Shield execution requires BF16 CUDA"
    )
    out = args.out_dir
    status_path = out / "shield_status.json"
    status = read(status_path, {})
    books, current, adapter, loaded = {}, None, None, None
    failed = False
    old_handlers = {s: signal.signal(s, on_stop) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("highest")
        prior = read(out / "environment.json", {})
        repos = [lit.CATALOG[m].model for m in dict.fromkeys([lit.MAIN, *(MODEL[p] for p in args.parts)])]
        revisions = dict(prior.get("model_revisions", {}))
        for repo in repos:
            revisions[repo] = model_revision(repo, revisions.get(repo))
        environment = dict(
            run_id=args.run_id,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            dtype="bfloat16",
            cpu_threads=torch.get_num_threads(),
            cpu_interop_threads=torch.get_num_interop_threads(),
            sdpa_backend="FLASH_ATTENTION",
            decode_limit=DECODE_LIMIT,
            model_revisions=revisions,
            processor_revisions=revisions,
            seed=42,
            **source_identity(),
        )
        if prior:
            # An incremental --parts run can add checkpoint pins. Existing model
            # pins and the common runtime identity remain immutable.
            expected = dict(
                environment,
                model_revisions=prior["model_revisions"],
                processor_revisions=prior["model_revisions"],
            )
            freeze(out / "environment.json", expected)
        write(out / "environment.json", environment)
        status["run"] = dict(status="preparing", requested=list(args.parts))
        write(status_path, status)
        if not (out / "summary_shield.md").exists():
            summary(out, status)
        main, legacy = load_legacy(args.legacy_root)
        processor = transformers.AutoProcessor.from_pretrained(repos[0], revision=revisions[repos[0]])
        catalog = Catalog(processor, main)
        panels = frozen_panels(out / "panels", catalog, main, legacy)
        with (
            torch.inference_mode(),
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION),
        ):
            for part in args.parts:
                current = part
                started = time.monotonic()
                status["run"]["status"] = "running"
                status[part] = dict(status="running")
                write(status_path, status)
                try:
                    model = MODEL[part]
                    if adapter is None or loaded != model:
                        adapter = None
                        release()
                        spec = lit.CATALOG[model]
                        base = load_model(spec, "sdpa", revision=revisions[spec.model])
                        adapter = (
                            base
                            if isinstance(base, InternVL3Adapter)
                            else lit.LitmusAdapter(base.model, base.processor)
                        )
                        del base
                        loaded = model
                        require(adapter.model.dtype == torch.bfloat16, "Expected BF16 weights")
                        verify_model(adapter, out / "models" / model)
                    taus = diagnostics.calibrate(
                        out / "calibration" / model, adapter, catalog, panels["cal_64"]
                    )
                    stage = Stage(part, args, adapter, panels, catalog, taus, books, status)
                    try:
                        stage.run()
                    finally:
                        status[part].update(stage.counts)
                        del stage
                    status[part]["status"] = (
                        "complete_with_errors" if status[part].get("failed") else "complete"
                    )
                    failed |= bool(status[part].get("unexpected_errors"))
                except Exception as exc:
                    status[part].update(status="failed", error=error_text(exc))
                    print(f"{part} failed: {error_text(exc)}", file=sys.stderr, flush=True)
                    failed = True
                    adapter = None
                    release()
                for book in books.values():
                    book.flush()
                status[part]["seconds_this_attempt"] = time.monotonic() - started
                write(status_path, status)
                summary(out, status)
        errors = any(status[p].get("failed", 0) for p in args.parts)
        status["run"]["status"] = "failed" if failed else "complete_with_errors" if errors else "complete"
    except Preempted:
        if current:
            status[current]["status"] = "preempted"
        status["run"] = dict(status="preempted", requested=list(args.parts))
        return 143
    except Exception as exc:
        status["run"] = dict(status="failed", error=error_text(exc), requested=list(args.parts))
        raise
    finally:
        for book in books.values():
            book.flush()
        write(status_path, status)
        # On Spot, reserve the notice interval for uploading the committed shards.
        if status.get("run", {}).get("status") != "preempted":
            summary(out, status)
        for sig, original in old_handlers.items():
            signal.signal(sig, original)
    return int(failed)


if __name__ == "__main__":
    sys.exit(run(arguments()))
