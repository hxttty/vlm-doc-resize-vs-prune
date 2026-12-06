#!/usr/bin/env python3
"""Single-GPU, resumable ClearExit benchmark. Accepts both script and module invocation."""

from __future__ import annotations

import argparse
import gc
import hashlib
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import fmean

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "exp_v2"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("results/overnight"))
    p.add_argument("--gcs-sync-uri", help="Optional destination gs://bucket/prefix")
    p.add_argument(
        "--stages",
        default="all",
        help="all (four core stages), addon (four reviewer stages), or comma-separated stage IDs",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--quick-smoke", action="store_true", help="Five questions per dataset and five audit pages"
    )
    p.add_argument("--attention-backend", choices=("sdpa", "flash_attention_2"), default="sdpa")
    args = p.parse_args(argv)
    if args.gcs_sync_uri and not args.gcs_sync_uri.startswith("gs://"):
        p.error("--gcs-sync-uri must start with gs://")
    return args


# Parse --help before importing model dependencies.
if __name__ == "__main__":
    cli = arguments()

import torch
import transformers

from .adapters import InternVL3Adapter, Qwen3VLAdapter
from .benchmark_plan import ADDON_STAGES, CORE_STAGES, plan
from .checkpoints import freeze, metrics, read, save_stage, write
from .datasets_eval import error_text, load_samples, sample_manifest, score_answer
from .spectral_audit import audit_page


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync(args):
    if args.gcs_sync_uri:
        try:
            subprocess.run(
                [
                    "gcloud",
                    "storage",
                    "rsync",
                    "-r",
                    str(args.out_dir.resolve()),
                    args.gcs_sync_uri,
                    "--quiet",
                ],
                check=True,
                timeout=300,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"GCS sync failed; local checkpoints are available. {error_text(exc)}", flush=True)


def load_model(stage, backend, revision=None):
    if not torch.cuda.is_available():
        raise RuntimeError("The pretrained overnight suite requires a CUDA GPU")
    config = transformers.AutoConfig.from_pretrained(stage.model, revision=revision)
    revision = revision or getattr(config, "_commit_hash", None)
    processor = transformers.AutoProcessor.from_pretrained(stage.model, revision=revision)
    intern = not stage.taps
    cls = (
        transformers.InternVLForConditionalGeneration
        if intern
        else transformers.Qwen3VLForConditionalGeneration
    )
    model = cls.from_pretrained(
        stage.model,
        revision=revision,
        config=config,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation=backend,
    ).eval()
    adapter = (InternVL3Adapter if intern else Qwen3VLAdapter)(model, processor)
    if len(adapter.blocks) != stage.depth or (stage.taps and tuple(adapter.taps) != stage.taps):
        raise ValueError(f"Checkpoint architecture differs from scheduled depth/taps for {stage.model}")
    return adapter


def code_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if not path.name.startswith("test_"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def compute_audit(args, name, adapter):
    path = args.out_dir / name / "audit.json"
    report = read(
        path, {"images": {}, "population": "Seeded synthetic printed pages with aligned glyph masks"}
    )
    n = 5 if args.quick_smoke else 24
    for i in range(n):
        seed = args.seed + i
        key = str(seed)
        if "layers" in report["images"].get(key, {}):
            continue
        try:
            image, mask = audit_page(seed)
            (result,) = adapter.layer_spectral_audit([(image, mask)])
            result["image_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
            report["images"][key] = result
        except Exception as exc:
            report["images"][key] = {"error": error_text(exc)}
            release()
        write(path, report)
    layers = {}
    for item in report["images"].values():
        for layer, row in item.get("layers", {}).items():
            layers.setdefault(layer, []).append(row)
    report["layer_means"] = {}
    for layer, rows in layers.items():
        stats = {}
        for key in rows[0]:
            vals = [r[key] for r in rows if r[key] is not None]
            stats[key] = fmean(vals) if vals else None
            stats[key + "_n"] = len(vals)
        report["layer_means"][layer] = stats
    write(path, report)
    return dict(ok=sum("layers" in v for v in report["images"].values()), requested=n)


def evaluate_sample(adapter, sample, ds, methods, cells, order_seed):
    pending = [m for m in methods if "score" not in cells.get(m.name, {})]
    if not pending:
        return
    # Rotate order reproducibly across prompts to balance thermal and warm-cache effects.
    random.Random(order_seed).shuffle(pending)
    try:
        with sample.image() as image:
            batch = adapter.prepare(image, sample.question)
    except Exception as exc:
        cells.update({m.name: {"error": error_text(exc)} for m in pending})
        release()
        return
    for method in pending:
        try:
            result = adapter.run_prepared(batch, method)
            result["score"] = score_answer(ds, result["prediction"], sample)
            cells[method.name] = result
        except Exception as exc:
            cells[method.name] = {"error": error_text(exc)}
            release()


def evaluate_dataset(args, name, stage, adapter, state, ds, count):
    directory = args.out_dir / name / ds
    previous = state["datasets"].get(ds, {})
    if previous.get("status") == "complete":
        # Restores from object storage may contain a summary ahead of its shards.
        # Reuse a completed dataset offline only when every frozen cell is present.
        manifest = read(directory / "manifest.json", {})
        expected = manifest.get("rows", [])
        if len(expected) == count:
            complete = True
            for start in range(0, count, 10):
                shard = read(directory / f"predictions_{start:05d}.json", {})
                for row in expected[start : start + 10]:
                    cells = shard.get(row["id"], {})
                    if any("score" not in cells.get(m.name, {}) for m in stage.methods):
                        complete = False
                        break
                if not complete:
                    break
            if complete:
                print(f"{name} {ds}: restored {count} complete samples", flush=True)
                return
    samples, source = load_samples(ds, count, args.seed)
    info = state["datasets"].setdefault(ds, {})
    info.update(status="running", source=source, requested=count)
    info.pop("error", None)
    if not samples:
        info.update(
            status="skipped" if ds == "CV-Bench-Count" else "unavailable",
            error="; ".join(source.get("errors", [])) or "No usable questions",
        )
        return
    identity = {k: source.get(k) for k in ("repo", "config", "split", "fingerprint")}
    freeze(
        directory / "manifest.json",
        dict(seed=args.seed, requested=count, **identity, rows=sample_manifest(samples)),
    )
    rows = {}
    for start in range(0, len(samples), 10):
        path = directory / f"predictions_{start:05d}.json"
        shard = read(path, {})
        group = samples[start : start + 10]
        for offset, sample in enumerate(group):
            cells = shard.setdefault(sample.key, {})
            fresh = not cells
            started = time.perf_counter()
            evaluate_sample(adapter, sample, ds, stage.methods, cells, args.seed + start + offset)
            if fresh and all("score" in cells.get(m.name, {}) for m in stage.methods):
                # Store the measured wall time with the same atomic shard as the results.
                cells["_evaluation_seconds"] = time.perf_counter() - started
        write(path, shard)
        rows.update(shard)
        info["metrics"] = metrics(ds, count, stage.methods, rows)
        save_stage(args.out_dir, name, state)
        print(f"{name} {ds} {start + len(group)}/{len(samples)}", flush=True)
    times = [r["_evaluation_seconds"] for r in rows.values() if "_evaluation_seconds" in r]
    if times:
        info["timed_complete_samples"] = len(times)
        info["projected_full_seconds"] = stage.datasets[ds] * fmean(times)
    info["status"] = "complete" if all(r["ok"] == count for r in info["metrics"]) else "partial"


def stage_work(args, name, stage, adapter, state, healthy):
    out = args.out_dir / name
    manifest = dict(
        model=stage.model,
        revision=getattr(adapter.model.config, "_commit_hash", None),
        depth=len(adapter.blocks),
        taps=stage.taps,
        vision_feature_layer=getattr(adapter, "feature_layer", None),
        backend=args.attention_backend,
        dtype=str(adapter.model.dtype),
        device=str(adapter.device),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if adapter.device.type == "cuda" else None,
        processor=type(adapter.processor).__name__,
        seed=args.seed,
        quick_smoke=args.quick_smoke,
        methods=[m.configuration() for m in stage.methods],
        datasets=stage.datasets,
        code_sha256=code_digest(),
        max_new_tokens=32,
    )
    freeze(out / "configuration.json", manifest)
    if stage.audit:
        state["audit"] = compute_audit(args, name, adapter)
    image, _ = audit_page(args.seed)
    check_batch = adapter.prepare(image, "Read the text.")
    state["equivalence"] = adapter.equivalence_test(check_batch)
    if not healthy[0]:
        print("[OVERNIGHT_HEALTHY]", flush=True)
        healthy[0] = True
    save_stage(args.out_dir, name, state)
    if stage.taps:
        state["synchronization"] = adapter.synchronization_test(check_batch)
    # Untimed warm-up for each selection path and a cached decode before measuring.
    state["warmup_errors"] = {}
    for method in stage.methods:
        try:
            adapter.run_prepared(check_batch, method, max_new_tokens=2)
        except Exception as exc:
            state["warmup_errors"][method.name] = error_text(exc)
            release()
    del check_batch
    save_stage(args.out_dir, name, state)
    for ds, n in stage.datasets.items():
        try:
            evaluate_dataset(args, name, stage, adapter, state, ds, 5 if args.quick_smoke else n)
        except Exception as exc:
            state["datasets"].setdefault(ds, {}).update(status="failed", error=error_text(exc))
            release()
        save_stage(args.out_dir, name, state)
        sync(args)
    valid = all(v["status"] in ("complete", "skipped") for v in state["datasets"].values())
    if stage.audit:
        valid = valid and state["audit"]["ok"] == state["audit"]["requested"]
    evaluated = [v for v in state["datasets"].values() if v["status"] != "skipped"]
    if evaluated and all(v.get("projected_full_seconds") is not None for v in evaluated):
        state["projected_benchmark_hours"] = sum(v["projected_full_seconds"] for v in evaluated) / 3600
    state["status"] = "complete" if valid else "partial"


def run(args):
    catalog = plan()
    if args.stages == "all":
        selection = set(CORE_STAGES)
    elif args.stages == "addon":
        selection = set(ADDON_STAGES)
    else:
        selection = {s.strip() for s in args.stages.split(",")}
    if selection - catalog.keys():
        raise SystemExit(
            f"Unknown stages {sorted(selection - catalog.keys())}. Choose from {', '.join(catalog)}"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # A different seed/smoke mode must never overwrite a previous campaign.
    freeze(
        args.out_dir / "run_configuration.json",
        dict(
            seed=args.seed,
            quick_smoke=args.quick_smoke,
            backend=args.attention_backend,
            code_sha256=code_digest(),
        ),
    )
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    adapter, loaded_id = None, None
    healthy = [False]
    success = True
    for name, stage in catalog.items():
        if name not in selection:
            continue
        state = read(args.out_dir / name / "stage.json", {"datasets": {}})
        state.update(status="running", model=stage.model)
        state.pop("error", None)
        state.pop("projected_benchmark_hours", None)
        started = time.monotonic()
        print(f"Starting {name} ({stage.model})", flush=True)
        try:
            if loaded_id != stage.model:
                adapter, loaded_id = None, None
                release()
                adapter = load_model(stage, args.attention_backend)
                loaded_id = stage.model
            stage_work(args, name, stage, adapter, state, healthy)
        except Exception as exc:
            state.update(status="failed", error=error_text(exc))
            print(f"{name} failed: {state['error']}", file=sys.stderr, flush=True)
            adapter, loaded_id = None, None
        state["last_attempt_seconds"] = time.monotonic() - started
        save_stage(args.out_dir, name, state)
        sync(args)
        success = success and state["status"] == "complete"
        release()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(run(cli))
