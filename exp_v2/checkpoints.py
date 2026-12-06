"""Atomic local snapshots, guarded resume and paired benchmark tables."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from pathlib import Path
from statistics import fmean

from .benchmark_plan import plan


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, prefix="." + path.name + ".", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class ResumeMismatch(ValueError):
    pass


def freeze(path, obj):
    existing = read(path)
    if existing is None:
        write(path, obj)
    elif existing != json.loads(json.dumps(obj)):
        raise ResumeMismatch(f"Checkpoint identity changed at {path}. Choose a fresh --out-dir.")


def metrics(dataset, requested, methods, rows):
    paired = {key for key, values in rows.items() if all("score" in values.get(m.name, {}) for m in methods)}
    table = []
    for method in methods:
        cells = [pred[method.name] for pred in rows.values() if method.name in pred]
        ok = [cell for cell in cells if "score" in cell]
        row = dict(
            dataset=dataset,
            method=method.name,
            requested=requested,
            ok=len(ok),
            failed=len(cells) - len(ok),
            paired_n=len(paired),
            paired_score=fmean(rows[k][method.name]["score"] for k in sorted(paired)) if paired else None,
        )
        for key in (
            "score",
            "kept_ratio",
            "kept_tokens",
            "model_ttft_ms",
            "vit_ms",
            "llm_prefill_ms",
            "prefill_wall_ms",
            "generation_wall_ms",
        ):
            row["mean_" + key] = fmean(r[key] for r in ok) if ok else None
        if paired and any(m.name == "full" for m in methods):
            native = sum(rows[k]["full"]["model_ttft_ms"] for k in sorted(paired))
            elapsed = sum(rows[k][method.name]["model_ttft_ms"] for k in sorted(paired))
            row["paired_ttft_speedup_vs_full"] = native / elapsed if elapsed else None
        else:
            row["paired_ttft_speedup_vs_full"] = None
        table.append(row)
    return table


def save_stage(out, name, state):
    folder = out / name
    rows = [r for ds in state["datasets"].values() for r in ds.get("metrics", [])]
    stream = io.StringIO(newline="")
    keys = list(rows[0]) if rows else list(metrics("", 0, plan()[name].methods[:1], {})[0])
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    atomic(folder / "metrics.csv", stream.getvalue())
    write(folder / "stage.json", state)
    summary(out)


def summary(out):
    lines = [
        "# Overnight visual token pruning benchmark",
        "",
        "Scores are fractions. Paired scores use prompts completed by every method in the dataset. "
        "Token counts, ratios and model-side time to first token are arithmetic means over each method’s "
        "successful prompts. Timing starts from prepared model inputs and includes visual selection.",
        "",
    ]
    for name in plan():
        state = read(out / name / "stage.json")
        if state is None:
            continue
        lines.extend([f"## {name} · {state['status']}", ""])
        if state.get("error"):
            lines.extend([state["error"], ""])
        if state.get("projected_benchmark_hours") is not None:
            lines.extend(
                [
                    f"Projected full-size dataset evaluation time: {state['projected_benchmark_hours']:.2f} h. "
                    "This extrapolates observed per-question evaluation time and excludes downloads, "
                    "model loading, audits and synchronization.",
                    "",
                ]
            )
        for ds, info in state["datasets"].items():
            lines.extend([f"### {ds} · {info['status']}", ""])
            if info.get("error"):
                lines.extend([info["error"], ""])
            if not info.get("metrics"):
                continue
            lines.extend(
                [
                    "| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )

            def fmt(val, spec):
                return format(val, spec) if val is not None else "—"

            for r in info["metrics"]:
                lines.append(
                    f"| {r['method']} | {r['ok']} / {r['requested']} | {r['failed']} | "
                    f"{fmt(r['mean_score'], '.3f')} | {fmt(r['paired_score'], '.3f')} ({r['paired_n']}) | "
                    f"{fmt(r['mean_kept_tokens'], '.1f')} | {fmt(r['mean_kept_ratio'], '.1%')} | "
                    f"{fmt(r['mean_model_ttft_ms'], '.1f')} |"
                )
            lines.append("")
        if "audit" in state:
            a = state["audit"]
            lines += [
                f"Layer audit completed {a['ok']} / {a['requested']} annotated pages. "
                f"[Per-layer means and image results]({name}/audit.json)",
                "",
            ]
    atomic(out / "summary_overnight.md", "\n".join(lines) + "\n")
