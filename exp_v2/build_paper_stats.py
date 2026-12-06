#!/usr/bin/env python3
"""Verify four archived runs offline and build the two master paper tables.

The run directories are inputs. The only output targets are the two named
siblings in results/overnight. No model, image processor or dataset is loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import numpy as np

from exp_v2.analyze_results import MC, extract_option
from exp_v2.datasets_eval import score_answer

RUN = {s: f"clearexit-v2-{s}-01" for s in ("night", "addon", "litmus", "shield")}
Q4, IV, Q8 = MODELS = ("qwen3_4b_main", "internvl3_8b", "qwen3_8b")
PART = dict(zip(MODELS, ("p2", "p3", "p4"), strict=True))
DISPLAY = {Q4: "Qwen3-VL-4B", IV: "InternVL3-8B", Q8: "Qwen3-VL-8B"}
BUDGETS = (50, 35, 25)
STRATA = ("DocVQA_highN", "DocVQA_other", "OCRBench", "ChartQA", "TextVQA")
CLOCK = "e2e_ttft_ms"
MODEL_CLOCK = "model_ttft_ms"
COMPONENTS = ("preprocess_ms", "resize_ms", "selector_ms", "vit_ms", "llm_prefill_ms", MODEL_CLOCK)
ENDPOINTS = ("score", CLOCK)
DRAWS, SEED = 10_000, 42
BINARY = {"OCRBench", "ChartQA", *MC}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def uid(page):
    return f"{page['source']}/{page['id']}"


def stratum(page):
    if page["dataset"] == "DocVQA" and "native_qwen4_n" in page:
        return "DocVQA_highN" if page["native_qwen4_n"] > 4096 else "DocVQA_other"
    return page["dataset"]


def group_rows(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def ok(cell):
    return cell.get("error") is None and cell.get("score") is not None


@lru_cache(maxsize=65536)
def rescore(ds, source, answers, prediction, official):
    if ds == "OCRBench" and official:

        def normalize(s):
            s = s.strip().replace("\n", " ")
            return s.replace(" ", "") if source == "HME100k" else s.lower()

        return float(any(normalize(a) in normalize(prediction) for a in answers))
    if ds in MC:
        return float(extract_option(prediction) in {extract_option(a) for a in answers})
    return score_answer(ds, prediction, SimpleNamespace(source=source, answers=answers))


class Archive:
    def __init__(self, root):
        self.root = root
        self.hashes = {}
        self.panels, self.books, self.legacy = {}, {}, {}
        self.config, self.manifests, self.stage_status = {}, {}, {}
        self.tallies, self.failures, self.regraded = {}, [], Counter()
        self.env, self.status = {}, {}
        self.shield = root / RUN["shield"]

    def raw(self, path):
        raw = path.read_bytes()
        self.hashes[str(path.relative_to(self.root))] = sha(raw)
        return raw

    def read(self, path):
        return json.loads(self.raw(path))

    def predictions(self, folder, order):
        rows = {}
        for path in sorted(folder.glob("predictions_*.json")):
            shard = self.read(path)
            offset = int(path.stem.split("_")[-1])
            check(set(shard) == set(order[offset : offset + 10]), f"Wrong shard membership in {path}")
            check(not rows.keys() & shard.keys(), f"Duplicated rows in {path}")
            rows.update(shard)
        check(len(set(order)) == len(order) and rows.keys() == set(order), f"Incomplete manifest in {folder}")
        return {k: rows[k] for k in order}

    def count(self, run, stage, ds, key, name, cell, page):
        tally = self.tallies.setdefault((run, stage, ds), Counter())
        shared, skipped = bool(cell.get("reused_observation")), bool(cell.get("dependency_error"))
        failed = not ok(cell)
        oom = bool(cell.get("oom")) or bool(
            re.search(r"out.?of.?memory|\boom\b", str(cell.get("error")), re.IGNORECASE)
        )
        for k, v in dict(
            scheduled=1,
            scored=not failed,
            attempted=not (shared or skipped),
            shared=shared,
            skipped=skipped,
            failed=failed,
            oom=oom and not shared,
            unexpected_errors=failed and not (oom or skipped),
        ).items():
            tally[k] += int(v)
        if failed:
            self.failures.append(
                dict(
                    run=run,
                    stage=stage,
                    cohort=ds,
                    page=key,
                    dataset=page["dataset"],
                    arm=name,
                    oom=oom,
                    native_N=cell.get("original_tokens"),
                    dimensions=page.get("image_size"),
                    error=cell.get("error"),
                )
            )

    def load(self):
        for run in RUN:
            folder = self.root / RUN[run]
            self.status[run] = self.read(folder / "status.json")
            env = folder / "environment.json"
            self.env[run] = self.read(env) if env.exists() else {}
            if run == "shield":
                self.load_shield()
            else:
                self.env[run]["run_configuration"] = self.read(folder / "run_configuration.json")
                for path in sorted(folder.glob("*/*/manifest.json")):
                    self.load_legacy(run, path)
        return self

    def load_legacy(self, run, path):
        stage, ds = path.parents[1].name, path.parent.name
        sk = (run, stage)
        if sk not in self.config:
            self.config[sk] = self.read(path.parents[1] / "configuration.json")
            self.stage_status[sk] = self.read(path.parents[1] / "stage.json").get("status")
        config = self.config[sk]
        manifest = self.read(path)
        self.manifests[(run, stage, ds)] = manifest
        meta = {r["id"]: r for r in manifest["rows"]}
        check(len(meta) == len(manifest["rows"]) == manifest["requested"], f"Bad legacy manifest {path}")
        expected = {m["name"] for m in config["methods"]}
        rows = self.predictions(path.parent, list(meta))
        book = {}
        for k, record in rows.items():
            cells = {arm: cell for arm, cell in record.items() if not arm.startswith("_")}
            check(set(cells) == expected, f"Missing configured arm at {path}/{k}")
            page = dict(meta[k], dataset=ds, source=ds)
            for name, cell in cells.items():
                self.count(run, stage, ds, f"{ds}/{k}", name, cell, page)
                if ok(cell):
                    fresh = rescore(
                        ds, meta[k]["source"], tuple(meta[k]["answers"]), cell["prediction"], False
                    )
                    if not math.isclose(fresh, cell["score"], abs_tol=1e-12):
                        self.regraded[(run, ds)] += 1
                        check(ds in MC, f"Historical score mismatch at {path}/{k}/{name}")
                    # The archival MC cleanup re-parses the option from the decoded text.
                    # Other archived metrics keep their historical scorer and protocol.
                    if ds in MC:
                        cell["score"] = fresh
            book[uid(page)] = dict(page=page, cells=cells)
        self.legacy[(run, stage, ds)] = book

    def load_shield(self):
        folder = self.shield
        self.parts = self.read(folder / "shield_status.json")
        self.sources = self.read(folder / "panels/sources.json")
        self.index = self.read(folder / "panels/index.json")
        for name, expected in self.index["digests"].items():
            pages = self.read(folder / "panels" / (name + ".json"))
            check(digest(pages) == expected, f"Frozen panel digest mismatch {name}")
            self.panels[name] = pages
        for path in sorted(folder.glob("p*/*/manifest.json")):
            part, cohort = path.parents[1].name, path.parent.name
            manifest = self.read(path)
            data = self.predictions(path.parent, manifest["order"])
            pages = [r["page"] for r in data.values()]
            check(digest(pages) == manifest["pages_sha256"], f"Page hash mismatch {path}")
            self.manifests[(part, cohort)] = manifest
            identity = manifest["identity"]
            env = self.env["shield"]
            check(
                identity["revision"] == env["model_revisions"][identity["model"]]
                and all(identity[k] == env[k] for k in ("code_sha256", "vendor_code_sha256")),
                f"Model revision or code digest mismatch at {path}",
            )
            for key, row in data.items():
                page = row["page"]
                check(uid(page) == key, f"Wrong page identity at {path}/{key}")
                for arm, cell in row["cells"].items():
                    self.count("shield", part, cohort, key, arm, cell, page)
                    if ok(cell):
                        check(
                            all(
                                math.isfinite(cell[k]) and cell[k] >= 0
                                for k in (CLOCK, *COMPONENTS, "peak_vram_mib")
                            ),
                            f"Invalid timing or memory {path}/{key}/{arm}",
                        )
                        s = rescore(
                            page["dataset"],
                            row["dataset_name"],
                            tuple(row["answers"]),
                            cell["prediction"],
                            True,
                        )
                        check(
                            math.isclose(s, cell["score"], abs_tol=1e-12),
                            f"Score mismatch {path}/{key}/{arm}",
                        )
                        check(
                            0 < cell["kept_tokens"] <= cell["original_tokens"]
                            and math.isclose(
                                cell["kept_ratio"], cell["kept_tokens"] / cell["original_tokens"]
                            ),
                            f"Invalid retention {path}/{key}/{arm}",
                        )
            self.books[part, cohort] = data
        for part in self.parts["run"]["requested"]:
            counted = sum(
                (v for (r, s, _), v in self.tallies.items() if (r, s) == ("shield", part)), Counter()
            )
            for k in ("scheduled", "attempted", "shared", "skipped", "failed", "oom", "unexpected_errors"):
                check(counted[k] == self.parts[part][k], f"Shard/status mismatch {part}/{k}")

    def cohort(self, part, name):
        return list(self.books[part, name].values())


def same_pages(left, right):
    """Enforce page, question and reference identity whenever cohorts are joined."""
    check(
        left["page"]["image_sha256"] == right["page"]["image_sha256"]
        and uid(left["page"]) == uid(right["page"]),
        "Different page on paired join",
    )
    for field in ("question", "answers"):
        check(
            left.get(field, left["page"].get(field)) == right.get(field, right["page"].get(field)),
            f"Different {field} on paired join",
        )


def augment(rows, donor, names):
    result = []
    for row in rows:
        other = donor[uid(row["page"])]
        same_pages(row, other)
        extra = {name: other["cells"][name] for name in names}
        check(not extra.keys() & row["cells"].keys(), "Duplicate arm on paired join")
        result.append(dict(row, cells={**row["cells"], **extra}))
    return result


def roles(model, b):
    resize = "internvl_resize" if model == IV else "naive_resize"
    pix = "pixelprune_tile" if model == IV else "pixelprune"
    clear = {Q4: "clearexit_L5", Q8: "clearexit_L8", IV: "clearexit"}[model]
    return dict(
        clear=f"{clear}_matched_{b}",
        previt=f"previt_grad_matched_{b}",
        adapt=f"{resize}_adapt_{b}",
        fixed=f"{resize}_{b}",
        floor=f"{pix}_adapt_{b}",
        raw=f"{pix}_tau_{b}",
        zero=pix + "_tau0",
        full="full",
    )


def floor_flags(cell):
    k, n = cell["kept_tokens"], cell["original_tokens"]
    exact = k == min(n, 256)
    budgeted = cell.get("method") != "full" and not cell.get("method", "").endswith("tau0")

    def below(field):
        return cell.get(field) is not None and cell[field] < 256

    nominal = budgeted and below("nominal_k")
    return dict(
        kept_at_floor=exact,
        nominal_below_floor=nominal,
        floor_binding=exact or nominal,
        requested_below_floor=below("requested_k"),
        target_below_floor=below("target_k"),
        kept_or_target_below=exact or below("target_k"),
        kept_or_requested_below=exact or below("requested_k"),
    )


def stats(rows, arm):
    cells = [r["cells"][arm] for r in rows]
    valid = [c for c in cells if ok(c)]
    out = dict(arm=arm, scheduled=len(rows), n=len(valid), failed=len(cells) - len(valid))
    if not valid:
        return out
    scores = [c["score"] for c in valid]
    out.update(
        score=fmean(scores),
        score_sum=math.fsum(scores),
        correct=int(sum(scores)) if all(r["page"]["dataset"] in BINARY for r in rows) else None,
        peak_mib=max(c["peak_vram_mib"] for c in valid),
        mean_kept=fmean(c["kept_tokens"] for c in valid),
        mean_retention=fmean(c["kept_tokens"] / c["original_tokens"] for c in valid),
        pooled_retention=sum(c["kept_tokens"] for c in valid) / sum(c["original_tokens"] for c in valid),
    )
    for field in (CLOCK, *COMPONENTS):
        if all(c.get(field) is not None for c in valid):
            arr = [c[field] for c in valid]
            out["mean_" + field] = fmean(arr)
            if field in (CLOCK, MODEL_CLOCK):
                out["p95_" + field] = float(np.quantile(arr, 0.95))
    if "nominal_k" in valid[0]:
        flags = [floor_flags(c) for c in valid]
        out.update({k: sum(v[k] for v in flags) for k in flags[0]})
        out["unattainable_target"] = (
            sum(c["unattainable_target"] for c in valid)
            if all("unattainable_target" in c for c in valid)
            else None
        )
    return out


def arms(rows):
    names = sorted(rows[0]["cells"])
    check(all(set(r["cells"]) == set(names) for r in rows), "Inconsistent arm coverage")
    return names


def draw_counts(n, rng):
    """Store the frequencies of IID draws in small integer matrices."""
    counts = np.empty((DRAWS, n), dtype=np.int16)
    for start in range(0, DRAWS, 128):
        block = counts[start : start + 128]
        idx = rng.integers(n, size=block.shape) + n * np.arange(len(block))[:, None]
        block[:] = np.bincount(idx.ravel(), minlength=block.size).reshape(block.shape)
    return counts


@lru_cache(maxsize=12)
def page_draws(sizes):
    # Match the Shield page-bootstrap protocol: one seed, frozen row order,
    # one full block of draws per stratum in order of first appearance.
    rng = np.random.default_rng(SEED)
    return tuple(draw_counts(n, rng) for n in sizes)


@lru_cache(maxsize=16)
def cluster_draws(label, keys):
    # Keying these streams also keeps the two density bands independent.
    rng = np.random.default_rng(int(digest([SEED, label, keys]), 16))
    return draw_counts(len(keys), rng)


def design(rows, unit="page"):
    """Return independent clusters and fixed stratum weights for a prompt-weighted mean."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        p = row["page"]
        label = "OCRBench" if unit == "image" else row.get("bootstrap_stratum", stratum(p))
        cluster = p["image_sha256"] if unit in ("image", "task_image") else uid(p)
        groups[label][cluster].append(i)
    return groups


def resampling_plan(rows, unit):
    groups = design(rows, unit)
    if unit == "page":
        matrices = page_draws(tuple(len(group) for group in groups.values()))
        for members, counts in zip(groups.values(), matrices, strict=True):
            yield members, tuple(members), counts
    else:
        for label, members in sorted(groups.items()):
            keys = tuple(sorted(members))
            yield members, keys, cluster_draws(label, keys)


def bootstrap(rows, values, unit="page"):
    values = np.asarray(values, dtype=np.float64)
    boot = np.zeros((DRAWS, values.shape[1]))
    for members, keys, counts in resampling_plan(rows, unit):
        sizes = np.array([len(members[k]) for k in keys])
        sums = np.array([values[members[k]].sum(axis=0) for k in keys])
        denom = len(keys) if np.all(sizes == 1) else (counts @ sizes)[:, None]
        boot += (sizes.sum() / len(rows)) * ((counts @ sums) / denom)
    return boot


def interval(draws):
    return list(map(float, np.quantile(draws, [0.025, 0.975])))


def endpoint(delta, draws):
    p = (1 + np.count_nonzero(np.abs(draws - delta) >= abs(delta) - 1e-12)) / (1 + len(draws))
    return dict(
        delta=float(delta),
        ci95=interval(draws),
        p_boot=float(p),
        p_raw=float(p),
        test="null-centered paired bootstrap",
    )


def mcnemar(left, right):
    wins = int(np.sum((left == 1) & (right == 0)))
    losses = int(np.sum((left == 0) & (right == 1)))
    n = wins + losses
    prob = min(Fraction(1), Fraction(2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)), 2**n))
    return dict(left_only=wins, right_only=losses, p_exact=float(prob), p_fraction=str(prob))


def infer(rows, terms, family, label, *, metrics=ENDPOINTS, unit="page", **scope):
    """Linear contrast evaluated on each common prompt before resampling."""
    valid = [r for r in rows if all(ok(r["cells"][a]) for a, w in terms)]
    check(valid, f"Empty contrast {label}")
    x = np.array([[[r["cells"][a][m] for m in metrics] for a, _ in terms] for r in valid])
    weights = np.array([w for _, w in terms])
    v = np.einsum("ijk,j->ik", x, weights)
    draws = bootstrap(valid, v, unit)
    result = dict(
        **scope,
        contrast=label,
        family=family,
        n=len(valid),
        images=len({r["page"]["image_sha256"] for r in valid}),
        terms=dict(terms),
        unit=unit,
    )
    for j, metric in enumerate(metrics):
        result[metric] = endpoint(v[:, j].mean(), draws[:, j])
        if (
            metric == "score"
            and list(weights) == [1, -1]
            and all(r["page"]["dataset"] in BINARY for r in valid)
        ):
            mc = mcnemar(x[:, 0, j], x[:, 1, j])
            result[metric].update(mcnemar=mc, test="exact McNemar", p_raw=mc["p_exact"])
    return result


def pair(rows, a, b, family, label=None, **options):
    return infer(rows, [(a, 1), (b, -1)], family, label or f"{a} − {b}", **options)


def add_arm_ci(out, rows, metrics, unit="page"):
    arm = out["arm"]
    valid = [r for r in rows if ok(r["cells"][arm])]
    draws = bootstrap(valid, [[r["cells"][arm][m] for m in metrics] for r in valid], unit)
    for j, field in enumerate(metrics):
        out[field + "_ci95"] = interval(draws[:, j])
    return out


def holm(records):
    families = defaultdict(list)
    for r in records:
        for metric, value in r.items():
            if isinstance(value, dict) and "p_raw" in value:
                families[r["family"], metric].append(value)
    sizes = []
    for (name, metric), values in sorted(families.items()):
        for source, target in (("p_raw", "p_holm"), ("p_boot", "p_boot_holm")):
            ordered = sorted(values, key=lambda v: v[source])
            adjusted = 0.0
            for j, v in enumerate(ordered):
                adjusted = min(1.0, max(adjusted, (len(values) - j) * v[source]))
                v[target] = adjusted
                v["family_size"] = len(values)
        sizes.append(dict(family=name, endpoint=metric, tests=len(values)))
    return sizes


LABELS = {
    "model": "Model",
    "arm": "Arm",
    "budget": "Budget %",
    "n": "Scored n",
    "scheduled": "Scheduled",
    "score": "Score",
    "correct": "Correct",
    "mean_e2e_ttft_ms": "E2E mean ms",
    "p95_e2e_ttft_ms": "E2E p95 ms",
    "peak_mib": "Peak MiB",
    "mean_retention": "Mean K/N",
    "pooled_retention": "ΣK/ΣN",
    "floor_binding": "Floor union",
    "unattainable_target": "Unattainable",
    "mean_kept": "Mean K",
    "mean_model_ttft_ms": "Model mean ms",
    "p95_model_ttft_ms": "Model p95 ms",
    "mean_vit_ms": "ViT ms",
    "mean_llm_prefill_ms": "LLM prefill ms",
    "mean_preprocess_ms": "Preparation ms",
    "mean_selector_ms": "Selector ms",
    "mean_resize_ms": "Resize ms",
    "native_N": "Native N",
    "images": "Images",
    "stratum": "Stratum",
    "subset": "Subset",
    "contrast": "Paired contrast",
    "kept_at_floor": "K = min(N,256)",
    "nominal_below_floor": "Nominal <256",
    "kept_or_target_below": "K at floor or target_k <256",
    "target_below_floor": "target_k <256",
    "e2e_ttft_ms": "E2E ms",
    "model_ttft_ms": "Model TTFT ms",
    "selector_ms": "Selector ms",
    "p95_e2e_ms": "E2E p95 ms",
    "oom": "OOMs",
    "K_knee": "Knee K",
    "last_plateau_K": "Last plateau K",
    "dimensions": "Width × height (px)",
    "equal_task_macro": "Equal-task score",
    "natural_doc_only": "Natural DocVQA score",
    "equal_task_natural_doc": "Equal-task, natural DocVQA",
    "panel_task_mix_natural_doc": "Panel task weights, natural DocVQA",
}
PERF = ["n", "score", "mean_e2e_ttft_ms", "p95_e2e_ttft_ms", "peak_mib", "mean_retention", "pooled_retention"]
TIMINGS = ["mean_" + m for m in COMPONENTS]
FLOORS = [
    "n",
    "kept_at_floor",
    "nominal_below_floor",
    "floor_binding",
    "target_below_floor",
    "kept_or_target_below",
    "unattainable_target",
]


def heading(col):
    key, _, kind = col.partition(":")
    label = LABELS.get(key, key.replace("_", " "))
    if kind in ("effect", "interval"):
        return f"{'Δ ' if kind == 'effect' else ''}{label} [95% CI]"
    if kind in ("p_raw", "p_holm"):
        return label + (" p" if kind == "p_raw" else " Holm p")
    if kind == "discordant":
        return "Left only / right only"
    return label if key in LABELS else label[:1].upper() + label[1:]


def md_value(row, col):
    key, _, kind = col.partition(":")
    x = row.get(key)
    if x is None:
        return "—"
    if kind == "effect":
        return f"{x['delta']} [{x['ci95'][0]}, {x['ci95'][1]}]"
    if kind == "interval":
        return f"{x['mean']:.6g} [{x['ci95'][0]}, {x['ci95'][1]}]"
    if kind in ("p_raw", "p_holm"):
        return str(x[kind])
    if kind == "discordant":
        mc = x.get("mcnemar")
        return f"{mc['left_only']} / {mc['right_only']}" if mc else "—"
    if key.endswith("_ci95"):
        return f"[{x[0]}, {x[1]}]"
    if isinstance(x, float):
        return str(x) if kind == "exact" else f"{x:.6g}"
    if isinstance(x, dict):
        return ", ".join(f"{k}={v}" for k, v in x.items())
    if isinstance(x, list):
        if key == "dimensions":
            return " × ".join(map(str, x))
        return ", ".join(map(str, x))
    return str(x).replace("|", "\\|").replace("\n", " ")


class Section:
    def __init__(self, title):
        self.data = dict(title=title, notes=[], tables={})
        self.blocks, self.tests = [], []

    def note(self, text):
        self.data["notes"].append(text)
        self.blocks.append(text)

    def table(self, name, title, rows, columns=None, views=None):
        check(name not in self.data["tables"], f"Duplicate table {name}")
        self.data["tables"][name] = dict(title=title, rows=rows)
        if columns:
            self.blocks.append((name, title, columns))
        for suffix, cols in views or ():
            self.blocks.append((name, title + " " + suffix, cols))
        return rows

    def contrasts(self, name, title, records, ids, metrics=ENDPOINTS):
        self.tests.extend(records)
        columns = [*ids, "contrast", "n"]
        for metric in metrics:
            columns += [metric + ":effect", metric + ":p_raw", metric + ":p_holm"]
            if metric == "score" and any("mcnemar" in r[metric] for r in records):
                columns += ["score:discordant"]
        self.table(name, title, records, columns)
        self.data["tables"][name]["families"] = sorted({r["family"] for r in records})
        return records

    def render(self):
        lines = []
        for block in self.blocks:
            if isinstance(block, str):
                lines.extend([block, ""])
                continue
            if len(block) == 4:
                name, title, index, columns = block
                rows = self.data["tables"][name]["rows"]
                lines.extend(
                    [
                        "### " + title,
                        "",
                        "| Subset | " + " | ".join(columns) + " |",
                        "| " + " | ".join(["---"] * (len(columns) + 1)) + " |",
                    ]
                )
                for label, group in group_rows(rows, lambda r: r[index]).items():
                    counts = {r["arm"]: f"{r['correct']}/{r['n']}" for r in group}
                    lines.append("| " + label + " | " + " | ".join(counts[c] for c in columns) + " |")
                lines.append("")
                continue
            name, title, cols = block
            lines.extend(["### " + title, ""])
            rows = self.data["tables"][name]["rows"]
            fold = name in {"paired_glyph_contrasts", "density_simple_contrasts"} or name.endswith(
                "_task_contrasts"
            )
            if fold:
                lines.extend(["<details>", f"<summary>Show {len(rows)} paired contrasts</summary>", ""])
            families = self.data["tables"][name].get("families")
            if families:
                lines.extend(["Holm adjustment uses the **" + ", ".join(families) + "** family.", ""])
            lines.extend(
                ["| " + " | ".join(map(heading, cols)) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
            )
            for r in rows:
                lines.append("| " + " | ".join(md_value(r, c) for c in cols) + " |")
            lines.append("")
            if fold:
                lines.extend(["</details>", ""])
        return lines


def audit(d, s):
    tally = []
    for run in RUN:
        parts = [v for (r, _, _), v in d.tallies.items() if r == run]
        counts = {k: sum(v[k] for v in parts) for k in parts[0]}
        tally.append(
            dict(
                run=RUN[run],
                status=d.status[run]["status"],
                files=sum(f.is_file() and not f.name.startswith(".") for f in (d.root / RUN[run]).rglob("*")),
                **counts,
            )
        )
    s.table(
        "runs",
        "Archived runs",
        tally,
        ["run", "status", "files", "scheduled", "attempted", "shared", "scored", "oom", "unexpected_errors"],
    )
    sums = {
        k: sum(r[k] for r in tally)
        for k in ("scheduled", "attempted", "shared", "scored", "failed", "oom", "unexpected_errors")
    }
    s.table("all_run_totals", "Totals across runs", [sums], list(sums))
    s.note(
        "Scheduled counts are prediction cells, including shared clocks and first-token repeats. Calibration, "
        "roofline microbenchmarks and glyph probes have separate denominators. Night’s wrapper recorded a failed exit. "
        "Its Qwen8 stage is partial. Shield’s outer process exited successfully and its internal p4 status includes the caught OOMs."
    )
    parts = []
    for p in d.parts["run"]["requested"]:
        counts = [v for (r, k, _), v in d.tallies.items() if (r, k) == ("shield", p)]
        parts.append(
            dict(part=p, status=d.parts[p]["status"], **{k: sum(c[k] for c in counts) for k in counts[0]})
        )
    s.table(
        "shield_parts",
        "Shield parts reconciled to status logs",
        parts,
        [
            "part",
            "status",
            "scheduled",
            "attempted",
            "shared",
            "skipped",
            "failed",
            "oom",
            "unexpected_errors",
        ],
    )
    by_stage = [dict(run=RUN[r], stage=st, cohort=ds, **v) for (r, st, ds), v in sorted(d.tallies.items())]
    s.table(
        "cohort_counts",
        "Prediction counts by archived stage and dataset",
        by_stage,
        ["run", "stage", "cohort", "scheduled", "scored", "shared", "failed"],
    )
    env_rows = []
    for (r, stage), cfg in d.config.items():
        fields = {k: v for k, v in cfg.items() if k not in ("methods", "datasets", "pixelprune", "resize")}
        env_rows.append(dict(run=r, stage=stage, **fields))
    for model, revision in d.env["shield"]["model_revisions"].items():
        e = d.env["shield"]
        env_rows.append(
            dict(
                run="shield",
                stage="prospective",
                model=model,
                revision=revision,
                processor_revision=e["processor_revisions"][model],
                backend=e["sdpa_backend"],
                **{k: e[k] for k in ("torch", "transformers", "cuda", "gpu", "dtype", "code_sha256")},
            )
        )
    s.table(
        "environments",
        "Software, hardware and model identity",
        env_rows,
        [
            "run",
            "stage",
            "model",
            "revision",
            "processor",
            "torch",
            "transformers",
            "cuda",
            "gpu",
            "dtype",
            "backend",
        ],
    )
    s.note(
        "Discovery configurations record null model revisions. Shield pins each processor to the matching model commit. "
        "Full environment records, source snapshots, dataset fingerprints and input digests are in the JSON provenance."
    )
    e = d.env["shield"]
    s.table(
        "shield_build",
        "Shield execution settings",
        [dict(setting=k, value=v) for k, v in e.items() if not isinstance(v, dict)],
        ["setting", "value"],
    )
    parity = []
    for model in MODELS:
        rec = d.read(d.shield / "models" / model / "parity.json")
        for mode, values in [("keep_all", rec)] + ([("pruned", rec["pruned"])] if "pruned" in rec else []):
            check(
                values["max_abs_logit_error"] == values["cached_step_max_abs_error"] == 0,
                f"Model parity failed for {model}/{mode}",
            )
            parity.append(
                dict(
                    model=DISPLAY[model],
                    mode=mode,
                    K=values.get("kept_tokens", values.get("groups")),
                    tiles=values.get("tiles"),
                    prefill_error=values["max_abs_logit_error"],
                    cached_error=values["cached_step_max_abs_error"],
                )
            )
    s.table(
        "parity",
        "Full-logit and cached-step parity",
        parity,
        ["model", "mode", "K", "tiles", "prefill_error", "cached_error"],
    )
    matrix = d.books["p4", "matrix"]
    failures = [dict(f) for f in d.failures]
    for f in failures:
        if f["run"] == "shield":
            cells = d.books[f["stage"], f["cohort"]][f["page"]]["cells"]
            f["other_arms_completed"] = sorted(k for k, c in cells.items() if ok(c))
        else:
            row = d.legacy[f["run"], f["stage"], f["cohort"]][f["page"]]
            f["native_N"] = next(c["original_tokens"] for c in row["cells"].values() if ok(c))
    s.table(
        "oom_pages",
        "Individual OOMs across the four runs",
        failures,
        ["run", "stage", "cohort", "page", "dataset", "native_N", "dimensions", "arm"],
    )
    s.table(
        "qwen8_completion",
        "Qwen8 matrix completion by arm",
        [
            {
                k: v
                for k, v in stats(list(matrix.values()), arm).items()
                if k in ("arm", "n", "scheduled", "failed")
            }
            for arm in arms(list(matrix.values()))
        ],
        ["arm", "n", "scheduled", "failed"],
    )
    comparisons = []
    for row in d.cohort("p0", "legacy"):
        page = row["page"]
        ds, key = page["dataset"], uid(page)
        raw = d.legacy["night", Q4, ds][key]
        same_pages(row, raw)
        meta = next(p for p in d.manifests["night", Q4, ds]["rows"] if p["id"] == page["id"])
        check(digest(meta) == page["legacy_prompt_digest"], f"Replay prompt digest {key}")
        ref, live = raw["cells"]["geoprune_50"], row["cells"]["geoprune_50"]
        score = rescore(ds, meta["source"], tuple(meta["answers"]), live["prediction"], False)
        equal = {
            k: ref[k] == live[k] for k in ("prediction", "original_tokens", "kept_tokens", "generated_tokens")
        }
        equal["score"] = ref["score"] == score
        check(
            all(equal.values()) and live["legacy_match"] and not live["differences"],
            f"Legacy replay parity {key}",
        )
        comparisons.append(dict(page=key, dataset=ds, **equal))
    s.table("legacy_replay_pages", "Legacy replay comparisons by prompt", comparisons)
    replay_groups = {"all": comparisons, **group_rows(comparisons, lambda r: r["dataset"])}
    s.table(
        "legacy_replay",
        "GeoPrune replay against the archived night prediction",
        [
            dict(
                dataset=k,
                n=len(v),
                **{
                    f: sum(r[f] for r in v)
                    for f in ("prediction", "score", "original_tokens", "kept_tokens", "generated_tokens")
                },
            )
            for k, v in replay_groups.items()
        ],
        ["dataset", "n", "prediction", "score", "original_tokens", "kept_tokens", "generated_tokens"],
    )
    return tally


def rooflines(d, s):
    f = d.root / RUN["litmus"] / "roofline"
    raw = list(csv.DictReader(io.StringIO(d.raw(f / "roofline_batch_sweep.csv").decode())))
    rows = [
        {
            k: (
                int(v)
                if k in ("K", "batch_size", "L_text", "iterations", "warmup", "total_tokens")
                else float(v)
            )
            for k, v in r.items()
        }
        for r in raw
    ]
    reports = {Q4: (rows, d.read(f / "roofline_knee_summary.json"))}
    for model in (IV, Q8):
        data = d.read(d.shield / PART[model] / f"roofline_{model}.json")
        for r in data["rows"]:
            check(
                len(r["times_ms"]) == r["iterations"] and median(r["times_ms"]) == r["median_ms"],
                f"Roofline iteration median {model}/{r['K']}",
            )
        reports[model] = data["rows"], data
    knees, curves = [], []
    for model, (data, log) in reports.items():
        for b, vals in sorted(group_rows(data, lambda r: r["batch_size"]).items()):
            vals.sort(key=lambda r: r["K"])
            check(vals[0]["K"] == 32 and len({v["K"] for v in vals}) == len(vals), "Invalid K sweep")
            base = vals[0]["median_ms"]
            idx = next(i for i, r in enumerate(vals) if r["median_ms"] > base * 1.05)
            expected = dict(baseline_median_ms=base, K_knee=vals[idx]["K"], last_plateau_K=vals[idx - 1]["K"])
            check(expected == log["batches"][str(b)], f"Reported knee disagrees {model}/{b}")
            knees.append(dict(model=DISPLAY[model], B=b, threshold_ms=1.05 * base, **expected))
            curves += [dict(model=DISPLAY[model], **r) for r in vals]
    s.note(
        "Figure 1 uses decoder-prefill medians. The knee is the first sampled K exceeding 1.05 × the K=32 median "
        "at the same batch size. Last plateau K is the immediately preceding sampled K."
    )
    s.table(
        "knees",
        "First 5% crossing",
        knees,
        ["model", "B", "baseline_median_ms:exact", "threshold_ms:exact", "last_plateau_K", "K_knee"],
    )
    s.table(
        "figure1_curves",
        "Figure 1 data",
        curves,
        ["model", "batch_size", "K", "median_ms:exact", "L_text", "warmup", "iterations"],
    )
    return knees


def glyphs(d, s):
    log = d.read(d.shield / "p0/glyph_layers.json")
    seeds = list(map(str, log["seeds"]))
    pages = {Q4: log["pages"]}
    for model in (IV, Q8):
        pages[model] = d.read(d.root / RUN["night"] / model / "audit.json")["images"]
    hashes = {k: log["pages"][k]["image_sha256"] for k in seeds}
    reference = sha("".join(hashes.values()).encode())
    check(
        len(set(hashes.values())) == len(seeds) == 24 and reference == log["reference_pages_sha256"],
        "Glyph digest",
    )
    for model, rows in pages.items():
        check({k: v["image_sha256"] for k, v in rows.items()} == hashes, f"Glyph pages differ {model}")
    s.note(
        f"All three models agree seed by seed on {len(hashes)} independent glyph-mask pages. "
        f"The SHA-256 of the concatenated RGB page hashes in seed order is `{reference}`. "
        "Intervals resample the same 24 pages across layers, ranks and models. They describe uncertainty across pages. "
        "The logs contain one AUROC measurement per page and layer."
    )
    s.table(
        "reference_pages",
        "Reference RGB hashes by seed",
        [dict(seed=k, image_sha256=v) for k, v in hashes.items()],
        ["seed", "image_sha256"],
    )
    idx = np.random.default_rng(log["bootstrap_seed"]).integers(0, len(seeds), (DRAWS, len(seeds)))
    check(log["bootstrap_draws"] == DRAWS, "Glyph draw count changed")

    def estimate(x):
        a = np.asarray(x)
        return dict(mean=float(a.mean()), ci95=interval(a[idx].mean(axis=1)))

    trajectories, raw_pages, effects = [], [], []
    for model, rows in pages.items():
        layers = list(rows[seeds[0]]["layers"])
        check(all(set(r["layers"]) == set(layers) for r in rows.values()), "Incomplete glyph trajectory")
        if model == Q4:
            layers.remove("pre_merger_raw")
            layers.insert(layers.index("pre_merger_norm"), "pre_merger_raw")
        for layer in layers:
            values = [rows[k]["layers"][layer] for k in seeds]
            item = dict(
                model=DISPLAY[model],
                layer=layer,
                n=len(seeds),
                effective_rank=None,
                patch_r0=None,
                patch_r1=None,
                patch_r2=None,
                patch_r4=None,
            )

            def glyph_contrast(values, label):
                # The last raw block and its pre-merger alias share one measurement.
                if layer == "pre_merger_raw":
                    return
                delta = np.asarray(values)
                effects.append(
                    dict(
                        model=DISPLAY[model],
                        layer=layer,
                        n=len(seeds),
                        contrast=label,
                        family="Glyph AUROC contrasts",
                        AUROC=endpoint(delta.mean(), delta[idx].mean(axis=1)),
                    )
                )

            if model == Q4:
                for key, order in (("patch", "patch_first"), ("group", "group_first")):
                    raw = np.array([v[order]["0"] for v in values])
                    for rank in (0, 1, 2, 4):
                        x = np.array([v[order][str(rank)] for v in values])
                        est = estimate(x)
                        archived = log["curves"][layer][order][str(rank)]
                        check(
                            np.allclose(
                                [est["mean"], *est["ci95"]],
                                [archived["mean"], *archived["ci95"]],
                                rtol=0,
                                atol=1e-12,
                            ),
                            f"Glyph CI mismatch {layer}/{order}/{rank}",
                        )
                        item[f"{key}_r{rank}"] = est
                        item[f"{key}_r{rank}_minus_raw"] = estimate(x - raw)
                        if rank:
                            glyph_contrast(x - raw, f"{order}, rank {rank} − raw")
                for rank in ("0", "1", "2", "4"):
                    delta = [v["group_first"][rank] - v["patch_first"][rank] for v in values]
                    item["group_minus_patch_r" + rank] = estimate(delta)
                    glyph_contrast(delta, f"Group first − patch first, rank {rank}")
            else:
                for key, metric in (
                    ("effective_rank", "effective_rank"),
                    ("patch_r0", "raw_auc"),
                    ("patch_r1", "residual_auc"),
                    ("centered_auc", "centered_auc"),
                    ("top1_energy", "top1_energy"),
                    ("mean_pairwise_cosine", "mean_pairwise_cosine"),
                ):
                    item[key] = estimate([v[metric] for v in values])
                item["patch_r1_minus_raw"] = estimate([v["residual_auc"] - v["raw_auc"] for v in values])
                glyph_contrast(
                    [v["residual_auc"] - v["raw_auc"] for v in values], "Patch first, rank 1 − raw"
                )
            trajectories.append(item)
        for k in seeds:
            raw_pages.append(dict(model=DISPLAY[model], seed=int(k), **rows[k]))
    s.note(
        "Qwen4 records patch-first and group-mean-first AUROC at ranks 0, 1, 2 and 4. Its probe did not record "
        "effective rank. The two 8B logs record effective rank, raw, centered and rank-1 AUROC. Rank-2/4 deflation "
        "and group-mean-first measurements are unavailable there. Centering has a separate field. "
        "Qwen4 pre_merger_raw aliases the last raw block. DeepStack taps and final projections retain their saved layer names."
    )
    s.table(
        "figure2_layers",
        "Figure 2 layer trajectories",
        trajectories,
        [
            "model",
            "layer",
            "effective_rank:interval",
            "patch_r0:interval",
            "patch_r1:interval",
            "patch_r2:interval",
            "patch_r4:interval",
        ],
    )
    s.table(
        "figure2_qwen4_group_first",
        "Qwen4 group-mean-first AUROC",
        [
            {"layer": r["layer"], **{f"group_r{i}": r[f"group_r{i}"] for i in (0, 1, 2, 4)}}
            for r in trajectories
            if r["model"] == DISPLAY[Q4]
        ],
        ["layer", *[f"group_r{i}:interval" for i in (0, 1, 2, 4)]],
    )
    s.table("per_page_measurements", "Page-level probe measurements", raw_pages)
    s.contrasts(
        "paired_glyph_contrasts",
        "Paired effects of deflation and aggregation order",
        effects,
        ["model", "layer"],
        ("AUROC",),
    )
    return reference, trajectories


def verify_cohorts(d):
    panels = d.panels
    archives = {}
    for (run, stage, ds), rows in d.legacy.items():
        for key, row in rows.items():
            ref = archives.setdefault(key, row)
            same_pages(ref, row)
    old_images = {r["page"]["image_sha256"] for r in archives.values()}
    matrices = panels["panel_160"]
    check(
        Counter(map(stratum, matrices)) == dict(zip(STRATA, (48, 32, 32, 24, 24))),
        "Unexpected panel composition",
    )
    extra = panels["docvqa_tail_extra"]
    combined = matrices + extra
    hashes = {p["image_sha256"] for p in combined}
    check(
        len(hashes) == len(combined)
        and not hashes & old_images
        and not any(uid(p) in archives for p in combined),
        "Panel/extra pages overlap discovery or each other",
    )
    check(
        all(stratum(p) == "DocVQA_highN" for p in extra)
        and len(extra) == d.index["tail"]["extra_found"]
        and d.index["tail"]["exhausted_validation"],
        "Invalid tail census",
    )
    ocr = panels["ocrbench_1000"]
    old = d.legacy["night", Q4, "OCRBench"]
    old_ocr_hash = {r["page"]["image_sha256"] for r in old.values()}
    for p in ocr:
        check(
            p["in_legacy_400"] == (uid(p) in old)
            and p["in_fresh_600"] == (uid(p) not in old)
            and p["image_disjoint_from_legacy_400"] == (p["image_sha256"] not in old_ocr_hash),
            "OCR subset identity",
        )
    check({int(p["id"]) for p in ocr} == set(range(1000)), "Incomplete official OCRBench IDs")
    cal = {p["image_sha256"] for p in panels["cal_64"]}
    check(
        len(cal) == len(panels["cal_64"]) == 64
        and not cal & (hashes | old_images | {p["image_sha256"] for p in ocr}),
        "Calibration image overlap",
    )
    expected = {
        "legacy": "legacy_32",
        "ocrbench": "ocrbench_1000",
        "matrix": "panel_160",
        "controller": "panel_160",
        "controller_repeats": "replay_32",
        "pixel_k_replay": "replay_32",
        "attribution": "attribution_96",
        "factorial": "factorial_128",
        "tail": "docvqa_tail_extra",
    }
    for (part, name), book in d.books.items():
        frozen = (
            [p for p in matrices if p["dataset"] == "DocVQA"]
            if name == "geo_paired"
            else panels[expected[name]]
        )
        check([r["page"] for r in book.values()] == frozen, f"Wrong frozen population {part}/{name}")
    return dict(
        discovery_images=len(old_images),
        panel_images=len(matrices),
        extra_tail_images=len(extra),
        calibration_images=len(cal),
        panel_and_extra_discovery_image_overlap=len(hashes & old_images),
        official_ocr_images=len({p["image_sha256"] for p in ocr}),
    )


def calibration(d, s):
    results = []
    cal = d.panels["cal_64"]
    for model in MODELS:
        folder = d.shield / "calibration" / model
        frozen = d.read(folder / "frozen.json")
        check(
            frozen["identity"] == d.read(folder / "identity.json")
            and frozen["identity"]["pages_sha256"] == digest(cal),
            f"Calibration identity {model}",
        )
        for (part, name), book in d.books.items():
            if part != PART[model] and not (model == Q4 and part in ("p0", "p1")):
                continue
            check(
                digest(frozen["budgets"]) == d.manifests[part, name]["identity"]["calibration_sha256"],
                f"Scored run used different thresholds {part}/{name}",
            )
            for row in book.values():
                for arm, c in row["cells"].items():
                    if "tau" in c:
                        tau = 0.0 if arm.endswith("tau0") else frozen["budgets"][str(c["budget_pct"])]["tau"]
                        check(c["tau"] == tau, f"Applied threshold differs from calibration {model}/{arm}")
        trials = d.read(folder / "trials.json")
        for b in BUDGETS:
            cell = frozen["budgets"][str(b)]
            k, n = cell["kept"], cell["original"]
            check(
                trials[str(cell["tau"])] == k and len(k) == len(n) == len(cal),
                f"Calibration trial mismatch {model}/{b}",
            )
            mean = fmean(x / y for x, y in zip(k, n, strict=True))
            pooled = sum(k) / sum(n)
            check(
                math.isclose(mean, cell["mean_retention"]) and pooled == cell["pooled_retention"],
                "Calibration retention",
            )
            results.append(
                dict(
                    model=DISPLAY[model],
                    budget=b,
                    n=len(n),
                    tau=cell["tau"],
                    mean_retention=mean,
                    pooled_retention=pooled,
                    target=cell["target"],
                )
            )
    s.note(
        d.sources["calibration"] + " Calibration targets the unweighted mean of per-image retention. "
        "The selector uses CPU pred_2d, max distance and anchoring."
    )
    s.table(
        "frozen_thresholds",
        "Frozen thresholds verified against the per-image trials",
        results,
        ["model", "budget", "n", "tau:exact", "mean_retention:exact", "pooled_retention:exact"],
    )
    data = d.read(d.shield / "p0/selector_timing.json")
    ref = d.books["p0", "legacy"]
    check(data.keys() == ref.keys(), "Timing population differs from replay")
    timings = []
    for key, by_tau in data.items():
        check(
            set(map(float, by_tau))
            == {0.0, next(r["tau"] for r in results if r["model"] == DISPLAY[Q4] and r["budget"] == 50)},
            f"Unexpected selector timing thresholds at {key}",
        )
        for tau, cell in by_tau.items():
            timings.append(
                dict(
                    page=key,
                    stratum=stratum(ref[key]["page"]),
                    dataset=ref[key]["page"]["dataset"],
                    tau=float(tau),
                    **cell,
                )
            )
    groups = group_rows(timings, lambda r: (r["tau"], r["stratum"]))
    for tau, rows in group_rows(timings, lambda r: r["tau"]).items():
        groups[tau, "all"] = rows
    out = []
    tests = []
    for (tau, group), rows in sorted(groups.items()):
        out.append(
            dict(
                tau=tau,
                stratum=group,
                n=len(rows),
                exact_masks=sum(c["exact_mask"] for c in rows),
                equal_k=sum(c["cpu_k"] == c["gpu_k"] for c in rows),
                cpu_ms=fmean(c["cpu_ms"] for c in rows),
                gpu_ms=fmean(c["gpu_ms"] for c in rows),
                gpu_minus_cpu_ms=fmean(c["gpu_ms"] - c["cpu_ms"] for c in rows),
            )
        )
        paired_rows = [ref[r["page"]] for r in rows]
        delta = np.array([[r["gpu_ms"] - r["cpu_ms"]] for r in rows])
        draws = bootstrap(paired_rows, delta)
        tests.append(
            dict(
                tau=tau,
                stratum=group,
                n=len(rows),
                contrast="GPU − CPU",
                family="Selector device timing",
                selector_ms=endpoint(delta.mean(), draws[:, 0]),
            )
        )
    s.table(
        "selector_timing",
        "Qwen4 selector latency by threshold and stratum",
        out,
        [
            "tau:exact",
            "stratum",
            "n",
            "cpu_ms:exact",
            "gpu_ms:exact",
            "gpu_minus_cpu_ms:exact",
            "exact_masks",
            "equal_k",
        ],
    )
    s.table("selector_pages", "Individual CPU and GPU selector measurements", timings)
    s.contrasts(
        "device_contrasts",
        "Paired selector timing differences",
        tests,
        ["tau:exact", "stratum"],
        ("selector_ms",),
    )
    return out


def ocrbench(d, s):
    rows = d.cohort("p1", "ocrbench")
    names = arms(rows)
    a, f, p, raw = "naive_resize_adapt_50", "naive_resize_50", "pixelprune_adapt_50", "pixelprune_tau_50"
    comparisons = [(a, f), (p, raw)] + [
        (a, b)
        for b in (
            p,
            "clearexit_L5_adapt_50",
            "previt_grad_adapt_50",
            "geoprune_pre_merger_adapt_50",
            "pixelprune_tau0",
            "full",
        )
    ]
    check(set(itertools.chain.from_iterable(comparisons)) == set(names), "Unexpected OCR arms")
    main = [add_arm_ci(stats(rows, arm), rows, ENDPOINTS, "image") for arm in names]
    s.note(
        "Official OCRBench v1 scores were re-evaluated from decoded answers, including the case-sensitive HME100k rule. "
        "Each CI resamples distinct RGB hashes with replacement, carrying every question attached to a sampled image. "
        "Accuracy is prompt-weighted within each draw. McNemar uses prompt discordances and assumes independent pairs. "
        "The JSON also gives the image-cluster bootstrap p-value."
    )
    panel_ocr = [r for r in d.cohort("p2", "matrix") if r["page"]["dataset"] == "OCRBench"]
    shared = sum(bool(c.get("reused_observation")) for r in panel_ocr for c in r["cells"].values())
    s.note(
        f"The official benchmark includes its legacy-400 subset. The unseen panel also contains {len(panel_ocr)} "
        f"of these official benchmark questions. Its Qwen4 matrix reuses {shared} official observations."
    )
    s.table(
        "official",
        "Official OCRBench",
        main,
        ["arm", "correct", *PERF],
        views=[
            ("component means", ["arm", *TIMINGS]),
            (
                "image-cluster intervals",
                ["arm", "n", "score", "score_ci95", "mean_e2e_ttft_ms", "e2e_ttft_ms_ci95"],
            ),
        ],
    )
    categories = group_rows(rows, lambda r: r["category"])
    check(len(categories) == 10 and len(names) == 9, "Official OCRBench design changed")

    def counts(cohorts):
        return [
            dict(
                subset=k,
                arm=name,
                correct=sum(int(r["cells"][name]["score"]) for r in v),
                n=len(v),
                images=len({r["page"]["image_sha256"] for r in v}),
            )
            for k, v in cohorts.items()
            for name in names
        ]

    for key, title, groups in (
        ("categories", "Official category breakdown", categories),
        (
            "subsets",
            "Legacy, fresh and image-disjoint questions",
            {
                k: [r for r in rows if r["page"][k]]
                for k in ("in_legacy_400", "in_fresh_600", "image_disjoint_from_legacy_400")
            },
        ),
    ):
        data = counts(groups)
        s.table(key, title, data)
        s.blocks.append((key, title + " (correct / prompts)", "subset", names))
    primary = [pair(rows, l, r, "OCRBench primary", unit="image") for l, r in comparisons]
    s.contrasts("primary_contrasts", "Official OCRBench paired contrasts", primary, [])
    strata = {
        "N≤256": [r for r in rows if r["page"]["native_qwen4_n"] <= 256],
        "N>256": [r for r in rows if r["page"]["native_qwen4_n"] > 256],
        "N>256, raw K<256": [
            r for r in rows if r["page"]["native_qwen4_n"] > 256 and r["cells"][raw]["kept_tokens"] < 256
        ],
    }
    bypass = []
    for arm in (a, p):
        small = strata["N≤256"]

        def equals(r, k):
            return r["cells"][arm][k] == r["cells"]["full"][k]

        counts_equal = {
            k: sum(equals(r, k) for r in small)
            for k in ("prediction", "first_token_id", "score", "kept_tokens", "execution_signature")
        }
        bypass.append(
            dict(
                arm=arm,
                n=len(small),
                **counts_equal,
                native_k=sum(r["cells"][arm]["kept_tokens"] == r["page"]["native_qwen4_n"] for r in small),
                bypass_flag=sum(r["cells"][arm].get("bypass_native_full", False) for r in small)
                if arm == p
                else None,
            )
        )
    s.table(
        "native_bypass",
        "Exact native bypass against full at N ≤ 256",
        bypass,
        [
            "arm",
            "n",
            "prediction",
            "first_token_id",
            "score",
            "kept_tokens",
            "native_k",
            "execution_signature",
            "bypass_flag",
        ],
    )
    s.table(
        "mechanism_arms",
        "Mechanism strata",
        [dict(stratum=k, **stats(v, arm)) for k, v in strata.items() for arm in names],
        ["stratum", "arm", "correct", "n", "score", "mean_e2e_ttft_ms", "p95_e2e_ttft_ms", "mean_kept"],
    )
    mech = [
        pair(v, l, r, "OCRBench mechanism", stratum=k, unit="image")
        for k, v in strata.items()
        for l, r in [(a, f), (p, raw), (a, p)]
    ]
    s.contrasts(
        "mechanism_contrasts", "Mechanism contrasts within native size and raw-K strata", mech, ["stratum"]
    )
    return main, primary, mech


def natural_weights(d):
    rows = d.legacy["night", Q4, "DocVQA"].values()
    high = sum(r["cells"]["full"]["original_tokens"] > 4096 for r in rows)
    return high, len(rows)


def budget_terms(model, b):
    r = roles(model, b)
    return {
        label: [(r[a], 1), (r[c], -1)]
        for label, a, c in [
            ("ClearExit − adaptive resize", "clear", "adapt"),
            ("PreViT − adaptive resize", "previt", "adapt"),
            ("adaptive PixelPrune − adaptive resize", "floor", "adapt"),
            ("adaptive resize − fixed resize", "adapt", "fixed"),
            ("adaptive PixelPrune − raw PixelPrune", "floor", "raw"),
        ]
    }


def reweight(rows, arm, high_share):
    # Weights apply to stratum means. Any incomplete baseline remains conditional on successful pages.
    strata = group_rows(rows, lambda r: stratum(r["page"]))
    valid = {g: [r["cells"][arm] for r in v if ok(r["cells"][arm])] for g, v in strata.items()}
    check(all(valid.values()) and set(valid) == set(STRATA), "Empty stratum in weighted estimate")
    observed = {g: len(c) / sum(map(len, valid.values())) for g, c in valid.items()}
    doc_pair = STRATA[:2]
    observed_doc = sum(observed[g] for g in doc_pair)
    empirical_high = observed[doc_pair[0]] / observed_doc
    measured_rows = [r for r in rows if ok(r["cells"][arm])]
    values = np.array([[r["cells"][arm][m] for m in ENDPOINTS] for r in measured_rows])
    means, draws = {}, {}
    for members, keys, counts in resampling_plan(measured_rows, "page"):
        indices = [members[k][0] for k in keys]
        g = stratum(measured_rows[indices[0]]["page"])
        means[g] = values[indices].mean(axis=0)
        draws[g] = (counts @ values[indices]) / len(keys)
    out = {}
    for key, task_doc, high, others in [
        ("equal_task_macro", 0.25, empirical_high, [0.25] * 3),
        ("natural_doc_only", 1.0, high_share, [0.0] * 3),
        ("equal_task_natural_doc", 0.25, high_share, [0.25] * 3),
        ("panel_task_mix_natural_doc", observed_doc, high_share, [observed[g] for g in STRATA[2:]]),
    ]:
        weights = [task_doc * high, task_doc * (1 - high), *others]
        point = sum(w * means[g] for g, w in zip(STRATA, weights, strict=True))
        dist = sum(w * draws[g] for g, w in zip(STRATA, weights, strict=True))
        out[key], out[key + "_e2e_ms"] = map(float, point)
        out[key + "_ci95"], out[key + "_e2e_ms_ci95"] = interval(dist[:, 0]), interval(dist[:, 1])
    return out


def resize_movement(rows, model):
    a, b = (roles(model, k)["adapt"] for k in (25, 50))
    counted = []
    for row in rows:
        low, base = row["cells"][a], row["cells"][b]
        flags25, flags50 = floor_flags(low), floor_flags(base)
        diff = low["score"] - base["score"]
        counted.append(
            dict(
                page=uid(row["page"]),
                stratum=stratum(row["page"]),
                score25=low["score"],
                score50=base["score"],
                diff=diff,
                floor25=flags25["floor_binding"],
                floor50=flags50["floor_binding"],
                K25=low["kept_tokens"],
                K50=base["kept_tokens"],
                request25=low["requested_k"],
                request50=base["requested_k"],
                prediction_changed=low["prediction"] != base["prediction"],
                e2e_delta_ms=low[CLOCK] - base[CLOCK],
            )
        )
    groups = {"all": counted, **group_rows(counted, lambda c: c["stratum"])}
    out = []
    for key, v in groups.items():
        out.append(
            dict(
                model=DISPLAY[model],
                stratum=key,
                n=len(v),
                score50=fmean(c["score50"] for c in v),
                score25=fmean(c["score25"] for c in v),
                delta=fmean(c["diff"] for c in v),
                contribution_to_panel=math.fsum(c["diff"] for c in v) / len(rows),
                floor50=sum(c["floor50"] for c in v),
                floor25=sum(c["floor25"] for c in v),
                newly_floor_bound=sum(c["floor25"] and not c["floor50"] for c in v),
                left_floor=sum(c["floor50"] and not c["floor25"] for c in v),
                request_changed=sum(c["request25"] != c["request50"] for c in v),
                K_changed=sum(c["K25"] != c["K50"] for c in v),
                predictions_changed=sum(c["prediction_changed"] for c in v),
                score_up=sum(c["diff"] > 0 for c in v),
                score_down=sum(c["diff"] < 0 for c in v),
                score_tied=sum(c["diff"] == 0 for c in v),
                score_changed_at_same_K=sum(c["K25"] == c["K50"] and c["diff"] != 0 for c in v),
                e2e_delta_ms=fmean(c["e2e_delta_ms"] for c in v),
            )
        )
    return out, [dict(model=DISPLAY[model], **c) for c in counted]


def density_analysis(rows, model, b):
    clear, resize = (roles(model, b)[k] for k in ("clear", "adapt"))
    report, tests, simple = [], [], []
    av = np.zeros(2)
    pooled_draws = np.zeros((DRAWS, 2))
    for label, items in group_rows(rows, lambda r: stratum(r["page"])).items():
        density = [r["page"]["block_contrast_density"] for r in items]
        cut = median(density)
        bins = group_rows(
            items, lambda r: "sparse" if r["page"]["block_contrast_density"] <= cut else "dense"
        )
        deltas, draws = {}, {}
        for band, group in sorted(bins.items()):
            v = np.array([[r["cells"][clear][m] - r["cells"][resize][m] for m in ENDPOINTS] for r in group])
            deltas[band] = v.mean(axis=0)
            draws[band] = bootstrap(group, v, "density_page")
            result = dict(
                model=DISPLAY[model],
                budget=b,
                stratum=label,
                band=band,
                n=len(group),
                contrast="ClearExit − adaptive resize",
                family="Matrix within-density contrasts",
                **{m: endpoint(deltas[band][i], draws[band][:, i]) for i, m in enumerate(ENDPOINTS)},
            )
            if all(r["page"]["dataset"] in BINARY for r in group):
                mc = mcnemar(*[np.array([r["cells"][a]["score"] for r in group]) for a in (clear, resize)])
                result["score"].update(mcnemar=mc, test="exact McNemar", p_raw=mc["p_exact"])
            simple.append(result)
            report.append(
                dict(
                    model=DISPLAY[model],
                    budget=b,
                    stratum=label,
                    band=band,
                    median_density=cut,
                    ties_at_median=density.count(cut),
                    n=len(group),
                    score_delta=deltas[band][0],
                    score_ci95=interval(draws[band][:, 0]),
                    e2e_delta_ms=deltas[band][1],
                    e2e_ci95=interval(draws[band][:, 1]),
                )
            )
        diff = deltas["dense"] - deltas["sparse"]
        boot = draws["dense"] - draws["sparse"]
        tests.append(
            dict(
                model=DISPLAY[model],
                budget=b,
                stratum=label,
                n=len(items),
                contrast="Dense − sparse",
                family="Matrix density interactions",
                **{m: endpoint(diff[i], boot[:, i]) for i, m in enumerate(ENDPOINTS)},
            )
        )
        av += diff * len(items) / len(rows)
        pooled_draws += boot * len(items) / len(rows)
    tests.append(
        dict(
            model=DISPLAY[model],
            budget=b,
            stratum="panel-weighted",
            n=len(rows),
            contrast="Dense − sparse",
            family="Matrix density interactions",
            **{m: endpoint(av[i], pooled_draws[:, i]) for i, m in enumerate(ENDPOINTS)},
        )
    )
    return report, tests, simple


def matrix_section(d, s):
    high, den = natural_weights(d)
    s.note(
        f"The frozen panel stratifies DocVQA on native Qwen4 N, including for InternVL3. Equal-task macro gives each "
        f"of four tasks ¼ weight and retains the panel mix within DocVQA. The natural-DocVQA estimate uses the "
        f"{high}/{den} high-N prompts in the seeded, unselected night DocVQA sample as an estimate of prompt prevalence. "
        "We show the reweighted DocVQA score alone, the equal-task macro with that prevalence, and the result keeping "
        "the observed panel task weights. The archive gives a question count for the validation split and a unique-image "
        "tail census. It does not give the total number of eligible unique images."
    )
    s.note(
        "The floor union counts K = min(N,256) or nominal_k < 256. Nominal K is the integer budget target before "
        "floor, snapping or grid rounding. Full and τ=0 have no budget target. The alternative union with the logged "
        "target_k is given separately, since that field can already include the floor or be null for threshold selection. "
        "The unattainable count uses the InternVL3 tile planner flag. Peak memory is the maximum successful first-token "
        "allocation. Preparation includes resize. Selector work can be inside preparation or ViT. The six components overlap."
    )
    totals = []
    conditional = []
    strata = []
    weighted = []
    main = []
    movements = []
    page_moves = []
    move_tests = []
    density = []
    density_tests = []
    band_tests = []
    full_tests = []
    for model in MODELS:
        m = DISPLAY[model]
        rows = d.cohort(PART[model], "matrix")
        full_ok = [r for r in rows if ok(r["cells"]["full"])]
        names = arms(rows)
        expected = {v for b in BUDGETS for v in roles(model, b).values()}
        check(expected == set(names), f"Budget arm coverage {model}")
        groups = group_rows(rows, lambda r: stratum(r["page"]))
        for name in names:
            budget = next((b for b in BUDGETS if name.endswith(f"_{b}")), None)
            tag = dict(model=m, budget=budget)
            totals.append(dict(**tag, **add_arm_ci(stats(rows, name), rows, ENDPOINTS)))
            weighted.append(
                dict(
                    **tag,
                    arm=name,
                    n=sum(ok(r["cells"][name]) for r in rows),
                    **reweight(rows, name, high / den),
                )
            )
            for g in STRATA:
                strata.append(
                    dict(**tag, stratum=g, **add_arm_ci(stats(groups[g], name), groups[g], ENDPOINTS))
                )
            if model == Q8:
                conditional.append(dict(**tag, **add_arm_ci(stats(full_ok, name), full_ok, ENDPOINTS)))
                if name != "full":
                    full_tests.append(
                        pair(
                            full_ok, name, "full", "Qwen8 full-completer comparisons", model=m, budget=budget
                        )
                    )
        for b in BUDGETS:
            rr = roles(model, b)
            check(
                all(
                    r["cells"][rr["clear"]]["kept_tokens"]
                    == r["cells"][rr["previt"]]["kept_tokens"]
                    == r["cells"][rr["adapt"]]["kept_tokens"]
                    for r in rows
                ),
                f"Matrix matched K {model}/{b}",
            )
            for label, terms in budget_terms(model, b).items():
                main.append(
                    infer(rows, terms, "Matrix primary", label, model=m, budget=b, comparison="level")
                )
                if b != 50:
                    base = budget_terms(model, 50)[label]
                    main.append(
                        infer(
                            rows,
                            terms + [(arm, -w) for arm, w in base],
                            "Matrix primary",
                            label,
                            model=m,
                            budget=b,
                            comparison=f"{b}% minus 50%",
                        )
                    )
            dr, tests, simple = density_analysis(rows, model, b)
            density.extend(dr)
            density_tests.extend(tests)
            band_tests.extend(simple)
        move, per_page = resize_movement(rows, model)
        movements.extend(move)
        page_moves.extend(per_page)
        for g, v in {"all": rows, **groups}.items():
            move_tests.append(
                pair(
                    v,
                    roles(model, 25)["adapt"],
                    roles(model, 50)["adapt"],
                    "Resize budget movement",
                    "25% − 50%",
                    model=m,
                    stratum=g,
                )
            )
    for model in MODELS:
        m = DISPLAY[model]
        r = [x for x in totals if x["model"] == m]
        s.table(
            model + "_matrix",
            m + " on the scheduled panel",
            r,
            ["budget", "arm", "scheduled", *PERF],
            views=[("component means", ["arm", *TIMINGS]), ("floor and tile counts", ["arm", *FLOORS])],
        )
    s.note(
        "Each unbudgeted full or τ=0 control appears once per model. Qwen8 full-arm summaries use successful requests. "
        "The following common-page table conditions every arm on the same full completers. OOMs have no score or E2E TTFT."
    )
    s.table(
        "qwen8_full_completers",
        "Qwen8 conditional on full completion",
        conditional,
        ["budget", "arm", *PERF],
        views=[("component means", ["arm", *TIMINGS]), ("floor counts", ["arm", *FLOORS])],
    )
    s.contrasts("qwen8_paired_full", "Qwen8 paired differences against full", full_tests, ["budget"])
    for model in MODELS:
        m = DISPLAY[model]
        s.table(
            model + "_strata",
            m + " within the five sampling strata",
            [r for r in strata if r["model"] == m],
            ["stratum", "arm", "scheduled", *PERF, "floor_binding", "unattainable_target"],
        )
    s.table(
        "weighted",
        "Alternative task and resolution weights",
        weighted,
        [
            "model",
            "arm",
            "n",
            "equal_task_macro",
            "natural_doc_only",
            "equal_task_natural_doc",
            "panel_task_mix_natural_doc",
        ],
        views=[
            (
                "mean E2E ms",
                [
                    "model",
                    "arm",
                    *[
                        k + "_e2e_ms"
                        for k in (
                            "equal_task_macro",
                            "natural_doc_only",
                            "equal_task_natural_doc",
                            "panel_task_mix_natural_doc",
                        )
                    ],
                ],
            )
        ],
    )
    s.note(
        "Weighted intervals in the JSON hold the estimated DocVQA prevalence fixed. "
        "Each stratum keeps its own pages, scores and clocks in the bootstrap."
    )
    s.table(
        "resize_25_vs_50",
        "What changed between adaptive resize at 50% and 25%",
        movements,
        [
            "model",
            "stratum",
            "n",
            "score50",
            "score25",
            "delta:exact",
            "contribution_to_panel:exact",
            "floor50",
            "floor25",
            "newly_floor_bound",
            "K_changed",
            "predictions_changed",
            "score_up",
            "score_down",
            "score_tied",
        ],
        views=[
            (
                "requested and realized movement",
                [
                    "model",
                    "stratum",
                    "n",
                    "request_changed",
                    "K_changed",
                    "left_floor",
                    "score_changed_at_same_K",
                    "e2e_delta_ms",
                ],
            )
        ],
    )
    s.table("resize_page_movements", "Per-page resize changes", page_moves)
    by_transition = group_rows(
        page_moves, lambda r: (r["model"], r["floor50"], r["floor25"], r["K50"] != r["K25"])
    )
    transitions = []
    for (model, f50, f25, k_changed), v in sorted(by_transition.items()):
        transitions.append(
            dict(
                model=model,
                floor50=f50,
                floor25=f25,
                K_changed=k_changed,
                n=len(v),
                score_up=sum(r["diff"] > 0 for r in v),
                score_down=sum(r["diff"] < 0 for r in v),
                net_score_sum=math.fsum(r["diff"] for r in v),
                score_delta=fmean(r["diff"] for r in v),
            )
        )
    s.table(
        "resize_floor_transitions",
        "Score changes by realized K and floor transition",
        transitions,
        [
            "model",
            "floor50",
            "floor25",
            "K_changed",
            "n",
            "score_up",
            "score_down",
            "net_score_sum",
            "score_delta",
        ],
    )
    for model in (Q4, Q8):
        m = DISPLAY[model]
        by_group = {r["stratum"]: r for r in movements if r["model"] == m}
        total = by_group["all"]
        contributions = ", ".join(f"{g} {100 * by_group[g]['contribution_to_panel']:+.3f}" for g in STRATA)
        s.note(
            f"{m} changes K on {total['K_changed']}/{total['n']} prompts. Floor binding increases from "
            f"{total['floor50']} to {total['floor25']}. The contributions to its {100 * total['delta']:+.3f} pp panel "
            f"change are {contributions} pp. All {by_group['TextVQA']['newly_floor_bound']} newly floor-bound "
            f"TextVQA prompts changed K."
        )
    s.contrasts(
        "resize_budget_contrasts", "Paired 25% minus 50% resize changes", move_tests, ["model", "stratum"]
    )
    s.note(
        "Density is the saved mean luminance range in 8×8 blocks of a 128×128 grayscale thumbnail. Each stratum "
        "uses its own median. Values equal to the median enter the sparse group. The interaction subtracts the sparse "
        "ClearExit-minus-resize difference from the dense difference, resampling pages separately within each group. "
        "The pooled interaction uses the frozen stratum frequencies."
    )
    s.table(
        "density_groups",
        "ClearExit minus resize in sparse and dense pages",
        density,
        [
            "model",
            "budget",
            "stratum",
            "median_density",
            "ties_at_median",
            "band",
            "n",
            "score_delta",
            "score_ci95",
            "e2e_delta_ms",
            "e2e_ci95",
        ],
    )
    s.contrasts(
        "density_interactions", "Density effect modification", density_tests, ["model", "budget", "stratum"]
    )
    s.contrasts(
        "density_simple_contrasts",
        "ClearExit minus adaptive resize within each density band",
        band_tests,
        ["model", "budget", "stratum", "band"],
    )
    s.contrasts(
        "primary_contrasts",
        "Paired method contrasts and changes relative to 50%",
        main,
        ["model", "budget", "comparison"],
    )
    return totals, movements, move_tests


def tail_section(d, s):
    panel = [r for r in d.cohort("p2", "matrix") if stratum(r["page"]) == STRATA[0]]
    extra = d.cohort("p2", "tail")
    names = arms(extra)
    check(all(stratum(r["page"]) == STRATA[0] for r in extra), "Extra tail stratum")
    armrows, tests = [], []
    adaptive = roles(Q4, 50)["adapt"]
    for label, v in (("panel", panel), ("extra", extra), ("pooled", panel + extra)):
        # Keep the fixed 48:22 sampling split in pooled-70 uncertainty estimates.
        panel_ids = {uid(r["page"]) for r in panel}
        samples = [
            dict(r, bootstrap_stratum="tail_panel" if uid(r["page"]) in panel_ids else "tail_extra")
            for r in v
        ]
        # Weighted empirical quantiles of paired, stratified samples on the observed order statistics.
        counts = np.zeros((DRAWS, len(v)), dtype=np.int16)
        for members, keys, frequencies in resampling_plan(samples, "page"):
            counts[:, [members[k][0] for k in keys]] = frequencies
        vals_by_arm = {}
        for name in names:
            out = add_arm_ci(stats(v, name), samples, ENDPOINTS)
            times = np.array([r["cells"][name][CLOCK] for r in v])
            order = np.argsort(times)
            cumul = counts[:, order].cumsum(axis=1)
            position = 0.95 * (len(v) - 1)
            lo, hi = math.floor(position), math.ceil(position)
            v0 = times[order][(cumul > lo).argmax(axis=1)]
            v1 = times[order][(cumul > hi).argmax(axis=1)]
            draws = v0 + (position - lo) * (v1 - v0)
            vals_by_arm[name] = draws
            armrows.append(dict(subset=label, **out, p95_e2e_ci95=interval(draws)))
        for name in names:
            if name == adaptive:
                continue
            test = pair(samples, name, adaptive, "High-N tail", subset=label)
            diff = np.quantile([r["cells"][name][CLOCK] for r in v], 0.95) - np.quantile(
                [r["cells"][adaptive][CLOCK] for r in v], 0.95
            )
            test["p95_e2e_ms"] = endpoint(diff, vals_by_arm[name] - vals_by_arm[adaptive])
            tests.append(test)
    s.note(
        "The tail comprises every eligible unseen high-N DocVQA image found after the frozen exclusions. "
        "The pooled bootstrap preserves panel and extra counts. The p95 contrast subtracts the two arm p95 values "
        "computed on the same resampled pages. Intervals describe sampling variability under this resampling scheme."
    )
    s.table(
        "tail_arms",
        "Qwen4 50% on panel, extra and pooled tail images",
        armrows,
        [
            "subset",
            "arm",
            "n",
            "score",
            "score_ci95",
            "mean_e2e_ttft_ms",
            "e2e_ttft_ms_ci95",
            "p95_e2e_ttft_ms",
            "p95_e2e_ci95",
        ],
    )
    s.contrasts(
        "paired_tail", "Tail contrasts against adaptive resize", tests, ["subset"], (*ENDPOINTS, "p95_e2e_ms")
    )
    return armrows


def factorial(d, s):
    rows = d.cohort("p2", "factorial")
    out, tests = [], []
    names = arms(rows)
    cells = {(f, snap): f"resize_floor{f}_snap{snap}" for f, snap in itertools.product((0, 1), repeat=2)}
    for low, high in ((257, 512), (513, 1024)):
        group = [r for r in rows if low <= r["page"]["native_qwen4_n"] <= high]
        tag = f"{low}–{high}"
        out.extend(dict(native_N=tag, **stats(group, a)) for a in names)
        for flag, label in ((0, "Floor"), (1, "Snap32")):
            for fixed in (0, 1):
                left = (1, fixed) if flag == 0 else (fixed, 1)
                right = (0, fixed) if flag == 0 else (fixed, 0)
                other = "snap" if flag == 0 else "floor"
                tests.append(
                    pair(
                        group,
                        cells[left],
                        cells[right],
                        "Floor × Snap32",
                        f"{label} on − off, {other}={fixed}",
                        native_N=tag,
                    )
                )
            terms = [(arm, (1 if key[flag] else -1) * 0.5) for key, arm in cells.items()]
            tests.append(infer(group, terms, "Floor × Snap32", f"{label} marginal main effect", native_N=tag))
        terms = [(cells[i, j], 1 if i == j else -1) for i, j in cells]
        tests.append(infer(group, terms, "Floor × Snap32", "Floor × Snap32 interaction", native_N=tag))
    check(sum(r["n"] for r in out) == len(rows) * 4, "Factorial bins do not exhaust the cohort")
    s.table("factorial_cells", "Qwen4 resize factorial at 50%", out, ["native_N", "arm", *PERF, "mean_kept"])
    s.contrasts(
        "factorial_effects", "Floor and Snap32 simple, marginal and interaction effects", tests, ["native_N"]
    )


def geo_replay(d, s):
    rows = d.cohort("p2", "geo_paired")
    pre, post = ("geoprune_" + where + "_merger_matched_50" for where in ("pre", "post"))
    matched = sum(
        r["cells"][pre]["kept_tokens"]
        == r["cells"][post]["kept_tokens"]
        == d.books["p2", "matrix"][uid(r["page"])]["cells"][roles(Q4, 50)["adapt"]]["kept_tokens"]
        for r in rows
    )
    check(matched == len(rows), "GeoPrune unequal realized K")
    s.table(
        "geo_arms",
        f"Pre- and post-merger GeoPrune on {matched} exact K matches",
        [stats(rows, a) for a in (pre, post)],
        ["arm", *PERF, "mean_selector_ms", "mean_kept"],
    )
    s.contrasts(
        "geo_effect",
        "Pre-merger minus post-merger at matched K",
        [pair(rows, pre, post, "GeoPrune location", metrics=(*ENDPOINTS, "selector_ms"))],
        [],
        (*ENDPOINTS, "selector_ms"),
    )
    out, tests = [], []
    for model in (Q4, Q8):
        part = PART[model]
        matrix = d.books[part, "matrix"]
        rows = d.cohort(part, "pixel_k_replay")
        for src in ("pixelprune_tau0", "pixelprune_tau_50"):
            joined = augment(rows, matrix, [src])
            names = [src, *sorted(a for a in arms(rows) if a.endswith("_at_" + src))]
            for name in names:
                errors = []
                for r in joined:
                    c, donor = r["cells"][name], r["cells"][src]
                    if name != src:
                        check(
                            c["target_source"] == src and c["requested_k"] == donor["kept_tokens"],
                            "Wrong replay K donor",
                        )
                    errors.append(c["kept_tokens"] - donor["kept_tokens"])
                out.append(
                    dict(
                        model=DISPLAY[model],
                        donor=src,
                        **stats(joined, name),
                        exact_realized_K=errors.count(0),
                        max_abs_K_error=max(map(abs, errors)),
                        mean_abs_K_error=fmean(map(abs, errors)),
                    )
                )
            for left, right in itertools.combinations(names, 2):
                tests.append(
                    pair(joined, left, right, "PixelPrune K replay", model=DISPLAY[model], donor=src)
                )
    s.note(
        "PixelPrune donor scores and clocks come from the same model’s matrix, joined on prompt, RGB hash and references. "
        "All replay requests used the donor’s realized K as their requested target. The resize grid can round that target. "
        "Exact realized K is counted separately."
    )
    s.table(
        "pixel_k_replay_arms",
        "PixelPrune and its two K replays on the same pages",
        out,
        [
            "model",
            "donor",
            "arm",
            *PERF,
            "mean_kept",
            "exact_realized_K",
            "max_abs_K_error",
            "mean_abs_K_error",
        ],
    )
    s.contrasts("pixel_k_replay_contrasts", "PixelPrune K replay contrasts", tests, ["model", "donor"])


def attribution(d, s):
    rows = d.cohort("p3", "attribution")
    modes = ("absent", "cached_L5", "recomputed")
    armmap = {
        (mode, g, a): f"residual_{mode}_sobel{g}_anchors{a}"
        for mode, g, a in itertools.product(modes, (0, 1), (0, 1))
    }
    check(set(arms(rows)) == set(armmap.values()), "Incomplete attribution grid")
    metrics = (*ENDPOINTS, "selector_ms")
    out = []
    for (mode, g, a), arm in armmap.items():
        calls = Counter(r["cells"][arm]["eigensolve_calls"] for r in rows)
        for r in rows:
            c = r["cells"][arm]
            check(
                (c["residual_mode"], int(c["sobel"]), int(c["anchors"])) == (mode, g, a),
                "Attribution label mismatch",
            )
            donor = d.books["p3", "matrix"][uid(r["page"])]["cells"][c["target_source"]]
            check(c["kept_tokens"] == donor["kept_tokens"], "Attribution K mismatch")
        expected = {"absent": 0, "cached_L5": 1, "recomputed": 2}[mode]
        out.append(
            dict(
                residual=mode,
                sobel=g,
                anchors=a,
                **add_arm_ci(stats(rows, arm), rows, metrics),
                eigensolve_histogram=dict(sorted(calls.items())),
                expected_calls=expected,
                pages_with_expected_calls=calls[expected],
            )
        )
    tests = []
    for low, high in itertools.combinations(modes, 2):
        terms = [
            (arm, (1 if mode == high else -1) / 4)
            for (mode, _, _), arm in armmap.items()
            if mode in (low, high)
        ]
        tests.append(infer(rows, terms, "Attribution main effects", f"{high} − {low}", metrics=metrics))
    for i, label in ((1, "Sobel"), (2, "Anchors")):
        terms = [(arm, (1 if key[i] else -1) / 6) for key, arm in armmap.items()]
        tests.append(infer(rows, terms, "Attribution main effects", label + " on − off", metrics=metrics))
    s.note(
        "Attribution effects average the other factors with equal weights on each page before bootstrapping. "
        "The solve histogram gives measured eigensolve calls per request and their page counts."
    )
    s.table(
        "attribution_cells",
        "InternVL3 residual, Sobel and anchor interventions",
        out,
        [
            "residual",
            "sobel",
            "anchors",
            "n",
            "score",
            "score_ci95",
            "mean_selector_ms",
            "selector_ms_ci95",
            "mean_e2e_ttft_ms",
            "e2e_ttft_ms_ci95",
            "eigensolve_histogram",
            "pages_with_expected_calls",
        ],
    )
    s.contrasts("attribution_effects", "Marginal attribution effects", tests, [], metrics)


def controllers(d, s):
    live_rows, rankings, tests, repeat_rows, stability = [], [], [], [], []
    for model in MODELS:
        part = PART[model]
        matrix = d.books[part, "matrix"]
        live = d.books[part, "controller"]
        repeats = d.cohort(part, "controller_repeats")
        for b in BUDGETS:
            r = roles(model, b)
            arm = f"controller_{b}"
            branches = {"full": "full", "resize": r["adapt"], "clearexit": r["clear"]}
            candidates = [r[k] for k in ("adapt", "fixed", "clear", "previt", "floor", "raw", "zero", "full")]
            joined = augment(list(live.values()), matrix, candidates)
            counts = Counter()
            for row in joined:
                l = row["cells"][arm]
                branch = l["chosen_branch"]
                fixed = row["cells"][branches[branch]]
                for field in ("execution_signature", "kept_tokens", "first_token_id", "prediction", "score"):
                    check(
                        l[field] == fixed[field],
                        f"Live controller differs from {branch} for {model}/{b}/{uid(row['page'])}/{field}",
                    )
                counts[branch] += 1
            info = stats(joined, arm)
            live_rows.append(
                dict(
                    model=DISPLAY[model],
                    budget=b,
                    **info,
                    branch_counts=dict(sorted(counts.items())),
                    shared=sum(bool(row["cells"][arm].get("reused_observation")) for row in joined),
                )
            )
            scored = {a: stats(joined, a) for a in candidates}
            eligible = [a for a in candidates if scored[a]["n"] == len(joined)]
            for scope, pool in (
                ("budget-specific policies", [a for a in eligible if a not in (r["full"], r["zero"])]),
                ("controller branches", [a for a in branches.values() if a in eligible]),
            ):
                for criterion, metric, choose in (
                    ("highest score", "score", max),
                    ("fastest mean E2E", "mean_e2e_ttft_ms", min),
                ):
                    best = choose(scored[a][metric] for a in pool)
                    for name in pool:
                        if scored[name][metric] == best:
                            rankings.append(
                                dict(
                                    model=DISPLAY[model],
                                    budget=b,
                                    candidate_set=scope,
                                    criterion=criterion,
                                    best_fixed=name,
                                    n=info["n"],
                                    fixed_score=scored[name]["score"],
                                    live_score=info["score"],
                                    score_delta=info["score"] - scored[name]["score"],
                                    fixed_e2e_ms=scored[name]["mean_e2e_ttft_ms"],
                                    live_e2e_ms=info["mean_e2e_ttft_ms"],
                                    e2e_delta_ms=info["mean_e2e_ttft_ms"] - scored[name]["mean_e2e_ttft_ms"],
                                )
                            )
            tests.extend(
                pair(joined, arm, a, "Live controller versus fixed", model=DISPLAY[model], budget=b)
                for a in candidates
            )
            pages = []
            for row in repeats:
                key = uid(row["page"])
                same_pages(row, live[key])
                cs = [row["cells"][f"{arm}_repeat{i}"] for i in (1, 2, 3)]
                check(
                    all(c["decode_limit"] == 1 and c["generated_tokens"] == 1 for c in cs),
                    "Invalid first-token repeat",
                )
                times = [c[CLOCK] for c in cs]
                first = [c["first_token_id"] for c in cs]
                base = live[key]["cells"][arm]
                pages.append(
                    dict(
                        model=DISPLAY[model],
                        budget=b,
                        page=key,
                        branch=base["chosen_branch"],
                        times_ms=times,
                        first_token_ids=first,
                        identical_first_token=len(set(first)) == 1,
                        all_match_live=all(t == base["first_token_id"] for t in first),
                        same_route=all(
                            c["chosen_branch"] == base["chosen_branch"]
                            and c["execution_signature"] == base["execution_signature"]
                            for c in cs
                        ),
                        cv_pct=float(100 * np.std(times, ddof=1) / fmean(times)),
                        span_ms=max(times) - min(times),
                    )
                )
            repeat_rows.extend(pages)
            cvs = [p["cv_pct"] for p in pages]
            spans = [p["span_ms"] for p in pages]
            stability.append(
                dict(
                    model=DISPLAY[model],
                    budget=b,
                    n=len(pages),
                    observations=sum(len(p["times_ms"]) for p in pages),
                    median_cv_pct=median(cvs),
                    p95_cv_pct=float(np.quantile(cvs, 0.95)),
                    max_cv_pct=max(cvs),
                    median_span_ms=median(spans),
                    p95_span_ms=float(np.quantile(spans, 0.95)),
                    max_span_ms=max(spans),
                    identical_first_token=sum(p["identical_first_token"] for p in pages),
                    all_match_live=sum(p["all_match_live"] for p in pages),
                    same_route=sum(p["same_route"] for p in pages),
                )
            )
    s.note(
        "The frozen controller dispatches live. Some matrix/controller pairs share one physical timing observation. "
        "Best fixed is selected on this panel, separately for score and mean E2E, among policies with complete coverage. "
        "Both the budget-specific policy set and the controller’s constant branches are shown. All candidate contrasts "
        "enter the Holm family, including comparisons on the full-completer subset. Rankings are descriptive."
    )
    s.table(
        "controllers",
        "Frozen controller observations",
        live_rows,
        ["model", "budget", *PERF, "branch_counts", "shared"],
    )
    s.table(
        "controller_best_fixed",
        "Observed best fixed policies",
        rankings,
        [
            "model",
            "budget",
            "candidate_set",
            "criterion",
            "best_fixed",
            "n",
            "live_score",
            "fixed_score",
            "score_delta",
            "live_e2e_ms",
            "fixed_e2e_ms",
            "e2e_delta_ms",
        ],
    )
    s.contrasts(
        "controller_contrasts", "Live controller versus each fixed policy", tests, ["model", "budget"]
    )
    s.note(
        "Each timing repeat executes one token and reuses the scored continuation for its branch. "
        "Within-page CV uses the sample standard deviation of three E2E clocks divided by their mean."
    )
    s.table(
        "repeat_stability",
        "Three-repeat timing and first-token agreement",
        stability,
        [
            "model",
            "budget",
            "n",
            "observations",
            "median_cv_pct",
            "p95_cv_pct",
            "max_cv_pct",
            "median_span_ms",
            "p95_span_ms",
            "max_span_ms",
            "identical_first_token",
            "all_match_live",
            "same_route",
        ],
    )
    s.table("repeat_pages", "Individual repeat clocks, dispersion and first tokens", repeat_rows)
    return stability


def legacy_join(d, datasets, sources):
    """Select each observation from one explicitly named stage, with prompt-identity checks."""
    base_run, base_stage, _ = sources[0]
    out = []
    for ds in datasets:
        for key, base in d.legacy[base_run, base_stage, ds].items():
            cells = {}
            for run, stage, names in sources:
                row = d.legacy[run, stage, ds][key]
                same_pages(base, row)
                for arm in names:
                    check(arm not in cells, f"Duplicate legacy policy {arm}")
                    cells[arm] = row["cells"][arm]
            out.append(dict(page=base["page"], cells=cells))
    return out


def legacy_table(s, key, title, rows, reference, sources):
    names = arms(rows)
    groups = group_rows(rows, lambda r: r["page"]["dataset"])
    measured = []
    tests = []
    dataset_tests = []
    paired_all = [r for r in rows if all(ok(c) for c in r["cells"].values())]
    for name in names:
        for subset, v in [
            ("scheduled", rows),
            *([("common full completers", paired_all)] if len(paired_all) < len(rows) else []),
        ]:
            common = [r for r in v if ok(r["cells"][name]) and ok(r["cells"]["full"])]
            speedup = math.fsum(r["cells"]["full"][MODEL_CLOCK] for r in common) / math.fsum(
                r["cells"][name][MODEL_CLOCK] for r in common
            )
            measured.append(
                dict(
                    subset=subset,
                    **stats(v, name),
                    paired_n_vs_full=len(common),
                    model_speedup_vs_full=speedup,
                    equal_task_score=fmean(
                        stats(group, name)["score"]
                        for group in group_rows(v, lambda r: r["page"]["dataset"]).values()
                    ),
                )
            )
        if name != reference:
            tests.append(
                pair(
                    rows,
                    reference,
                    name,
                    key + " discovery",
                    metrics=("score", MODEL_CLOCK),
                    unit="task_image",
                )
            )
            for ds, v in groups.items():
                dataset_tests.append(
                    pair(
                        v,
                        reference,
                        name,
                        key + " discovery by task",
                        dataset=ds,
                        metrics=("score", MODEL_CLOCK),
                        unit="task_image",
                    )
                )
    out = s.table(
        key,
        title,
        measured,
        [
            "subset",
            "arm",
            "scheduled",
            "n",
            "score",
            "equal_task_score",
            "mean_model_ttft_ms",
            "p95_model_ttft_ms",
            "paired_n_vs_full",
            "model_speedup_vs_full",
            "mean_vit_ms",
            "mean_llm_prefill_ms",
            "mean_retention",
        ],
    )
    s.data["tables"][key]["arm_sources"] = {
        arm: f"{RUN[run]}/{stage}" for run, stage, ns in sources for arm in ns
    }
    s.table(
        key + "_tasks",
        title + " by dataset",
        [dict(dataset=ds, **stats(v, name)) for ds, v in groups.items() for name in names],
        ["dataset", "arm", "scheduled", "n", "score", "mean_model_ttft_ms"],
    )
    s.contrasts(key + "_contrasts", title + " paired contrasts", tests, [], ("score", MODEL_CLOCK))
    s.contrasts(
        key + "_task_contrasts",
        title + " within-task contrasts",
        dataset_tests,
        ["dataset"],
        ("score", MODEL_CLOCK),
    )
    return out


def discovery(d, s):
    s.note(
        "Discovery results reuse seeded legacy prompts across night, add-on and litmus stages. Timing is pure model "
        "TTFT. Legacy PixelPrune used its own per-dataset calibration. All joins check source ID, RGB hash, prompt and "
        "reference answers. Legacy multiple-choice scores use the repository’s offline option parser on saved text. "
        "Other discovery scores retain the archived evaluator. Bootstrap draws resample images within dataset."
    )
    changed = [dict(run=r, dataset=ds, changed_cells=n) for (r, ds), n in sorted(d.regraded.items())]
    s.table(
        "historical_score_checks",
        "Archived score differences under offline rescoring",
        changed,
        ["run", "dataset", "changed_cells"],
    )
    four = ("OCRBench", "DocVQA", "ChartQA", "TextVQA")
    six = (*four, "MMBench", "CV-Bench-Count")
    old = ("OCRBench", "DocVQA", "ChartQA", "MMBench")
    coverage = []
    for model in MODELS:
        dslist = four if model == Q4 else old
        vintage = [r for ds in dslist for r in d.legacy["night", model, ds].values()]
        for name in ("divprune_50", "geoprune_50", "dart_50"):
            observed = [r["cells"][name] for r in vintage if name in r["cells"]]
            coverage.append(
                dict(
                    model=DISPLAY[model],
                    arm=name,
                    eligible=len(vintage),
                    scheduled=len(observed),
                    n=sum(map(ok, observed)),
                    status="measured" if observed else "absent from configuration and shards",
                )
            )
    s.table(
        "post_vit_coverage",
        "Legacy Post-ViT arm coverage",
        coverage,
        ["model", "arm", "eligible", "scheduled", "n", "status"],
    )
    main = (
        "full",
        "divprune_50",
        "geoprune_50",
        "dart_50",
        "previt_grad_50",
        "clearexit_eq_50",
        "clearexit_L5_eq_50",
        "clearexit_adapt_50",
    )
    fair = ("clearexit_L5_adapt_50", "previt_grad_adapt_50", "divprune_adapt_50", "geoprune_adapt_50")
    lit = (
        "uniform_grid_50",
        "random_early_50",
        "naive_resize_50",
        "naive_resize_adapt_50",
        "pixelprune_tau_50",
        "pixelprune_tau0",
    )
    sources = [("night", Q4, main), ("addon", "qwen3_4b_plateau_fair", fair), ("litmus", Q4, lit)]
    legacy_table(
        s,
        "qwen4_four",
        "Qwen4 four-task discovery",
        legacy_join(d, four, sources),
        "clearexit_L5_adapt_50",
        sources,
    )
    sources = [("night", Q4, ("full", "clearexit_adapt_50")), ("addon", "qwen3_4b_plateau_fair", fair)]
    rows = legacy_join(d, six, sources)
    k_match = sum(
        len({r["cells"][a]["kept_tokens"] for a in (*fair, "clearexit_adapt_50")}) == 1 for r in rows
    )
    s.note(
        f"The six-task equal-floor comparison includes MMBench and CV-Bench-Count. All five adaptive policies "
        f"realize the same final K on {k_match}/{len(rows)} prompts. Full supplies the native reference."
    )
    legacy_table(
        s, "qwen4_six", "Qwen4 six-task equal-floor discovery", rows, "clearexit_L5_adapt_50", sources
    )
    for model in (Q8, IV):
        available = d.config["night", model]["methods"]
        sources = [("night", model, tuple(a["name"] for a in available))]
        if model == Q8:
            sources.append(
                (
                    "addon",
                    "qwen3_8b_adapt",
                    tuple(a["name"] for a in d.config["addon", "qwen3_8b_adapt"]["methods"]),
                )
            )
        else:
            if "dart_50" not in sources[0][2]:
                s.note(
                    "InternVL3’s frozen legacy configuration omits DART. Its archive contains DivPrune, GeoPrune, "
                    "PreViT, ClearExit variants and full. DART coverage on this cohort is zero."
                )
        legacy_table(
            s,
            model + "_legacy",
            DISPLAY[model] + " four-task discovery",
            legacy_join(d, old, sources),
            "clearexit_eq_50",
            sources,
        )
    stage = "qwen3_4b_sensitivity"
    config = d.config["addon", stage]["methods"]
    floor_methods = {x["min_tokens"]: x["name"] for x in config if x["name"].startswith("sens_floor_")}
    baseline = next(x for x in d.config["night", Q4]["methods"] if x["name"] == "clearexit_adapt_50")

    def signature(x):
        # Night predates serialization of these two existing scorer defaults.
        policy = {"anchor_ratio": 0.1, "grad_weight": 1.0, **x}
        return {k: v for k, v in policy.items() if k not in ("name", "min_tokens")}

    check(
        all(signature(x) == signature(baseline) for x in config if x["name"] in floor_methods.values()),
        "ChartQA 256 baseline uses a different intervention",
    )
    floor_methods[baseline["min_tokens"]] = baseline["name"]
    sources = [
        ("addon", stage, tuple(m for m in floor_methods.values() if m != baseline["name"])),
        ("night", Q4, (baseline["name"],)),
    ]
    rows = legacy_join(d, ("ChartQA",), sources)
    out = [dict(floor=f, **stats(rows, a)) for f, a in sorted(floor_methods.items())]
    s.table(
        "chartqa_floor",
        "ChartQA floor sensitivity on the identical prompt prefix",
        out,
        [
            "floor",
            "arm",
            "n",
            "correct",
            "score",
            "mean_model_ttft_ms",
            "p95_model_ttft_ms",
            "mean_kept",
            "mean_retention",
        ],
    )
    s.note(
        "Floor 256 uses the matching night ClearExit adaptive arm restricted to the add-on 100-prompt manifest. "
        "The other floors come from the add-on sensitivity stage. The scorer, exit schedule and snap settings match."
    )
    tests = [
        pair(
            rows,
            m,
            baseline["name"],
            "ChartQA floor discovery",
            f"Floor {f} − floor 256",
            unit="task_image",
            metrics=("score", MODEL_CLOCK),
        )
        for f, m in sorted(floor_methods.items())
        if m != baseline["name"]
    ]
    s.contrasts(
        "chartqa_floor_contrasts",
        "Paired floor sensitivity relative to 256",
        tests,
        [],
        ("score", MODEL_CLOCK),
    )


TITLES = {
    "audit": "Run and provenance audit",
    "roofline": "Roofline prefill knees",
    "glyph": "Independent glyph-mask layer trajectories",
    "calibration": "Official PixelPrune calibration and selector timing",
    "ocrbench": "Official 1,000-prompt OCRBench confirmation",
    "matrix": "Unseen three-model, three-budget panel",
    "tail": "Complete unseen high-resolution DocVQA tail",
    "diagnostics": "Controlled diagnostics, attribution and live controller",
    "discovery": "Legacy discovery cohorts",
}


def summarize(tallies, knees, trajectories, ocr, tests, mech, movements, movetests, tail, failures):
    shield = next(r for r in tallies if r["run"] == RUN["shield"])
    knee_data = ", ".join(f"{v['model']} B={v['B']} at {v['K_knee']}/{v['last_plateau_K']}" for v in knees)
    by_arm = {r["arm"]: r for r in ocr}
    raw = "pixelprune_tau_50"
    pix = "pixelprune_adapt_50"
    resize = "naive_resize_adapt_50"

    def delta(r):
        x = r["score"]
        return f"{100 * x['delta']:+.2f} pp [95% CI {100 * x['ci95'][0]:+.2f}, {100 * x['ci95'][1]:+.2f}]"

    under = next(r for r in mech if r["stratum"] == "N>256, raw K<256" and r["contrast"] == f"{pix} − {raw}")
    primary = next(r for r in tests if r["contrast"] == f"{pix} − {raw}")
    bypass = next(r for r in mech if r["stratum"] == "N≤256" and r["contrast"] == f"{pix} − {raw}")
    moves = []
    movement_counts = defaultdict(list)
    for model in (Q4, Q8, IV):
        name = DISPLAY[model]
        m = next(r for r in movements if r["model"] == name and r["stratum"] == "all")
        test = next(r for r in movetests if r["model"] == name and r["stratum"] == "all")
        moves.append(f"{name} moves from {m['score50']:.4f} to {m['score25']:.4f} ({delta(test)})")
        if model in (Q4, Q8):
            movement_counts[m["K_changed"], m["floor50"], m["floor25"]].append(name)
    for (changed, f50, f25), names in movement_counts.items():
        moves.append(
            f"For {' and '.join(names)}, realized K changes on {changed} pages and floor binding rises from {f50} to {f25}"
        )
    endpoints = [r for r in trajectories if r["layer"] in ("final_merger", "final_projector")]
    glyph = ", ".join(f"{r['model']} {r['patch_r1']['mean']:.3f}" for r in endpoints)
    p95 = next(r for r in tail if r["subset"] == "pooled" and r["arm"] == pix)
    oom_groups = group_rows(
        [f for f in failures if f["run"] == "shield" and f["oom"]],
        lambda f: (f["stage"], f["cohort"], f["arm"], f["dataset"]),
    )
    oom_details = " ".join(
        f"{len(group)} {ds} requests ran out of memory in {part}/{cohort}/{arm}, at native N "
        f"{min(f['native_N'] for f in group):,}–{max(f['native_N'] for f in group):,}."
        for (part, cohort, arm, ds), group in oom_groups.items()
    )
    q4_l5 = next(r for r in trajectories if r["model"] == DISPLAY[Q4] and r["layer"] == "block_5")
    return [
        f"Shield reconciles {shield['scheduled']:,} scheduled cells, {shield['attempted']:,} live attempts, "
        f"{shield['shared']:,} shared observations and {shield['unexpected_errors']} unexpected errors. {oom_details}",
        f"On official OCRBench ({by_arm['full']['n']:,} prompts), correct counts are full {by_arm['full']['correct']}, adaptive resize "
        f"{by_arm[resize]['correct']}, adaptive PixelPrune {by_arm[pix]['correct']}, raw PixelPrune {by_arm[raw]['correct']}. "
        f"Adaptive minus raw PixelPrune is {delta(primary)}, Holm p={primary['score']['p_holm']:.6g}. "
        f"The native-bypass stratum accounts for {bypass['score']['mcnemar']['left_only'] - bypass['score']['mcnemar']['right_only']} "
        f"net additional correct answers. On {under['n']} above-floor, underfilled prompts the difference is {delta(under)} "
        f"and {under[CLOCK]['delta']:+.2f} ms.",
        "At 25% versus 50% adaptive resize, " + ". ".join(moves) + ".",
        "The first 5% crossing and last plateau K are " + knee_data + ".",
        f"All {q4_l5['n']} reference RGB hashes match. Final-output patch-first rank-1 AUROC is "
        + glyph
        + f". At Qwen4 block 5, raw AUROC is {q4_l5['patch_r0']['mean']:.3f} patch-first and "
        f"{q4_l5['group_r0']['mean']:.3f} group-mean-first. Qwen4 effective rank and the two 8B rank-2/4 "
        "trajectories were not logged.",
        f"On all {p95['n']} unseen high-N DocVQA pages, adaptive PixelPrune p95 E2E is {p95['p95_e2e_ttft_ms']:.2f} ms.",
    ]


def atomic_outputs(root, payloads):
    # Prepare and validate both serializations before replacing either report.
    temps = {}
    try:
        for name, data in payloads.items():
            with tempfile.NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as stream:
                temps[name] = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        for name, path in temps.items():
            os.replace(path, root / name)
    finally:
        for path in temps.values():
            path.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT / "results/overnight",
        help="directory containing the four frozen runs",
    )
    ap.add_argument(
        "-o", "--executive-summary", action="store_true", help="also print the executive summary to stdout"
    )
    args = ap.parse_args()
    d = Archive(args.root.resolve()).load()
    verified = verify_cohorts(d)
    sections = {k: Section(v) for k, v in TITLES.items()}
    tallies = audit(d, sections["audit"])
    knees = rooflines(d, sections["roofline"])
    ref, traj = glyphs(d, sections["glyph"])
    calibration(d, sections["calibration"])
    ocr, tests, mech = ocrbench(d, sections["ocrbench"])
    _, movements, movetests = matrix_section(d, sections["matrix"])
    tail = tail_section(d, sections["tail"])
    diagnostics = sections["diagnostics"]
    factorial(d, diagnostics)
    geo_replay(d, diagnostics)
    attribution(d, diagnostics)
    controllers(d, diagnostics)
    discovery(d, sections["discovery"])
    # Names below are relative to the input root and index the file-level SHA-256 map.
    sources = {
        "audit": [
            "*/status.json",
            "*/**/manifest.json",
            "*/**/predictions_*.json",
            "*/**/configuration.json",
            "*/environment.json",
            "*/run_configuration.json",
            "*/**/stage.json",
            "*/models/*/parity.json",
            "*/shield_status.json",
            "*/panels/*.json",
        ],
        "roofline": [RUN["litmus"] + "/roofline/*", RUN["shield"] + "/p[34]/roofline_*.json"],
        "glyph": [RUN["shield"] + "/p0/glyph_layers.json", RUN["night"] + "/*/audit.json"],
        "calibration": [
            RUN["shield"] + "/calibration/*/*.json",
            RUN["shield"] + "/p0/selector_timing.json",
            RUN["shield"] + "/panels/cal_64.json",
            RUN["shield"] + "/panels/legacy_32.json",
        ],
        "ocrbench": [
            RUN["shield"] + "/p1/ocrbench/predictions_*.json",
            RUN["shield"] + "/panels/ocrbench_1000.json",
        ],
        "matrix": [
            RUN["shield"] + "/p[234]/matrix/predictions_*.json",
            RUN["shield"] + "/panels/panel_160.json",
            RUN["night"] + "/" + Q4 + "/DocVQA/predictions_*.json",
        ],
        "tail": [
            RUN["shield"] + "/p2/matrix/predictions_*.json",
            RUN["shield"] + "/p2/tail/predictions_*.json",
            RUN["shield"] + "/panels/index.json",
        ],
        "diagnostics": [RUN["shield"] + "/p[234]/*/predictions_*.json", RUN["shield"] + "/panels/*.json"],
        "discovery": [RUN[r] + "/*/*/predictions_*.json" for r in ("night", "addon", "litmus")],
    }
    for key, patterns in sources.items():
        sections[key].data["source_patterns"] = patterns
    families = holm([row for s in sections.values() for row in s.tests])
    density_results = sections["matrix"].data["tables"]["density_interactions"]["rows"]
    density_hits = sum(r["score"]["p_holm"] < 0.05 for r in density_results)
    sections["matrix"].note(
        f"Across the {len(density_results)} density-by-method score interactions, {density_hits} "
        "pass the 0.05 Holm threshold. The group estimates and their signed intervals are reported above."
    )
    summary = summarize(tallies, knees, traj, ocr, tests, mech, movements, movetests, tail, d.failures)
    methods = [
        "Scores and score differences are on a 0–1 scale. The executive summary converts differences to percentage points. "
        "Times are milliseconds. Descriptive mean and p95 use successful observations. P95 and CI quantiles use linear interpolation.",
        "Pointwise two-sided 95% percentile intervals use 10,000 paired draws with replacement. The same resampled units feed "
        "all arms of a contrast. Official OCRBench resamples image clusters and retains their questions. The matrix preserves "
        "sample size in all five page strata. Other diagnostics preserve represented strata. Discovery resamples RGB images within task.",
        "Two-sided exact McNemar tests condition on discordant prompts for binary two-arm score comparisons. The JSON includes "
        "the exact rational p-value. Fractional scores, factorial interactions and latency use a two-sided, null-centered bootstrap "
        "test with the plus-one correction. The smallest Monte Carlo p is 1/10001. Zero discordances give McNemar p=1. "
        "The JSON also gives Holm-adjusted bootstrap p-values for the same families and endpoints.",
        "Holm adjustment is step-down over all tests in each named family, separately for each endpoint. The OCRBench primary family "
        "contains all requested contrasts. Matrix primary pools models, budgets and both interaction contrasts. Confidence intervals "
        "are pointwise. The 10,000-draw intervals are Monte Carlo estimates. The tables print their computed endpoints at full precision.",
        "E2E TTFT measures decoded RGB input through synchronized first-token logits. Model TTFT excludes CPU preparation. "
        "Repeat scores and shared observations have their saved provenance. Full-arm OOMs contribute to coverage and failure counts.",
    ]
    high, den = natural_weights(d)
    document = dict(
        schema="clearexit.master-paper-tables.v1",
        executive_summary=summary,
        methods=methods,
        bootstrap=dict(
            draws=DRAWS,
            seed=SEED,
            quantiles=[0.025, 0.975],
            generator="NumPy PCG64",
            page_stream="Seed 42, manifest order, strata in order of first appearance",
            cluster_stream="SHA-256 of canonical JSON [seed, stratum, sorted cluster IDs] for image clusters and density bands",
            glyph_stream="Logged seed and ordered page seeds",
            numpy_version=np.__version__,
        ),
        families=families,
        provenance=dict(
            runs=RUN,
            environments=d.env,
            wrapper_status=d.status,
            shield_status=d.parts,
            discovery_stage_status={f"{r}/{st}": status for (r, st), status in d.stage_status.items()},
            verifier_sha256=sha(Path(__file__).read_bytes()),
            scorer_sha256={
                name: sha((ROOT / "exp_v2" / name).read_bytes())
                for name in ("analyze_results.py", "datasets_eval.py")
            },
            dataset_sources=d.sources,
            panel_digests=d.index,
            verified_populations=verified,
            glyph_reference_sha256=ref,
            natural_docvqa_weight=dict(high=high, denominator=den, estimate=high / den),
            input_sha256=dict(sorted(d.hashes.items())),
        ),
        sections={k: v.data for k, v in sections.items()},
    )
    lines = [
        "# ClearExit master paper tables",
        "",
        "## Executive summary",
        "",
        *["- " + v for v in summary],
        "",
        "## Reading the tables",
        "",
        *["- " + v for v in methods],
        "",
        "## Contents",
        "",
    ]
    for i, (k, title) in enumerate(TITLES.items(), 1):
        lines.append(f"{i}. [{title}](#{k})")
    for i, (key, section) in enumerate(sections.items(), 1):
        lines.extend(
            ["", f'<a id="{key}"></a>', "", f"## {i}. {section.data['title']}", "", *section.render()]
        )
    lines += [
        "## Multiplicity families",
        "",
        "| Family | Endpoint | Tests |",
        "| --- | --- | --- |",
        *[f"| {v['family']} | {v['endpoint']} | {v['tests']} |" for v in families],
        "",
    ]
    paths = ("master_paper_tables.json", "master_paper_tables.md")
    serialized = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_outputs(d.root, {paths[0]: serialized, paths[1]: "\n".join(lines)})
    if args.executive_summary:
        print("\n".join("- " + v for v in summary))
        print(f"Verifier {Path(__file__).resolve()}")
    print("\n".join(str(d.root / name) for name in paths))


if __name__ == "__main__":
    main()
