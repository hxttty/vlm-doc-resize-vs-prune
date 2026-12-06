#!/usr/bin/env python3
"""Rebuild the rebuttal audit from frozen JSON, using CPU statistics only.

Run from any directory. The two output paths are fixed. All calculations and
checks finish in memory before writing, including when either file already exists.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from exp_v2 import build_paper_stats as paper
from exp_v2.datasets_eval import normalize_vqa

OUT = ROOT / "results/overnight"
MD = OUT / "rebuttal_offline_stats.md"
JSON = OUT / "rebuttal_offline_stats.json"
E2E = paper.CLOCK
RAW, SEL, CF = E2E, "subtracted_selector_ms", "e2e_no_selector_ms"
STATS = ("mean", "median", "p95")
FLOORS = (0, 64, 96, 128, 256)
DATASETS = ("DocVQA", "ChartQA", "OCRBench", "TextVQA")
ALPHAS = {"uncorrected": .05, "six_worst_step": .05 / 6, "seventy_five_worst_step": .05 / 75}
check = paper.check


def close(observed, expected, label):
    check(np.allclose(observed, expected, rtol=1e-11, atol=1e-10), f"{label}: {observed} != {expected}")


def interval(point, draws):
    return {"estimate": float(point), "ci95": paper.interval(draws)}


def vector(rows, arm, field):
    return np.asarray([r["cells"][arm][field] for r in rows], dtype=float)


def complete(rows, *arms):
    return [r for r in rows if all(paper.ok(r["cells"][arm]) for arm in arms)]


def archived(master, section, table):
    return master["sections"][section]["tables"][table]["rows"]


def means(rows, values, unit="page"):
    """Shared draws for all columns. Outputs use the same units as the inputs."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    draws = paper.bootstrap(rows, values, unit)
    return [interval(v.mean(), d) for v, d in zip(values.T, draws.T, strict=True)]


class EmpiricalDraws:
    """Manifest-ordered paired weights, including all questions in a sampled OCR image.

    The median/p95 is the linear sample quantile of the actual resample (variable
    prompt count for OCRBench). The two arm quantiles in a contrast use the same
    pages. Never take a quantile of an array of bootstrap means.
    """

    def __init__(self, rows, unit="page"):
        self.weights = np.zeros((paper.DRAWS, len(rows)), dtype=np.int16)
        for members, keys, counts in paper.resampling_plan(rows, unit):
            for j, key in enumerate(keys):
                self.weights[:, members[key]] = counts[:, j, None]
        self.sizes = self.weights.sum(axis=1)
        check(self.sizes.min() > 0, "Empty bootstrap replicate")
        if unit == "page":
            check(np.all(self.sizes == len(rows)), "Page bootstrap changed sample size")
        # Check row/cluster assignment and the variable denominator against the paper implementation.
        probe = np.arange(len(rows), dtype=float)[:, None]
        close(self.weights @ probe / self.sizes[:, None], paper.bootstrap(rows, probe, unit), "draw plan")

    def distribution(self, values):
        values = np.asarray(values, dtype=float)
        check(len(values) == self.weights.shape[1] and np.isfinite(values).all(), "Bad empirical sample")
        observed = np.array([values.mean(), *np.quantile(values, [.5, .95])])
        if values.min() == values.max():
            return observed, np.broadcast_to(observed, (paper.DRAWS, 3))
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        draws = np.empty((paper.DRAWS, 3))
        draws[:, 0] = (self.weights @ values) / self.sizes
        for begin in range(0, paper.DRAWS, 256):
            sl = slice(begin, begin + 256)
            cumulative = self.weights[sl][:, order].cumsum(axis=1, dtype=np.int32)
            for col, q in ((1, .5), (2, .95)):
                h = (self.sizes[sl] - 1) * q
                lo = np.floor(h).astype(int)
                hi = np.ceil(h).astype(int)
                left = sorted_values[(cumulative > lo[:, None]).argmax(axis=1)]
                right = sorted_values[(cumulative > hi[:, None]).argmax(axis=1)]
                draws[sl, col] = left + (h - lo) * (right - left)
        # Independently materialize several draws, including the shortest/longest
        # image-cluster draws, to verify multiplicities and empirical interpolation.
        for i in {0, paper.DRAWS // 2, paper.DRAWS - 1, self.sizes.argmin(), self.sizes.argmax()}:
            sample = np.repeat(values, self.weights[i])
            close(draws[i], [sample.mean(), *np.quantile(sample, [.5, .95])], "materialized bootstrap draw")
        return observed, draws


def describe(profile):
    points, draws = profile
    return {k: interval(p, col) for k, p, col in zip(STATS, points, draws.T, strict=True)}


def difference(left, right):
    return describe((left[0] - right[0], left[1] - right[1]))


TIMERS = {
    E2E: "Synchronized host perf_counter from a decoded PIL image through the first synchronized greedy token. Image loading/decoding and continuation generation are outside.",
    "preprocess_ms": "Same host start to the synchronized prepared boundary. Includes policy/grid planning, resize/tiling, processor, transfers, any input selection and setup.",
    "resize_ms": "Host subinterval of preparation. Qwen logs the explicit PIL resize or timed native processor resize calls. InternVL sums native processor resizes, which can also be inside tile construction.",
    "input_selector_ms": "PixelPrune ext_ms is a synchronized host interval after preparing the input batch, inside preparation. Includes input conversion, official CPU mask, restoration, mask hashing, transfer/hook setup and final synchronization where applicable. Zero on native bypass.",
    "selector_ms": "input_selector_ms plus the SelectionTimer intervals for Selection.choose/post_indices inside the model vision phase. The archive used CUDA events for that observer. Calls on a no-op path can have positive elapsed time.",
    "vit_ms": "CUDA vision_start to vision_end. Native hooks span the vision tower through its output/projector. Manual paths enclose pruned_features or native_features and any timed in-model selection.",
    "llm_prefill_ms": "CUDA llm_start to first, including the first greedy-token argmax. Inter-phase prompt compaction and setup can lie outside this interval.",
    "model_ttft_ms": "CUDA start to first within run_prepared. Contains the ViT and LLM phase timers plus inter-phase work.",
    "model_wall_to_first_ms": "Synchronized host duration from prepared to the first-token callback. With preprocess_ms it partitions e2e_ttft_ms at the same host timestamp.",
}
TIMING_ASSUMPTION = (
    "The frozen-work counterfactual removes the logged selector interval exactly once. "
    "It credits the entire in-model CUDA-event duration as recoverable host time, holds masks, K, layout "
    "and other work fixed, and retains the cost of untimed gathers and setup. The resulting lower bound "
    "describes that counterfactual. Only the original end-to-end times were measured."
)


def timed_cell(arm, c):
    """Enforce containment using like clocks first, then check empirical cross-clock margins.

    ext is part of prep. obs is part of ViT. ext and obs are temporally disjoint.
    selector_ms already contains both. In particular the all-retained InternVL
    tile mask can reach a timed no-op Selection.choose inside the vision path.
    """
    e, prep, resize, total, ext, vit, llm, model, wall = (
        c[k] for k in (E2E, "preprocess_ms", "resize_ms", "selector_ms", "input_selector_ms",
                       "vit_ms", "llm_prefill_ms", "model_ttft_ms", "model_wall_to_first_ms")
    )
    obs = total - ext
    cf = e - total
    check(abs(e - prep - wall) < 1e-6, "Host clock partition")
    check(0 <= resize <= prep and 0 <= ext <= prep and 0 <= obs <= vit, "Selector/resize containment")
    check(resize + ext <= prep + 1e-6, "Host resize and subsequent external selector exceed preparation")
    check(model + 1e-5 >= vit + llm, "CUDA phase containment")
    if arm == "full" or "resize" in arm:
        check(total == ext == 0, f"Nonzero selector in {arm}")
    elif arm.startswith("pixelprune"):
        if c.get("bypass_native_full"):
            check(total == ext == 0 and c["kept_tokens"] == c["original_tokens"], "Pixel native bypass")
        else:
            check(c["selector_device"] == "cpu" and ext > 0, "Pixel input selector")
        if obs > 0:
            check(arm == "pixelprune_tile_tau0" and c["kept_tokens"] == c["original_tokens"],
                  "Unexpected PixelPrune observer interval")
    else:
        check(ext == 0, f"Unexpected input selector in {arm}")
    phase_sum = prep + vit + llm
    adjusted_sum = (prep - ext) + (vit - obs) + llm
    # These final two cross-clock margins are empirical checks specific to this archive.
    check(cf > 0 and wall + 1e-5 >= model and cf + 1e-5 >= adjusted_sum, "Counterfactual clock bounds")
    return (e, total, cf, ext, obs, phase_sum, adjusted_sum, wall - model, e - prep - wall)


def clock_checks(samples):
    e, total, cf, ext, obs, raw_phases, adj_phases, wall_gap, wall_error = samples.T
    return dict(
        n=len(cf), min_e2e_no_selector_ms=float(cf.min()), mean_input_selector_ms=float(ext.mean()),
        mean_model_observer_ms=float(obs.mean()), max_model_observer_ms=float(obs.max()),
        n_input_positive=int((ext > 0).sum()), n_observer_positive=int((obs > 0).sum()),
        n_both_positive=int(((ext > 0) & (obs > 0)).sum()),
        mean_preprocess_plus_vit_plus_llm_ms=float(raw_phases.mean()),
        mean_adjusted_phase_sum_ms=float(adj_phases.mean()),
        n_cf_below_unadjusted_phase_sum=int((cf < raw_phases).sum()),
        min_cf_minus_unadjusted_phases_ms=float((cf - raw_phases).min()),
        min_cf_minus_adjusted_phases_ms=float((cf - adj_phases).min()),
        n_cf_below_adjusted_phase_sum=int((cf < adj_phases - 1e-5).sum()),
        min_host_model_wall_minus_cuda_model_ms=float(wall_gap.min()),
        max_abs_host_partition_error_ms=float(abs(wall_error).max()),
    )


def timing_cohort(rows, names, refs, unit="page"):
    """Compare each arm with the reference on exactly the same successful pages."""
    output, groups = {}, defaultdict(list)
    for arm in names:
        subset = tuple(i for i, r in enumerate(rows) if paper.ok(r["cells"][arm]))
        groups[subset].append(arm)
    for subset, reporting in groups.items():
        selected = [rows[i] for i in subset]
        plan = EmpiricalDraws(selected, unit)
        cache = {}

        def profile(arm):
            if arm not in cache:
                check(len(complete(selected, arm)) == len(selected), "Missing reference observation")
                values = np.array([timed_cell(arm, r["cells"][arm]) for r in selected])
                profiles = {RAW: plan.distribution(values[:, 0]), SEL: plan.distribution(values[:, 1])}
                profiles[CF] = profiles[RAW] if not values[:, 1].any() else plan.distribution(values[:, 2])
                cache[arm] = (values, profiles)
            return cache[arm]

        for arm in reporting:
            values, prof = profile(arm)
            item = dict(scheduled=len(rows), n=len(selected), images=len({r["page"]["image_sha256"] for r in selected}),
                        **{k: describe(v) for k, v in prof.items()}, checks=clock_checks(values), vs_resize={})
            for ref in refs[arm]:
                ref_values, base = profile(ref)
                deltas = {k: difference(prof[k], base[k]) for k in (RAW, CF)}
                # Distribution of within-page savings is a different tail estimand.
                within = {}
                for k, col in ((RAW, 0), (CF, 2)):
                    within[k] = describe(plan.distribution(values[:, col] - ref_values[:, col]))
                    close(deltas[k]["mean"]["estimate"], within[k]["mean"]["estimate"], "paired mean")
                item["vs_resize"][ref] = dict(n=len(selected), difference_of_statistics_ms=deltas,
                                               within_page_difference_ms=within)
            output[arm] = item
    return {arm: output[arm] for arm in names}


def panel_names(model):
    names = ["full", paper.roles(model, 50)["zero"]]
    for b in paper.BUDGETS:
        r = paper.roles(model, b)
        names.extend(r[k] for k in ("adapt", "fixed", "floor", "raw", "clear", "previt"))
    return names


def references(model, names, budgets):
    result = {}
    for name in names:
        bs = [b for b in budgets if name.endswith(f"_{b}")] or budgets
        result[name] = [paper.roles(model, b)["adapt"] for b in bs]
    return result


def arm_summary(rows, name, plan):
    """rows are common successful pages and plan has their frozen order."""
    score, kept, retention = means(rows, np.column_stack([vector(rows, name, k)
                                                          for k in ("score", "kept_tokens", "kept_ratio")]))
    return dict(n=len(rows), mean_score=score, e2e_ttft_ms=describe(plan.distribution(vector(rows, name, E2E))),
                mean_kept_tokens=kept, mean_retention_ratio=retention)


def paired_means(rows, left, right):
    result = paper.pair(rows, left, right, "offline pointwise")
    return {m: result[m] for m in ("score", E2E)}


def anchor(matrices, master):
    original = [r for r in matrices[paper.Q4] if r["page"]["dataset"] == "DocVQA"
                and r["cells"]["full"]["original_tokens"] > 4096]
    keys = [paper.uid(r["page"]) for r in original]
    check(len(keys) == len(set(keys)) == 48, "Original high-N cohort changed")
    out = {}
    for model in paper.MODELS:
        part = paper.PART[model]
        book = {paper.uid(r["page"]): r for r in matrices[model]}
        rows = [book[k] for k in keys]
        for a, b in zip(original, rows, strict=True):
            paper.same_pages(a, b)
        valid = complete(rows, "full")
        check(len(valid) == (39 if model == paper.Q8 else 48), f"High-N full completion {part}")
        plans = {48: EmpiricalDraws(rows)}
        if len(valid) < 48:
            plans[len(valid)] = EmpiricalDraws(valid)
        names = ["full", *[paper.roles(model, b)[role] for role in ("adapt", "floor", "clear") for b in paper.BUDGETS]]
        stats = {}
        reference = {r["arm"]: r for r in archived(master, "matrix", model + "_strata")
                     if r["stratum"] == paper.STRATA[0]}
        for name in names:
            group = complete(rows, name)
            summary = arm_summary(group, name, plans[len(group)])
            old = reference[name]
            check(len(group) == old["n"] and old["scheduled"] == 48, "Archived anchor denominator")
            for metric, old_metric in (("mean_score", "score"), ("mean_kept_tokens", "mean_kept"),
                                       ("mean_retention_ratio", "mean_retention")):
                close(summary[metric]["estimate"], old[old_metric], "High-N " + old_metric)
            for metric in ("mean", "p95"):
                close(summary[E2E][metric]["estimate"], old[metric + "_" + E2E], "High-N " + metric)
            close(summary["mean_score"]["ci95"], old["score_ci95"], "High-N score interval")
            close(summary[E2E]["mean"]["ci95"], old[E2E+"_ci95"], "High-N time interval")
            stats[name] = dict(scheduled=48, **summary)
        pairs = []
        left = paper.roles(model, 25)["adapt"]
        profile = plans[48].distribution(vector(rows, left, E2E))
        for role in ("adapt", "floor"):
            right = paper.roles(model, 50)[role]
            deltas = difference(profile, plans[48].distribution(vector(rows, right, E2E)))
            pairs.append(dict(left=left, right=right, n=48, **paired_means(rows, left, right),
                              median_delta_ms=deltas["median"], p95_delta_ms=deltas["p95"]))
        ns = vector(rows, "full", "original_tokens")
        out[part] = dict(model=paper.DISPLAY[model], scheduled=48, model_native_N_gt4096=int((ns > 4096).sum()),
                         native_N_range=[int(ns.min()), int(ns.max())], arms=stats, cross_budget_pairs=pairs)
    return original, dict(selection="Original p2 DocVQA pages with archived original_tokens > 4096. All three models use the same IDs, RGB hashes, questions and references.",
                          page_ids=keys, models=out)


def tail_audit(original, extra, master):
    pix, ref = (paper.roles(paper.Q4, 50)[k] for k in ("floor", "adapt"))
    rows = [dict(r, bootstrap_stratum=s) for s, cohort in (("tail_panel", original), ("tail_extra", extra)) for r in cohort]
    check(len(original) == 48 and len(extra) == 22 and len({r["page"]["image_sha256"] for r in rows}) == 70,
          "Tail image membership")
    check(all(paper.stratum(r["page"]) == paper.STRATA[0] and r["cells"][pix]["original_tokens"] > 4096 for r in rows),
          "Tail page outside high-N DocVQA")
    out = timing_cohort(rows, [ref, pix], {a: [ref] for a in (ref, pix)})
    pair = out[pix]["vs_resize"][ref]["difference_of_statistics_ms"][RAW]
    archive = next(r for r in archived(master, "tail", "paired_tail") if r["subset"] == "pooled"
                   and r["terms"] == {pix: 1, ref: -1})
    for stat, field in (("mean", RAW), ("p95", "p95_e2e_ms")):
        close(pair[stat]["estimate"], archive[field]["delta"], "archived tail effect")
        close(pair[stat]["ci95"], archive[field]["ci95"], "archived tail interval")
    context = {}
    for arm in (ref, pix):
        n = vector(rows, arm, "original_tokens")
        k = vector(rows, arm, "kept_tokens")
        context[arm] = dict(mean_score=means(rows, vector(rows, arm, "score"))[0], mean_retention=float((k/n).mean()),
                            pooled_retention=float(k.sum()/n.sum()))
    return dict(n=70, panel=48, extra=22, extra_ids=[paper.uid(r["page"]) for r in extra], arms=out,
                total_groups_restored=int(vector(rows, pix, "floor_added").sum()),
                score_and_retention=context, paired_score=paired_means(rows, pix, ref)["score"],
                archived_raw_p95_Holm=archive["p95_e2e_ms"]["p_holm"])


@lru_cache(maxsize=None)
def resize_geometry(native, target, minimum):
    """CPU-only arithmetic of litmus_suite.resize_grid with explicit target/minimum.

    Enumerate the same isotropic neighbours, product corrections, native fallback
    and tie-breakers. The audit checks every archived p4 plain/adaptive endpoint.
    """
    h, w = native
    if target == h * w:
        return native

    def neighbors(x, cap):
        return {min(cap, max(1, v)) for v in (math.floor(x), math.ceil(x))}

    scale = math.sqrt(target / (h * w))
    hs, ws = neighbors(h * scale, h), neighbors(w * scale, w)
    choices = set(itertools.product(hs, ws)) | {native}
    for a in hs:
        choices.update((a, b) for b in neighbors(target / a, w))
    for b in ws:
        choices.update((a, b) for a in neighbors(target / b, h))

    def cost(pair):
        a, b = pair
        aspect = abs(math.log((a * w) / (b * h)))
        return abs(math.log(a * b / target)) + .2 * aspect, aspect, a, b

    return min((pair for pair in choices if math.prod(pair) >= minimum), key=cost)


def grid_counts(records):
    # Each record preserves its page, realized rectangular resize geometry,
    # native PixelPrune geometry, and nonrectangular PixelPrune mask size.
    resize = {grid for _, grid, _, _ in records}
    pixel = {native for _, _, native, _ in records}
    return dict(resize_hw=len(resize), pixel_hw=len(pixel),
                ordered_resize_pixel_hw_pairs=len({(g, p) for _, g, p, _ in records}),
                resize_K=len({math.prod(g) for g in resize}), pixel_K=len({k for _, _, _, k in records}),
                ordered_K_pairs=len({(math.prod(g), k) for _, g, _, k in records}),
                page_resize_hw=len({(uid, g) for uid, g, _, _ in records}),
                page_pixel_hw=len({(uid, p) for uid, _, p, _ in records}),
                page_pixel_K=len({(uid, k) for uid, _, _, k in records}))


def floor_audit(rows):
    check(Counter(r["page"]["dataset"] for r in rows) == dict(zip(DATASETS, [80, 24, 32, 24], strict=True)),
          "Unexpected p4 panel composition")
    census, geometries = [], {}
    n = vector(rows, "full", "original_tokens").astype(int)  # present even on OOMs
    for b, f in itertools.product((25, 35, 50), FLOORS[1:]):
        r = paper.roles(paper.Q8, b)
        raw_k = vector(rows, r["raw"], "kept_tokens")
        nominal = (b * n) // 100
        for dataset in (*DATASETS, "all"):
            take = np.array([dataset == "all" or row["page"]["dataset"] == dataset for row in rows])
            below = nominal[take] < f
            bypass = n[take] <= f
            ceil_below = (b * n[take] + 99) // 100 < f
            check(np.all(~bypass | below), "Bypass outside nominal census")
            check(np.array_equal(below, ceil_below), "Floor and ceiling predicates differ on this frozen panel")
            census.append(dict(budget_pct=b, floor=f, dataset=dataset, n=int(take.sum()),
                               nominal_below=int(below.sum()), native_bypass=int(bypass.sum()),
                               below_excluding_bypass=int((below & ~bypass).sum()),
                               ceil_nominal_below=int(ceil_below.sum()),
                               floor_vs_ceil_disagree=int((below != ceil_below).sum()),
                               pixel_restores_excluding_bypass=int(((raw_k[take] < f) & ~bypass).sum())))
    for mode in ("archived_endpoints", "snap_always", "snap_never"):
        modes, all_records = {}, []
        for b in (25, 35, 50):
            roles = paper.roles(paper.Q8, b)
            by_f, combined = {}, []
            page_grids, page_ks = defaultdict(set), defaultdict(set)
            for f in FLOORS:
                snap = mode == "snap_always" or (mode == "archived_endpoints" and f > 0)
                records = []
                for row in rows:
                    cells, key = row["cells"], paper.uid(row["page"])
                    raw, adapt = cells[roles["raw"]], cells[roles["floor"]]
                    native = tuple(raw["native_grid"])
                    size = math.prod(native)
                    check(all(c["original_tokens"] == size for c in cells.values()) and
                          tuple(raw["grid"]) == tuple(adapt["grid"]) == native, "p4 native geometry")
                    nominal = (b * size + 99) // 100
                    target = max(1, f, nominal)
                    if snap:
                        target = 32 * ((target + 31) // 32)
                    target = min(size, target)
                    grid = resize_geometry(native, target, min(size, max(1, f)))
                    k = max(raw["kept_tokens"], min(f, size))
                    if (f == 0 and not snap) or (f == 256 and snap):
                        c = cells[roles["fixed" if f == 0 else "adapt"]]
                        check(c["requested_k"] == target and tuple(c["grid"]) == grid
                              and c["kept_tokens"] == math.prod(grid), "Archived resize endpoint mismatch")
                    if f in (0, 256):
                        c = raw if f == 0 else adapt
                        check(c["kept_tokens"] == k and bool(c.get("bypass_native_full")) == (size <= f),
                              "Archived PixelPrune endpoint mismatch")
                    records.append((key, grid, native, k))
                    page_grids[key].add(grid)
                    page_ks[key].add(k)
                by_f[str(f)] = grid_counts(records)
                combined.extend(records)
            modes[str(b)] = dict(by_floor=by_f, across_floors=grid_counts(combined),
                                 resize_shapes_per_page_histogram=dict(sorted(Counter(map(len, page_grids.values())).items())),
                                 pixel_K_per_page_histogram=dict(sorted(Counter(map(len, page_ks.values())).items())))
            all_records.extend(combined)
        geometries[mode] = dict(budgets=modes, across_all_budgets_and_floors=grid_counts(all_records))
    return dict(census=census, grids=geometries, definitions={
        "nominal_below": "floor(b*N/100) < F. Includes the N <= F bypass subset. Integer arithmetic throughout.",
        "resize": "Planner target is min(N, ceil_to_32(max(ceil(b*N/100),F))) with snap on. The grid follows the archived aspect/area cost and minimum min(N,F).",
        "pixel": "Uses the native rectangular grid (h,w) at every F. Achieved K=max(raw threshold K,min(N,F)). Native bypass at N<=F. The retained mask can be irregular.",
        "archived_endpoints": "F=0 plain resize without snapping, positive floors with snapping. Endpoints F=0 and 256 are validated observations. Intermediate geometry is reconstructed.",
        "snap_always": "Holds resize snapping on across every F, isolating the floor in geometry.",
        "snap_never": "Holds resize snapping off across every F. PixelPrune uses no snapping in any sweep.",
        "unit": "Distinct ordered (height,width) shapes, distinct ordered (resize shape, PixelPrune shape) pairs, and distinct K values are enumerated separately. Census counts cover the fixed panel.",
    })


def text_rescore(matrices):
    alternative, stats = {}, {}
    for model, rows in matrices.items():
        rescored, changed = [], Counter()
        matches = Counter()
        for row in rows:
            if row["page"]["dataset"] != "TextVQA":
                rescored.append(row)
                continue
            refs = [normalize_vqa(s) for s in row["answers"]]
            check(len(refs) == 10, "Expected ten TextVQA reference answers")
            new = {}
            for arm, cell in row["cells"].items():
                check(paper.ok(cell), "Unscored TextVQA prediction")
                predicted = normalize_vqa(cell["prediction"])
                votes = [int(s == predicted) for s in refs]
                k = sum(votes)
                close(min(1, k / 3), cell["score"], "Frozen TextVQA scorer")
                loo = math.fsum(min(1, (k - y) / 3) for y in votes) / len(refs)
                close(loo, min(1, .3 * k), "Ten-annotator LOO identity")
                matches[k] += 1
                changed[arm] += int(abs(loo - cell["score"]) > 1e-12)
                new[arm] = dict(cell, score=loo)
            rescored.append(dict(row, cells=new))
        alternative[model] = rescored
        by_arm = {}
        for arm in panel_names(model):
            arow, brow = complete(rows, arm), complete(rescored, arm)
            check([paper.uid(r["page"]) for r in arow] == [paper.uid(r["page"]) for r in brow], "LOO pairing")
            data = {}
            for group in ("panel_successes", "TextVQA"):
                mask = np.array([group == "panel_successes" or r["page"]["dataset"] == "TextVQA" for r in arow])
                use = [r for yes, r in zip(mask, arow, strict=True) if yes]
                a, b = vector(arow, arm, "score")[mask], vector(brow, arm, "score")[mask]
                frozen, loo, diff = means(use, np.column_stack([a, b, 100 * (b - a)]))
                data[group] = dict(n=len(use), frozen_score=frozen, loo_score=loo, loo_minus_frozen_pp=diff)
            if len(arow) == len(rows):
                data["panel_zero_for_failure"] = data["panel_successes"]
            else:
                a, b = (np.array([r["cells"][arm]["score"] if paper.ok(r["cells"][arm]) else 0.
                                  for r in group]) for group in (rows, rescored))
                frozen, loo, diff = means(rows, np.column_stack([a, b, 100 * (b - a)]))
                data["panel_zero_for_failure"] = dict(n=len(rows), frozen_score=frozen, loo_score=loo,
                                                       loo_minus_frozen_pp=diff)
            by_arm[arm] = dict(changed=changed[arm], **data)
        stats[paper.PART[model]] = dict(model=paper.DISPLAY[model], textvqa_pages=24, scored_cells=sum(matches.values()),
                                        changed=sum(changed.values()), match_count_histogram=dict(sorted(matches.items())),
                                        arms=by_arm)
    return alternative, stats


def score_family(matrices):
    tests = []
    for model, rows in matrices.items():
        for b in paper.BUDGETS:
            for label, terms in paper.budget_terms(model, b).items():
                contrasts = [("level", terms)]
                if b != 50:
                    contrasts.append((f"{b}% minus 50%", terms + [(a, -w) for a, w in paper.budget_terms(model, 50)[label]]))
                for comparison, weights in contrasts:
                    tests.append(paper.infer(rows, weights, "Matrix primary", label, metrics=("score",),
                                             model=paper.DISPLAY[model], budget=b, comparison=comparison))
    check(len(tests) == 75, "Matrix primary family size")
    paper.holm(tests)
    return tests


def interaction_key(row):
    return (row["model"], row["budget"], row["comparison"], row["contrast"])


def six_adjustment(records):
    subset = [r for r in records if r["comparison"] == "25% minus 50%"
              and r["contrast"] in ("ClearExit − adaptive resize", "PreViT − adaptive resize")]
    check(len(subset) == 6, "Focused family size")
    focused = [dict(r, score=dict(r["score"]), family="exploratory focused six") for r in subset]
    paper.holm(focused)
    return {interaction_key(r): r["score"]["p_holm"] for r in focused}


def score_result(endpoint, focused):
    return dict(effect_pp=100 * endpoint["delta"], ci95_pp=[100 * x for x in endpoint["ci95"]],
                p_raw=endpoint["p_raw"], p_holm_75=endpoint["p_holm"], p_holm_6_exploratory=focused)


def power_and_sensitivity(matrices, master):
    alternative, text_scores = text_rescore(matrices)
    original, loo = score_family(matrices), score_family(alternative)
    lookup = {interaction_key(r): r for r in archived(master, "matrix", "primary_contrasts")}
    alt = {interaction_key(r): r for r in loo}
    check(len(lookup) == len(alt) == 75, "Archive multiplicity")
    focus, alt_focus = six_adjustment(original), six_adjustment(loo)
    effects = []
    z = NormalDist().inv_cdf
    for r in original:
        key = interaction_key(r)
        old, frozen = lookup[key], r["score"]
        check(old["terms"] == r["terms"] and old["score"]["family_size"] == 75 and r["n"] == 160, "Archive interaction terms")
        for f in ("delta", "ci95", "p_raw", "p_holm"):
            close(frozen[f], old["score"][f], "75-contrast archive " + f)
        if key not in focus:
            continue
        model = next(m for m in matrices if paper.DISPLAY[m] == r["model"])
        rows = matrices[model]
        values = sum(100 * w * vector(rows, arm, "score") for arm, w in r["terms"].items())
        n = len(values)
        sd = values.std(ddof=1)
        moments = paper.bootstrap(rows, np.column_stack([values, values**2]))
        sd_draws = np.sqrt(np.maximum(0, n / (n - 1) * (moments[:, 1] - moments[:, 0]**2)))
        mult = {k: (z(1 - a/2) + z(.8)) / math.sqrt(n) for k, a in ALPHAS.items()}
        effects.append(dict(part=paper.PART[model], model=r["model"], contrast=r["contrast"], terms=r["terms"], n=n,
                            frozen=dict(**score_result(frozen, focus[key]), archived_p_holm_75=old["score"]["p_holm"]),
                            leave_one_out=score_result(alt[key]["score"], alt_focus[key]), paired_sd_pp=interval(sd, sd_draws),
                            mde_pp={k: interval(m * sd, m * sd_draws) for k, m in mult.items()}))
    return dict(interactions=effects, alpha=ALPHAS, power=.8, formula="(z_(1-alpha/2)+z_0.8) * paired sample SD / sqrt(160)",
                units="percentage points", sd_definition="Sample SD (ddof=1) over the 160 within-page differences of differences.",
                family="Three models × five score contrasts × (three levels + two changes relative to 50%) = 75.",
                textvqa_by_model=text_scores,
                changed_textvqa_cells=sum(v["changed"] for v in text_scores.values()),
                total_textvqa_cells=sum(v["scored_cells"] for v in text_scores.values()),
                loo_method="Keep the harness answer normalization and saved predictions. Exclude each of ten annotators in turn and average min(1,(k-y_i)/3). Other tasks keep their saved scores.",
                full_family=[dict(model=r["model"], budget=r["budget"], comparison=r["comparison"], contrast=r["contrast"],
                                  frozen=r["score"], leave_one_out=alt[interaction_key(r)]["score"]) for r in original])


def bypass_audit(rows):
    small = vector(rows, "full", "original_tokens") <= 256
    observed = ("full", "pixelprune_tau_50", "pixelprune_adapt_50", "naive_resize_50", "naive_resize_adapt_50")
    values = {a: np.column_stack([vector(rows, a, f) for f in ("score", E2E)]) for a in observed}
    policies = {}
    for name, raw, wrapped in (("pixelprune_bypass_only", observed[1], observed[2]),
                               ("resize_bypass_only", observed[3], observed[4])):
        values[name] = np.where(small[:, None], values["full"], values[raw])
        check(np.array_equal(values[wrapped][small, 0], values["full"][small, 0]), "Native bypass score agreement")
        policies[name] = (raw, wrapped)
    out, comparisons = {}, []
    for name, x in values.items():
        score, timing = means(rows, x, "image")
        out[name] = dict(correct=int(x[:, 0].sum()), n=len(rows), small_correct=int(x[small, 0].sum()),
                         large_correct=int(x[~small, 0].sum()), score=score, mean_e2e_ms=timing)
    pairs = [(a, b) for a, (raw, adaptive) in policies.items() for b in (raw, adaptive, "full")]
    pairs.append(("pixelprune_bypass_only", "resize_bypass_only"))
    for a, b in pairs:
        delta = values[a] - values[b]
        score, time = means(rows, np.column_stack([100 * delta[:, 0], delta[:, 1]]), "image")
        mc = paper.mcnemar(values[a][:, 0], values[b][:, 0])
        comparisons.append(dict(left=a, right=b, wins=mc["left_only"], losses=mc["right_only"],
                                ties=int((delta[:, 0] == 0).sum()), delta_score_pp=score, delta_mean_e2e_ms=time))
    return dict(n=len(rows), images=len({r["page"]["image_sha256"] for r in rows}), small_n=int(small.sum()),
                large_n=int((~small).sum()), arms=out, comparisons=comparisons,
                routing="N <= 256 selects the measured full score and wall time. Larger pages select the same row's raw arm. The reconstruction assumes zero extra routing cost.")


def oom_audit(rows, master):
    names = panel_names(paper.Q8)
    successful = complete(rows, "full")
    failed = [r for r in rows if not paper.ok(r["cells"]["full"])]
    check((len(rows), len(successful), len(failed)) == (160, 151, 9), "Qwen8 failure counts")
    check(all(r["cells"]["full"]["oom"] and r["cells"]["full"][E2E] is None
              and r["cells"]["full"]["score"] is None and paper.stratum(r["page"]) == paper.STRATA[0]
              for r in failed), "Wrong Qwen8 failure class")
    check(all(len(complete(rows, a)) == 160 for a in names if a != "full"), "Compressed P4 failure")
    failed_pages = [dict(page_id=paper.uid(r["page"]), image_sha256=r["page"]["image_sha256"],
                         original_tokens=r["cells"]["full"]["original_tokens"],
                         scores={a: r["cells"][a]["score"] for a in names}) for r in failed]
    zero = {a: np.array([r["cells"][a]["score"] if paper.ok(r["cells"][a]) else 0. for r in rows]) for a in names}
    conditional_tests = [paper.pair(successful, a, "full", "full-completer family") for a in names if a != "full"]
    paper.holm(conditional_tests)
    reference = {r["contrast"]: r for r in archived(master, "matrix", "qwen8_paired_full")}
    pairs = {}
    for r in conditional_tests:
        old = reference[r["contrast"]]
        for m in ("score", E2E):
            for f in ("delta", "ci95", "p_raw", "p_holm"):
                close(r[m][f], old[m][f], "Qwen8 archived conditional " + f)
        pairs[next(iter(r["terms"]))] = {m: r[m] for m in ("score", E2E)}
    plan = EmpiricalDraws(successful)
    out = {}
    for a in names:
        score, diff = means(rows, np.column_stack([zero[a], 100 * (zero[a] - zero["full"])]))
        block = dict(completed=len(complete(rows, a)), score_zero_for_failure_160=score,
                     delta_unconditional_vs_full_pp=diff, common_151=arm_summary(successful, a, plan))
        if a != "full":
            block.update(score_on_9_full_oom=means(failed, vector(failed, a, "score"))[0],
                         paired_151_vs_full=pairs[a])
        else:
            block["score_on_9_full_oom"] = None
        out[a] = block
    extra = []
    for b in paper.BUDGETS:
        role = paper.roles(paper.Q8, b)
        extra.append(dict(budget_pct=b, left=role["floor"], right=role["adapt"],
                          all_160=paired_means(rows, role["floor"], role["adapt"]),
                          common_151=paired_means(successful, role["floor"], role["adapt"])))
    return dict(n=160, full_completers=151, full_failures=9, full_failure_rate=9/160, arms=out,
                failure_pages=failed_pages, pixel_minus_resize=extra,
                full_unconditional_p95_if_failed_TTFT_is_infinite="infinite",
                reason="Nine failures yield no first token. Assigning them +infinity places the unconditional empirical p95 past the 151 finite times.")


def device_audit(archive, master):
    data = archive.read(archive.shield / "p0/selector_timing.json")
    rows = archive.cohort("p0", "legacy")
    order = [paper.uid(r["page"]) for r in rows]
    check(list(data) == order and len(order) == 32, "Timing file does not follow the 32-image run order")
    thresholds = list(data[order[0]])
    check(len(thresholds) == 2 and float(thresholds[0]) == 0 and float(thresholds[1]) > 0, "P0 threshold order")
    expected = next(r["tau"] for r in archived(master, "calibration", "frozen_thresholds")
                    if r["model"] == paper.DISPLAY[paper.Q4] and r["budget"] == 50)
    close(float(thresholds[1]), expected, "Positive timing threshold")
    check(all(list(record) == thresholds for record in data.values()), "P0 threshold coverage")
    by_tau = []
    for t in thresholds:
        observations = [data[k][t] for k in order]
        masks = sum(c["exact_mask"] for c in observations)
        ks = sum(c["cpu_k"] == c["gpu_k"] for c in observations)
        check(masks == ks == 32, "P0 device mask/K agreement")
        digests = {k: {f: v for f, v in data[k][t].items() if "sha256" in f.lower()} for k in order}
        records = []
        for name, start, stop in (("first", 0, 1), ("warm", 1, 32), ("all", 0, 32)):
            use = slice(start, stop)
            plan = EmpiricalDraws(rows[use])
            cpu, gpu = [plan.distribution([c[m] for c in observations[use]]) for m in ("cpu_ms", "gpu_ms")]
            records.append(dict(subset=name, n=stop-start, cpu_ms=describe(cpu), gpu_ms=describe(gpu),
                                gpu_minus_cpu_ms=difference(gpu, cpu)))
        old = next(r for r in archived(master, "calibration", "selector_timing") if r["stratum"] == "all"
                   and r["tau"] == float(t))
        for field in ("cpu_ms", "gpu_ms", "gpu_minus_cpu_ms"):
            close(records[-1][field]["mean"]["estimate"], old[field], "Archived all-32 " + field)
        by_tau.append(dict(tau=float(t), exact_masks=masks, equal_kept_counts=ks,
                           mask_sha256={k: v for k, v in digests.items() if v} or None, timings=records))
    return dict(first_page=order[0], page_order=order, thresholds=by_tau,
                timing="One synchronized wall-clock official_masks call per device/threshold/image, normalized tensors prepositioned. Each image runs tau=0 then positive tau, CPU then GPU. Calls 2–32 are different images.",
                first_call="First recorded call for each threshold on the same image. Earlier stages and the zero-threshold trial can warm the device. A singleton bootstrap is degenerate.",
                mask_evidence="Per-image boolean from tensor equality and per-device K. No per-device mask SHA-256 is stored in this diagnostic. RGB hashes identify input images.")


def replay_audit(archive, master):
    reference = {(r["model"], r["arm"]): r for r in archived(master, "diagnostics", "pixel_k_replay_arms")}
    result = []
    for model in (paper.Q4, paper.Q8):
        part = paper.PART[model]
        rows = archive.cohort(part, "pixel_k_replay")
        check(len(rows) == 32, "Reverse replay sample")
        for donor in ("pixelprune_tau0", "pixelprune_tau_50"):
            joined = paper.augment(rows, archive.books[part, "matrix"], [donor])
            for arm in sorted(a for a in paper.arms(rows) if a.endswith("_at_" + donor)):
                offsets = []
                for r in joined:
                    c, d = r["cells"][arm], r["cells"][donor]
                    check(c["target_source"] == donor and c["requested_k"] == d["kept_tokens"], "Reverse donor mismatch")
                    offsets.append(c["kept_tokens"] - d["kept_tokens"])
                exact, worst = offsets.count(0), max(map(abs, offsets))
                old = reference[paper.DISPLAY[model], arm]
                check((exact, worst) == (old["exact_realized_K"], old["max_abs_K_error"]), "Archived reverse replay")
                result.append(dict(part=part, model=paper.DISPLAY[model], arm=arm, donor=donor, n=len(joined),
                                   requested_matches=len(joined), realized_matches=exact, max_abs_token_discrepancy=worst,
                                   signed_K_error_range=[min(offsets), max(offsets)]))
    return dict(rows=result, timing="shield_suite passes the stored donor K into evaluate before its start clock. Replay times condition on knowing K.")


def attribution_audit(archive, master):
    rows = archive.cohort("p3", "attribution")
    arms = [f"residual_{m}_sobel{s}_anchors{a}" for m, s, a in itertools.product(
        ("absent", "cached_L5", "recomputed"), (0, 1), (0, 1))]
    check(len(rows) == 96 and set(paper.arms(rows)) == set(arms), "Attribution design")
    matrix = archive.books["p3", "matrix"]
    role = paper.roles(paper.IV, 50)
    previt, resize = role["previt"], role["adapt"]
    joined = paper.augment(rows, matrix, [previt, resize])
    stats = {}
    lookup = {r["arm"]: r for r in archived(master, "diagnostics", "attribution_cells")}
    for arm in arms:
        for r in joined:
            c = r["cells"][arm]
            check(c["target_source"] == resize and c["kept_tokens"] == r["cells"][resize]["kept_tokens"]
                  == r["cells"][previt]["kept_tokens"] and c["exit_layers"] == [5, 11],
                  "Attribution page or quota mismatch")
        score, latency, selector = means(joined, np.column_stack([vector(joined, arm, m) for m in ("score", E2E, "selector_ms")]))
        close(score["estimate"], lookup[arm]["score"], "Attribution archive mean")
        close(latency["estimate"], lookup[arm]["mean_e2e_ttft_ms"], "Attribution archive wall")
        stats[arm] = dict(n=len(joined), mean_score=score, mean_e2e_ttft_ms=latency, mean_selector_ms=selector)
    cached, sobel = "residual_cached_L5_sobel1_anchors1", "residual_absent_sobel1_anchors1"
    pairs = [dict(left=a, right=b, exploratory=(b == previt), **paired_means(joined, a, b))
             for a, b in ((cached, sobel), (sobel, previt), (cached, previt))]
    # The live summary iterates unsorted prediction shards. Its producing host's
    # traversal order was not frozen. Preserve the published rounded endpoints.
    summary = (archive.shield / "summary_shield.md").read_text()
    number = r"([+-]?[0-9]+[.][0-9]+)"
    match = re.search(r"\| Cached L5 − absent, Sobel and anchors enabled \| (\d+) \| " +
                      number + r" \[" + number + ", " + number + r"\] \| " +
                      number + r" \[" + number + ", " + number + r"\] \|", summary)
    check(match is not None, "Archived attribution interval missing")
    n, q, qlo, qhi, t, tlo, thi = map(float, match.groups())
    check(n == len(rows) and round(100 * pairs[0]["score"]["delta"], 2) == q
          and round(pairs[0][E2E]["delta"], 2) == t, "Archived attribution estimate mismatch")
    return dict(n=len(rows), composition=dict(Counter(r["page"]["dataset"] for r in rows)), arms=stats,
                pairs_manifest_order=pairs, archived_summary_rounded=dict(score_pp=q, ci95_pp=[qlo, qhi],
                                                                           e2e_ms=t, ci95_e2e_ms=[tlo, thi]),
                interval_order="The live summary traversed unsorted shard filenames. Its original enumeration is unrecorded. The primary recomputation follows frozen manifest order. Identical point estimates can have different finite-bootstrap quantiles.",
                interpretation="The 12 cells fix L5/L11 and final K. Pairing delayed Sobel+anchors with layer-0 PreViT compares complete execution paths on the same pages and K.")


def verify_populations(d):
    expected = {"ocrbench": "ocrbench_1000", "matrix": "panel_160", "tail": "docvqa_tail_extra",
                "pixel_k_replay": "replay_32", "attribution": "attribution_96", "legacy": "legacy_32"}
    for (_, cohort), rows in d.books.items():
        if cohort in expected:
            check([r["page"] for r in rows.values()] == d.panels[expected[cohort]], "Wrong frozen cohort " + cohort)
    panel, extra = d.panels["panel_160"], d.panels["docvqa_tail_extra"]
    check(Counter(map(paper.stratum, panel)) == dict(zip(paper.STRATA, (48, 32, 32, 24, 24), strict=True)),
          "Panel stratum sizes")
    combined = panel + extra
    hashes = {p["image_sha256"] for p in combined}
    ids = {paper.uid(p) for p in combined}
    check(len(hashes) == len(ids) == 182 and d.index["tail"]["exhausted_validation"], "Tail census membership")
    old_images, old_ids = set(), set()
    for run in ("night", "addon", "litmus"):
        for path in sorted((OUT / paper.RUN[run]).glob("*/*/manifest.json")):
            for p in d.read(path)["rows"]:
                old_images.add(p["image_sha256"])
                old_ids.add(f"{path.parent.name}/{p['id']}")
    check(len(old_images) == 1260 and not (hashes & old_images or ids & old_ids), "Discovery overlap")
    cal = {p["image_sha256"] for p in d.panels["cal_64"]}
    check(len(cal) == 64 and cal.isdisjoint(hashes), "Calibration overlap")
    official = d.panels["ocrbench_1000"]
    check({int(p["id"]) for p in official} == set(range(1000))
          and len({p["image_sha256"] for p in official}) == 930, "Official OCRBench population")
    return dict(panel_unique_images=len(panel), extra_unique_images=len(extra), discovery_unique_images=len(old_images),
                panel_and_extra_discovery_ID_overlap=0, panel_and_extra_discovery_RGB_overlap=0,
                panel_and_extra_calibration_RGB_overlap=0, exhausted_validation=d.index["tail"]["exhausted_validation"])


def verify_raw(arms, archive_rows):
    by_name = {r["arm"]: r for r in archive_rows}
    check(set(arms) == set(by_name), "Arm coverage differs from master")
    for name, item in arms.items():
        old = by_name[name]
        check(item["n"] == old["n"], "Raw clock denominator")
        for statistic in ("mean", "p95"):
            close(item[RAW][statistic]["estimate"], old[f"{statistic}_{RAW}"], "Raw clock " + name)
        close(item[RAW]["mean"]["ci95"], old[RAW + "_ci95"], "Raw interval " + name)
        close(item[SEL]["mean"]["estimate"], old["mean_selector_ms"], "Selector mean " + name)


def build():
    master_path = OUT / "master_paper_tables.json"
    master_bytes = master_path.read_bytes()
    master = json.loads(master_bytes)
    check(master["bootstrap"]["seed"] == paper.SEED == 42 and master["bootstrap"]["draws"] == paper.DRAWS == 10000,
          "Unexpected paper bootstrap")
    d = paper.Archive(OUT)
    d.env["shield"] = d.read(d.shield / "environment.json")
    d.load_shield()  # verifies shard membership, row hashes, scored answers, per-cell metrics and status totals
    populations = verify_populations(d)
    matrices = {model: d.cohort(paper.PART[model], "matrix") for model in paper.MODELS}
    ocr = d.cohort("p1", "ocrbench")
    extra = d.cohort("p2", "tail")
    ocr_names = ["full", "naive_resize_adapt_50", "naive_resize_50", "pixelprune_adapt_50", "pixelprune_tau_50",
                 "pixelprune_tau0", "clearexit_L5_adapt_50", "previt_grad_adapt_50", "geoprune_pre_merger_adapt_50"]
    check(set(ocr_names) == set(paper.arms(ocr)), "Official nine arms")
    clocks = {"p1": timing_cohort(ocr, ocr_names, references(paper.Q4, ocr_names, [50]), unit="image")}
    verify_raw(clocks["p1"], archived(master, "ocrbench", "official"))
    for model, rows in matrices.items():
        names = panel_names(model)
        check(set(names) == set(paper.arms(rows)) and len(names) == 20, "Matrix arm coverage")
        for b in paper.BUDGETS:
            rr = paper.roles(model, b)
            check(all(r["cells"][rr["adapt"]]["kept_tokens"] == r["cells"][rr["previt"]]["kept_tokens"]
                      == r["cells"][rr["clear"]]["kept_tokens"] for r in rows), "Matched K on panel")
        part = paper.PART[model]
        clocks[part] = timing_cohort(rows, names, references(model, names, paper.BUDGETS))
        verify_raw(clocks[part], archived(master, "matrix", model + "_matrix"))
    scopes = [("p1/ocrbench", ocr)] + [(paper.PART[m]+"/matrix", rows) for m, rows in matrices.items()] + [("p2/tail_extra", extra)]
    audits, all_samples = {}, []
    for label, group in scopes:
        samples = np.array([timed_cell(a, c) for r in group for a, c in r["cells"].items() if paper.ok(c)])
        audits[label] = clock_checks(samples)
        all_samples.append(samples)
    audits["all_successful_arm_rows"] = clock_checks(np.concatenate(all_samples))
    original, high = anchor(matrices, master)
    pooled = tail_audit(original, extra, master)
    floors = floor_audit(matrices[paper.Q8])
    power = power_and_sensitivity(matrices, master)
    bypass = bypass_audit(ocr)
    oom = oom_audit(matrices[paper.Q8], master)
    devices = device_audit(d, master)
    replay = replay_audit(d, master)
    attr = attribution_audit(d, master)
    expected_hashes = master["provenance"]["input_sha256"]
    check(all(expected_hashes.get(k) == v for k, v in d.hashes.items()), "Archive file digest mismatch")
    source_names = ("shield_methods.py", "adapters.py", "scorers.py", "shield_suite.py", "shield_report.py",
                    "shield_diagnostics.py", "litmus_suite.py", "datasets_eval.py", "build_paper_stats.py")
    source_hashes = {k: paper.sha((ROOT / "exp_v2" / k).read_bytes()) for k in source_names}
    check(source_hashes["build_paper_stats.py"] == master["provenance"]["verifier_sha256"], "Paper analysis version")
    check("torch" not in sys.modules, "Unexpected model runtime import")
    return dict(schema="rebuttal-offline-v1", method=dict(
        draws=paper.DRAWS, seed=paper.SEED, numpy=np.__version__, generator="PCG64",
        ci="Pointwise 95% percentile intervals use NumPy linear quantiles at 0.025 and 0.975 over 10,000 paired replicates, with paper seed 42 and NumPy PCG64.",
        sampling="Panel pages follow frozen manifest order and are resampled within five task/resolution strata in first-appearance order. The pooled tail preserves 48 panel and 22 extra pages. P1 samples 930 sorted RGB-hash clusters with the paper’s SHA-256-derived image stream. All prompts on each sampled image travel together, and each replicate uses its own prompt count.",
        contrasts="Arm minus adaptive resize on common pages, independently at each nominal budget. Control comparisons include every available budget. The primary p95 contrast is a difference of same-draw arm quantiles. within_page_difference_ms instead describes the distribution of paired per-page differences.",
        inference="Pointwise confidence intervals use the frozen sample design. Null-centered two-sided bootstrap p=(1+# exceedances)/(1+B) for the score interactions. Holm is applied to each endpoint family separately. Counts of the finite panel, hash matches and failures are enumerations.",
        mde="Normal approximation at the observed paired SD. The 6- and 75-test MDE thresholds use the first, most stringent Holm step. The actual adjusted p-values use Holm step-down.",
        models={paper.PART[m]: paper.DISPLAY[m] for m in paper.MODELS}),
        provenance=dict(archive=paper.RUN["shield"], master_tables="master_paper_tables.json", master_sha256=paper.sha(master_bytes),
                        shield_environment=d.env["shield"], verified_input_sha256=d.hashes, source_sha256=source_hashes,
                        live_summary_sha256=paper.sha((d.shield/"summary_shield.md").read_bytes()),
                        audit_script_sha256=paper.sha(Path(__file__).read_bytes()), populations=populations),
        timers=dict(fields=TIMERS, formula="e2e_no_selector_ms = e2e_ttft_ms - selector_ms", assumption=TIMING_ASSUMPTION,
                    observer_formula="selector_ms - input_selector_ms",
                    adjusted_comparison="(preprocess_ms - input_selector_ms) + (vit_ms - (selector_ms - input_selector_ms)) + llm_prefill_ms",
                    checks=audits),
        counterfactual=clocks, tail_70=pooled, original_48=high, floor_census=floors,
        power_and_textvqa=power, ocrbench_bypass=bypass, qwen8_completion=oom,
        p0_selector_devices=devices, pixel_k_replay=replay, internvl_attribution=attr)


# Format from the same structured numbers that go to JSON. Keep rounding here.
def num(x, digits=2):
    return f"{x:z,.{digits}f}"


def ci(x, digits=2, scale=1):
    lo, hi = x["ci95"]
    return f"{num(scale*x['estimate'], digits)} [{num(scale*lo, digits)}, {num(scale*hi, digits)}]"


def ep(x, digits=2, scale=1):
    return ci({"estimate": x["delta"], "ci95": x["ci95"]}, digits, scale)


def table(head, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(head), line(["---"]*len(head)), *(line(r) for r in rows)])


def ms_tables(doc, title, arms):
    doc.append("### " + title)
    for stat in STATS:
        rows = []
        for a, item in arms.items():
            # All arms have a natural same-budget reference except full and tau0.
            for ref, comparison in item["vs_resize"].items():
                delta = comparison["difference_of_statistics_ms"]
                rows.append([f"`{a}`", ref.rsplit("_", 1)[1], item["n"],
                             *(ci(item[k][stat]) for k in (RAW, SEL, CF)),
                             *(ci(delta[k][stat]) for k in (RAW, CF))])
        doc.extend([f"**{stat.capitalize()} in milliseconds**",
                    table(["Arm", "Resize budget %", "Paired n", "Measured", "Selector removed", "Selector-free",
                           "Measured Δ to resize", "Selector-free Δ to resize"], rows)])


def render(j):
    power, tail = j["power_and_textvqa"], j["tail_70"]
    audit = j["timers"]["checks"]
    pix, ref = "pixelprune_adapt_50", "naive_resize_adapt_50"
    tail_delta = tail["arms"][pix]["vs_resize"][ref]["difference_of_statistics_ms"]
    labels = {"p1": "Official OCRBench · Qwen3-VL-4B", "p2": "Panel · Qwen3-VL-4B",
              "p3": "Panel · InternVL3-8B", "p4": "Panel · Qwen3-VL-8B"}
    overview = []
    for part, model in (("p1", paper.Q4), ("p2", paper.Q4), ("p3", paper.IV), ("p4", paper.Q8)):
        role = paper.roles(model, 50)
        arm = j["counterfactual"][part][role["floor"]]
        delta = arm["vs_resize"][role["adapt"]]["difference_of_statistics_ms"]
        overview.append([labels[part], arm["n"], num(arm[RAW]["mean"]["estimate"]),
                         num(arm[SEL]["mean"]["estimate"]), num(arm[CF]["mean"]["estimate"]),
                         ci(delta[RAW]["mean"]), ci(delta[CF]["mean"])])
    doc = ["# Offline rebuttal audit",
           "The 70-page Qwen3-VL-4B tail shows a measured p95 advantage for adaptive PixelPrune. "
           "Removing its logged selector cost also moves the entire pointwise interval for the mean below zero. "
           "These comparisons share a nominal 50% budget and have different realized token counts.",
           table(["70-page PixelPrune minus resize", "Mean Δ ms [95% CI]", "p95 Δ ms [95% CI]"],
                 [[label, ci(tail_delta[k]["mean"]), ci(tail_delta[k]["p95"])]
                  for label, k in (("Measured", RAW), ("Zero-overhead counterfactual", CF))]),
           "On the original 48 pages, lowering the resize budget to 25% gives a separate measured operating point. "
           "The additional 22 pages have only the 50% run.",
           table(["Qwen3-VL-4B, same 48 pages", "Mean score", "Mean ms", "Median ms", "p95 ms", "Mean retained %"],
                 [[f"`{a}`", num(v["mean_score"]["estimate"], 5),
                   *(num(v[E2E][s]["estimate"]) for s in STATS), num(100*v["mean_retention_ratio"]["estimate"])]
                  for a in (ref, pix, "naive_resize_adapt_25")
                  for v in [j["original_48"]["models"]["p2"]["arms"][a]]]),
           "Among the six same-K score interactions, only the InternVL3 PreViT contrast passes the archived "
           "75-contrast Holm correction. The conclusion persists under the ten-annotator leave-one-out score.",
           "### Adaptive PixelPrune at the 50% budget",
           table(["Cohort", "n", "Measured mean ms", "Selector mean ms", "Selector-free mean ms",
                  "Measured Δ to resize ms [95% CI]", "Selector-free Δ to resize ms [95% CI]"], overview),
           "After removing the recorded selector cost, the two Qwen panel means favor PixelPrune at 50%. "
           "On InternVL3 the interval for its mean difference still spans zero. The arm-by-arm tables cover the "
           "35% and 25% budgets as well. [All latency tables](#selector-counterfactuals)",
           "## Timing and bootstrap definitions",
           j["method"]["sampling"], j["method"]["ci"] + " The companion JSON gives full precision.",
           table(["Field", "Measured interval"], [[f"`{k}`", v] for k, v in TIMERS.items()]),
           "`e2e_no_selector_ms = e2e_ttft_ms − selector_ms`. Input selection is inside preparation. "
           "The remaining observer interval, `selector_ms − input_selector_ms`, lies inside ViT. The intervals run at different times. "
           "Full and resize have zero selector work. Qwen PixelPrune uses the input interval. InternVL PixelPrune also "
           f"records a timed no-op in the all-kept tile path on {audit['p3/matrix']['n_both_positive']} zero-threshold pages "
           f"(maximum observer interval {j['counterfactual']['p3']['pixelprune_tile_tau0']['checks']['max_model_observer_ms']:.6f} ms). "
           "ClearExit, PreViT and GeoPrune use the in-model observer.",
           TIMING_ASSUMPTION,
           "The unadjusted phase sum is preparation + ViT + LLM. For the comparable sum, remove the input selector from preparation "
           "and the observer from ViT before adding LLM. The table counts successful arm observations. Some Qwen4 OCRBench "
           "observations also occur in the panel. The combined row counts their appearances in each source.",
           table(["Archive scope", "Successful rows", "Min selector-free ms", "Below unadjusted sum", "Min gap to unadjusted ms",
                  "Below adjusted sum", "Min gap to adjusted ms", "Both selector intervals > 0"],
                 [[k, a["n"], num(a["min_e2e_no_selector_ms"], 3), a["n_cf_below_unadjusted_phase_sum"],
                   num(a["min_cf_minus_unadjusted_phases_ms"], 3), a["n_cf_below_adjusted_phase_sum"],
                   num(a["min_cf_minus_adjusted_phases_ms"], 3), a["n_both_positive"]] for k, a in audit.items()]),
           "The synchronized host partition and the CUDA phase containment passed on each successful observation. "
           "[Request clocks](../../exp_v2/shield_methods.py) · [Model clocks](../../exp_v2/adapters.py) · "
           "[Observer](../../exp_v2/scorers.py) · [Request scheduling](../../exp_v2/shield_suite.py) · [Resampling](../../exp_v2/build_paper_stats.py)"]
    ctx = tail["score_and_retention"]
    doc.extend([f"Across the 70 pages the wrapper restored {tail['total_groups_restored']} groups. "
                f"PixelPrune retained {num(100*ctx[pix]['pooled_retention'])}% of pooled tokens and resize retained "
                f"{num(100*ctx[ref]['pooled_retention'])}%. The measured score difference was "
                f"{ep(tail['paired_score'], 2, 100)} pp. The archived 15-test Holm p for the measured p95 difference "
                f"was {tail['archived_raw_p95_Holm']:.5f}.",
                "## Original 48 large DocVQA pages across budgets",
                "Eligibility uses Qwen4 native N > 4,096. IDs, image hashes, questions and references match across the three models. "
                "ClearExit uses the archived matched arms at the adaptive scaler’s realized K. P1 uses the name "
                "`clearexit_L5_adapt_50` and the p2 matrix uses `clearexit_L5_matched_*`. Mean retention averages each page’s K/N."])
    for part, model in j["original_48"]["models"].items():
        doc.extend([f"### {model['model']} · {part}",
                    f"Native N spans {model['native_N_range'][0]:,}–{model['native_N_range'][1]:,} on these pages. "
                    f"{model['model_native_N_gt4096']}/48 exceed 4,096 in this model’s own processor. "
                    "Arm means and quantiles use successful requests. Score differences are in percentage points (pp).",
                    table(["Arm", "Scored / scheduled", "Mean score", "Mean TTFT ms", "Median ms", "p95 ms", "Mean K", "Mean K/N"],
                          [[f"`{a}`", f"{v['n']}/48", num(v["mean_score"]["estimate"], 6),
                            *(num(v[E2E][s]["estimate"], 3) for s in STATS), num(v["mean_kept_tokens"]["estimate"], 3),
                            num(v["mean_retention_ratio"]["estimate"], 6)] for a, v in model["arms"].items()]),
                    table(["Cross-budget contrast on all 48", "Δ score pp [95% CI]", "Δ mean E2E ms [95% CI]",
                           "Δ median ms [95% CI]", "Δ p95 ms [95% CI]"],
                          [[f"`{r['left']}` − `{r['right']}`", ep(r["score"], 2, 100), ep(r[E2E]),
                            ci(r["median_delta_ms"]), ci(r["p95_delta_ms"])]
                           for r in model["cross_budget_pairs"]])])
    render_floor(doc, j["floor_census"])
    render_power(doc, power)
    render_checks(doc, j)
    doc.extend(["## Selector counterfactuals",
                "Δ is the arm statistic minus adaptive resize at the indicated budget on identical observations. "
                "Unbudgeted controls have a contrast at each available budget. A p95 Δ subtracts the two p95s within "
                "each resample. The JSON also reports the median and p95 of the individual paired differences. "
                "The resize reference has zero selector time, so its measured and counterfactual clocks coincide."])
    for part, label in labels.items():
        ms_tables(doc, label, j["counterfactual"][part])
    ms_tables(doc, "Unseen high-resolution DocVQA · Qwen3-VL-4B · 48 panel + 22 extra", tail["arms"])
    doc.extend(["## Reproduction", "From the project root, run the command below. The optional `-o` accepts the designated Markdown path. "
                "The JSON contains unrounded estimates, paired intervals, the per-page failure scores, input digests and source-code digests.",
                "```sh\npython3 exp_v2/compute_rebuttal_offline.py\n```",
                "[Machine-readable audit](rebuttal_offline_stats.json) · [Audit script](../../exp_v2/compute_rebuttal_offline.py) · "
                "[Published paper tables](master_paper_tables.json) · [Shield run summary](clearexit-v2-shield-01/summary_shield.md)"])
    return "\n\n".join(doc) + "\n"


def render_floor(doc, floor):
    doc.extend(["## Floor activation and distinct grids · Qwen3-VL-8B",
                "Each cell is **nominally below floor / native bypass**. The first count uses integer floor(b × N) < F. "
                "The second counts N ≤ F and is included in the first. DocVQA/ChartQA/OCRBench/TextVQA have "
                "80/24/32/24 pages. The planner uses ceil(b × N). Both predicates give the same classifications on this panel."])
    census = {(r["budget_pct"], r["floor"], r["dataset"]): r for r in floor["census"]}
    out = []
    for b, f in itertools.product((25, 35, 50), FLOORS[1:]):
        records = [census[b, f, ds] for ds in (*DATASETS, "all")]
        out.append([b, f, *(f"{r['nominal_below']} / {r['native_bypass']}" for r in records),
                    records[-1]["pixel_restores_excluding_bypass"]])
    doc.extend([table(["Budget %", "F", *DATASETS, "All", "Pixel actual raw K < F, N > F"], out),
                "The last column uses the recorded threshold-mask size. A nominal budget crossing and an actual PixelPrune "
                "restoration answer different questions. PixelPrune bypasses small pages and otherwise restores groups without "
                "reshaping the native raster. Its rectangular grid stays fixed on each page while mask membership and K can change.",
                "The following reconstruction connects the observed unsnapped F=0 plain resize with the observed snapped "
                "F=256 adaptive resize. F=64/96/128 use the same snapping as F=256. The last column counts ordered "
                "pairs of (resize height/width, PixelPrune native height/width)."])
    rows = []
    for b, rec in floor["grids"]["archived_endpoints"]["budgets"].items():
        for f, s in [*rec["by_floor"].items(), ("union", rec["across_floors"])]:
            rows.append([b, f, s["resize_hw"], s["pixel_hw"], s["pixel_K"], s["ordered_resize_pixel_hw_pairs"]])
    s = floor["grids"]["archived_endpoints"]["across_all_budgets_and_floors"]
    rows.append(["all", "union", s["resize_hw"], s["pixel_hw"], s["pixel_K"], s["ordered_resize_pixel_hw_pairs"]])
    doc.extend([table(["Budget %", "F", "Distinct resize grids", "Distinct PixelPrune grids", "Distinct PixelPrune K",
                       "Distinct grid pairs"], rows),
                "Holding snapping fixed across all five floors isolates how the floor changes geometry. Each entry below "
                "counts the union of distinct resize shapes. All three sweeps use the same raw threshold masks.",
                table(["Resize snapping convention", "25%", "35%", "50%", "Across all budgets"],
                      [[{"archived_endpoints": "Snap at positive F", "snap_always": "Always snap",
                         "snap_never": "Never snap"}[name],
                        *(m["budgets"][str(b)]["across_floors"]["resize_hw"] for b in (25, 35, 50)),
                        m["across_all_budgets_and_floors"]["resize_hw"]]
                       for name, m in floor["grids"].items()]),
                "Intermediate-floor grid counts are deterministic planner reconstructions. The archive supplies score and "
                "timing observations at the two deployed endpoints. [Grid rounding](../../exp_v2/litmus_suite.py) · "
                "[Budget targeting and mask restoration](../../exp_v2/shield_methods.py)"])


def render_power(doc, power):
    rows = power["interactions"]
    doc.extend(["## Paired interaction power · panel of 160",
                "The interaction is (method − adaptive resize) at 25% minus the same gap at 50%. Each term uses the same "
                "page and its method matches resize K at that budget. SD is the sample SD of the 160 within-page interactions. "
                "Two-sided 80%-power MDE uses (z₁₋α/₂ + z₀.₈) × SD / √160. This normal approximation uses the observed "
                "dispersion. The corrected columns use the most stringent step of each Holm family.",
                table(["Model", "Method", "Interaction pp [95% CI]", "Paired SD pp", "MDE .05 pp",
                       "MDE .05/6 pp", "MDE .05/75 pp", "Raw p", "Archived Holm 75", "Exploratory Holm 6"],
                      [[r["model"], r["contrast"].split(" − ")[0],
                        ci({"estimate": r["frozen"]["effect_pp"], "ci95": r["frozen"]["ci95_pp"]}),
                        num(r["paired_sd_pp"]["estimate"]), *(num(r["mde_pp"][k]["estimate"]) for k in ALPHAS),
                        *(f'{r["frozen"][key]:.6f}' for key in ("p_raw", "archived_p_holm_75", "p_holm_6_exploratory"))]
                       for r in rows]),
                "The full 75-test family includes five contrast types, three budget levels and their changes relative to "
                "50% at each model. All 75 recomputed score estimates, intervals, raw p-values and adjusted p-values agree "
                "with the archived tables. The focused six-test Holm adjustment is an **exploratory sensitivity analysis**.",
                "## TextVQA scoring sensitivity",
                f"With frozen predictions and the same answer normalization, ten-fold leave-one-annotator-out scoring changed "
                f"**{power['changed_textvqa_cells']}/{power['total_textvqa_cells']}** TextVQA arm–page scores. At one, two and three "
                "matching answers, the harness awards ⅓, ⅔ and 1. The ten-fold scores are 0.3, 0.6 and 0.9. The panel weights "
                "are 50% DocVQA, 15% ChartQA, 20% OCRBench and 15% TextVQA for every complete 160-page comparison.",
                table(["Model", "Method", "Frozen Δ pp", "LOO Δ pp [95% CI]", "LOO raw p", "LOO Holm 75", "LOO exploratory Holm 6"],
                      [[r["model"], r["contrast"].split(" − ")[0], num(r["frozen"]["effect_pp"]),
                        ci({"estimate": r["leave_one_out"]["effect_pp"], "ci95": r["leave_one_out"]["ci95_pp"]}),
                        *(f'{r["leave_one_out"][k]:.6f}' for k in ("p_raw", "p_holm_75", "p_holm_6_exploratory"))]
                       for r in rows]),
                "The leave-one-out adjustment uses all 75 newly computed p-values. The six-test sensitivity uses its own "
                "six newly computed p-values. The arm-level table keeps each metric’s successful-page denominator.",
                table(["Model", "Arm", "Panel n", "Frozen panel score", "LOO panel score", "Frozen TextVQA mean",
                       "LOO TextVQA mean", "Changed / 24"],
                      [[model["model"], f"`{a}`", v["panel_successes"]["n"],
                        *(num(v[pop][score]["estimate"], 5) for pop in ("panel_successes", "TextVQA")
                          for score in ("frozen_score", "loo_score")), v["changed"]]
                       for model in power["textvqa_by_model"].values() for a, v in model["arms"].items()]),
                "[Harness scoring](../../exp_v2/datasets_eval.py) · [Bundled ten-fold rule](../../third_party/PixelPrune/eval/vlmeval/dataset/utils/vqa_eval.py)"])


def render_checks(doc, j):
    ocr = j["ocrbench_bypass"]
    doc.extend(["## Offline bypass-only OCRBench",
                f"The policy routes {ocr['small_n']} prompts with N ≤ 256 to their measured full requests. "
                f"It uses the raw arm on the other {ocr['large_n']}. The reconstructed mean combines the selected "
                "request-wall measurements and omits any extra dispatch cost.",
                table(["Arm or policy", "Correct / 1,000", "Correct on small / 578", "Correct on larger / 422",
                       "Mean E2E ms [95% CI]"],
                      [[f"`{a}`", r["correct"], r["small_correct"], r["large_correct"], ci(r["mean_e2e_ms"])]
                       for a, r in ocr["arms"].items()]),
                table(["Policy minus reference", "Wins", "Losses", "Ties", "Δ score pp [95% CI]", "Δ mean E2E ms [95% CI]"],
                      [[f"`{r['left']}` − `{r['right']}`", r["wins"], r["losses"], r["ties"],
                        ci(r["delta_score_pp"]), ci(r["delta_mean_e2e_ms"])] for r in ocr["comparisons"]])])
    oom = j["qwen8_completion"]
    doc.extend(["## Qwen3-VL-8B completion and failure-conditioned scores",
                "Full returned a first token on 151/160 pages. All nine failures were large DocVQA pages. Each of the "
                "19 compressed arms completed 160/160. The 160-page score below assigns zero for each failure. "
                "Giving each failed request infinite time to first token makes the full arm’s unconditional p95 infinite. "
                "Every finite full-arm latency here uses its 151 successes.",
                table(["Arm", "Completed", "Score on 160", "Δ vs full on 160 pp [95% CI]", "Score on full’s 9 OOM",
                       "Score on common 151", "Mean E2E on 151 ms", "Paired Δ score on 151 pp [95% CI]",
                       "Paired Δ mean E2E on 151 ms [95% CI]", "151 score Holm p"],
                      [[f"`{a}`", f"{v['completed']}/160", num(v["score_zero_for_failure_160"]["estimate"], 5),
                        ci(v["delta_unconditional_vs_full_pp"]), num(v["score_on_9_full_oom"]["estimate"], 5) if a != "full" else "failed",
                        num(v["common_151"]["mean_score"]["estimate"], 5), num(v["common_151"][E2E]["mean"]["estimate"]),
                        ep(v["paired_151_vs_full"]["score"], 2, 100) if a != "full" else "reference",
                        ep(v["paired_151_vs_full"][E2E]) if a != "full" else "reference",
                        f'{v["paired_151_vs_full"]["score"]["p_holm"]:.5f}' if a != "full" else "—"]
                       for a, v in oom["arms"].items()]),
                "Each row below gives all compressed scores on that failed full request. Arms scoring 1 are represented by "
                "the count in column three. Column four names every exception and its actual score.",
                table(["Failed page", "Native N", "Compressed arms scoring 1 / 19", "Other scores"],
                      [[r["page_id"], r["original_tokens"], sum(s == 1 for s in r["scores"].values()),
                        ", ".join(f"`{a}` {s:g}" for a, s in r["scores"].items() if a != "full" and s != 1) or "all scored 1"]
                       for r in oom["failure_pages"]]),
                table(["Adaptive PixelPrune minus adaptive resize", "All 160 Δ mean ms [95% CI]", "Common 151 Δ mean ms [95% CI]"],
                      [[f"{r['budget_pct']}%", ep(r["all_160"][E2E]), ep(r["common_151"][E2E])]
                       for r in oom["pixel_minus_resize"]])])
    dev = j["p0_selector_devices"]
    doc.extend(["## P0 CPU and GPU selector timing",
                f"The first recorded image was `{dev['first_page']}`. Both devices used prepositioned tensors. "
                "The two thresholds were interleaved per image and CPU preceded GPU at each threshold. “First” denotes "
                "the first recorded image for that threshold. It already follows calibration, and positive τ follows "
                "the zero-threshold call. “Warm” covers calls 2–32 on different images. Bootstrapping the single first "
                "observation returns the same value on every draw.",
                table(["τ", "Calls", "n", "Device", "Mean ms", "Median ms", "p95 ms"],
                      [[format(t["tau"], ".14g"), s["subset"], s["n"], k[:-3].upper(),
                        *(num(s[k][stat]["estimate"], 3) for stat in STATS)]
                       for t in dev["thresholds"] for s in t["timings"] for k in ("cpu_ms", "gpu_ms")]),
                "At each threshold all 32 CPU/GPU mask equality flags are true and all 32 token counts agree. "
                "The P0 log omits per-device mask SHA-256 digests. The image SHA-256 identifies the input RGB. "
                "Paired GPU-minus-CPU intervals for all three statistics are in the JSON. "
                "[Timing log](clearexit-v2-shield-01/p0/selector_timing.json) · [Timing loop](../../exp_v2/shield_diagnostics.py)",
                "## Table 17 reverse replay",
                "Replay retrieves donor K from the same model’s matrix before the timed request. All arms receive the donor’s "
                "requested count. The table tests the realized count after grid rounding.",
                table(["Model", "Donor", "Replay arm", "Requested matches / 32", "Realized matches / 32", "Max absolute ΔK",
                       "Signed ΔK range"],
                      [[r["model"], f"`{r['donor']}`", f"`{r['arm']}`", r["requested_matches"], r["realized_matches"],
                        r["max_abs_token_discrepancy"], str(r["signed_K_error_range"])] for r in j["pixel_k_replay"]["rows"]])])
    att = j["internvl_attribution"]
    cached = att["archived_summary_rounded"]
    doc.extend(["## InternVL3 12-cell attribution",
                "The 96 pages comprise 80 DocVQA and 16 OCRBench images. The 12 interventions share the L5/L11 schedule and "
                "the scaler’s final K on every page. Layer-0 PreViT comparisons use the same page and K with a different schedule.",
                table(["Attribution cell", "Mean score [95% CI]", "Mean E2E ms [95% CI]", "Mean selector ms [95% CI]"],
                      [[f"`{a}`", ci(v["mean_score"], 4), ci(v["mean_e2e_ttft_ms"]), ci(v["mean_selector_ms"])]
                       for a, v in att["arms"].items()]),
                table(["Manifest-order comparison", "Δ score pp [95% CI]", "Δ mean E2E ms [95% CI]"],
                      [[("Exploratory · " if r["exploratory"] else "") + f"`{r['left']}` − `{r['right']}`",
                        ep(r["score"], 2, 100), ep(r[E2E])] for r in att["pairs_manifest_order"]]),
                f"The live report printed {num(cached['score_pp'])} pp [{num(cached['ci95_pp'][0])}, {num(cached['ci95_pp'][1])}] "
                f"and +{num(cached['e2e_ms'])} ms [{num(cached['ci95_e2e_ms'][0])}, {num(cached['ci95_e2e_ms'][1])}] "
                "for cached L5 with Sobel and anchors versus Sobel and anchors alone. The live report iterated an unsorted "
                "shard glob. The original filesystem order was unrecorded. Frozen manifest order reproduces both point "
                "estimates and gives the slightly different finite-resample endpoints above. Both intervals for the "
                "score cross zero. [Printed interval](clearexit-v2-shield-01/summary_shield.md) · [Live report traversal](../../exp_v2/shield_report.py)"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", nargs="?", const=MD, default=MD, type=Path,
                        help="Markdown report (fixed at results/overnight/rebuttal_offline_stats.md)")
    args = parser.parse_args()
    if Path(args.output).resolve() != MD or any(p.is_symlink() for p in (MD, JSON)):
        parser.error("The audit writes only its two designated output files in results/overnight.")
    document = build()
    payloads = [(JSON, json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"),
                (MD, render(document))]
    for path, payload in payloads:
        data = payload.encode("utf-8")
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        check(path.read_bytes() == data, f"Output verification failed for {path}")
        print(f"{paper.sha(data)}  {path.relative_to(ROOT)}")
    print("Audit checks passed.")


if __name__ == "__main__":
    main()
