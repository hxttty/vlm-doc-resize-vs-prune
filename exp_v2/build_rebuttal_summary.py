#!/usr/bin/env python3
"""Aggregate the five frozen runs into the two rebuttal_master_summary files."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from exp_v2 import build_paper_stats as paper
from exp_v2 import compute_rebuttal_offline as offline
from exp_v2.checkpoints import atomic

OUT = ROOT / "results/overnight"
MD = OUT / "rebuttal_master_summary.md"
JSON = MD.with_suffix(".json")
REBUTTAL = "clearexit-v2-rebuttal-01"
FLOOR, ROOF = "r1_qwen8_floor", "r1_l4_roofline"
OPTIONAL_GPUS = ("t4", "v100")
BUDGETS = (25, 50)
FLOORS = (0, 64, 96, 128, 256)
RESIZE, PIXEL, RAW = "naive_resize_s32", "pixelprune_tau", "naive_resize_raw"
SCORE, MEAN, P95 = "score", "mean_e2e_ttft_ms", "p95_e2e_ttft_ms"
ENDPOINTS = (SCORE, MEAN, P95)
M4, M8 = "Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-8B-Instruct"
MODEL_NAMES = {M4: paper.DISPLAY[paper.Q4], M8: paper.DISPLAY[paper.Q8]}
RUNS = {**paper.RUN, "rebuttal": REBUTTAL}
COUNTS = ("scheduled", "attempted", "shared", "skipped", "scored", "failed", "oom", "unexpected_errors")
check = paper.check


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arm(operator, floor, budget):
    return f"{operator}_f{floor}_{budget}"


def contrast_requests():
    """Yield all requested directions, including steps also asked for as reference contrasts."""
    for budget in BUDGETS:
        for operator in (RESIZE, PIXEL):
            family = f"within_{operator}_{budget}"
            for use, pairs in (
                ("vs_F0", [(f, 0) for f in FLOORS[1:]]),
                ("vs_F256", [(f, 256) for f in FLOORS[1:-1]]),
                ("consecutive", [(b, a) for a, b in itertools.pairwise(FLOORS)]),
            ):
                for a, b in pairs:
                    yield family, use, budget, arm(operator, a, budget), arm(operator, b, budget)
    for budget in BUDGETS:
        for f, use in ((0, "snap_only"), (256, "snap_and_floor")):
            yield "snap32_vs_raw", use, budget, arm(RESIZE, f, budget), arm(RAW, 0, budget)
    for budget, f in itertools.product(BUDGETS, FLOORS):
        yield "matched_floor_operators", "matched_F", budget, arm(PIXEL, f, budget), arm(RESIZE, f, budget)


def floor_contrasts(rows, arms):
    plan = offline.EmpiricalDraws(rows)
    # An arm's p95 is re-estimated on the same 160 sampled pages as every other arm's.
    clocks = {a: plan.distribution(offline.vector(rows, a, paper.CLOCK)) for a in arms}
    requests = list(contrast_requests())
    tests = {}
    for family, _, _, left, right in requests:
        key = (family, *sorted((left, right)))
        if key in tests:
            continue
        test = paper.pair(rows, left, right, family)
        test[MEAN] = test.pop(paper.CLOCK)
        x, y = clocks[left], clocks[right]
        test[P95] = paper.endpoint(x[0][2] - y[0][2], x[1][:, 2] - y[1][:, 2])
        tests[key] = test
    sizes = paper.holm(tests.values())  # One two-sided hypothesis for a pair and its reverse.
    contrasts = []
    for family, use, budget, left, right in requests:
        test = tests[family, *sorted((left, right))]
        sign = 1 if test["terms"][left] == 1 else -1
        record = dict(family=family, comparison_set=use, budget_pct=budget, left=left, right=right, n=test["n"])
        for metric in ENDPOINTS:
            v = test[metric]
            ci = sorted(sign * value for value in v["ci95"])
            record[metric] = dict(delta=sign * v["delta"], ci95=ci, p_raw=v["p_raw"], p_holm=v["p_holm"],
                                  family_size=v["family_size"])
            if metric == SCORE:
                record[metric].update(delta_pp=100 * record[metric]["delta"], ci95_pp=[100 * x for x in ci])
        contrasts.append(record)
    return dict(contrasts=contrasts, holm_families=sizes, unique_pairs=len(tests),
                holm_below_0_05={m: sum(t[m]["p_holm"] < .05 for t in tests.values()) for m in ENDPOINTS})


def floor_summary(rows, names, saved):
    """Check page-local donors and reproduce the live runner's unrounded panel summary."""
    check(set(saved) == set(names), "Floor summary arm coverage differs from manifest")
    for row in rows:
        cells = row["cells"]
        check(cells.keys() == saved.keys(), f"Floor arm coverage at {paper.uid(row['page'])}")
        for a, c in cells.items():
            check(c["method"] == a and c["live_attempt"] != c["shared_observation"], f"Live/shared flags for {a}")
            check(paper.ok(c) and not c["oom"], f"Fixed 160-page inference requires a scored cell at {a}")
            check(0 <= c["score"] <= 1 and 0 < c["kept_tokens"] <= c["original_tokens"]
                  and math.isclose(c["kept_ratio"], c["kept_tokens"] / c["original_tokens"])
                  and all(math.isfinite(c[k]) and c[k] >= 0 for k in (paper.CLOCK, "peak_vram_mib")),
                  f"Invalid floor measurement for {a}")
            donor = cells[c["score_source"]]
            if c["shared_observation"]:
                check(c["shared_from"] == c["score_source"], f"Wrong shared score source for {a}")
            else:
                check(c["shared_from"] is None and c["score_source"] == a, f"Wrong live score source for {a}")
            check(donor["live_attempt"] and all(c[k] == donor[k] for k in
                  ("execution_signature", "prediction", "score", "kept_tokens", paper.CLOCK, "peak_vram_mib")),
                  f"Invalid donor for {a}")
    summary = {}
    for a in names:
        cells = [row["cells"][a] for row in rows]
        stats = paper.stats(rows, a)
        out = dict(n=stats["n"], mean_score=stats["score"], mean_e2e_ttft_ms=stats[MEAN],
                   p95_e2e_ttft_ms=stats[P95], median_e2e_ttft_ms=median(c[paper.CLOCK] for c in cells),
                   peak_mib=stats["peak_mib"], mean_kept=stats["mean_kept"], mean_retention=stats["mean_retention"],
                   pooled_retention=stats["pooled_retention"], live_count=sum(c["live_attempt"] for c in cells),
                   shared_count=sum(c["shared_observation"] for c in cells), oom_count=sum(c["oom"] for c in cells))
        expected = dict(scheduled=len(cells), paired_n=out["n"], live_attempts=out["live_count"],
                        shared=out["shared_count"], errors=len(cells)-out["n"], oom=out["oom_count"],
                        paired_mean_score=out["mean_score"], paired_mean_e2e_ttft_ms=out[MEAN],
                        paired_mean_kept_tokens=out["mean_kept"], floor_triggered=sum(c["floor_triggered"] for c in cells),
                        native_bypasses=sum(c["bypass_native_full"] for c in cells))
        check(expected == saved[a], f"Archived floor summary differs for {a}")
        summary[a] = out
    return summary


def reconcile_floor(rows, old):
    pairs = ((RAW, 0, "naive_resize"), (RESIZE, 256, "naive_resize_adapt"),
             (PIXEL, 0, "pixelprune_tau"), (PIXEL, 256, "pixelprune_adapt"))
    report = []
    for budget in BUDGETS:
        for op, f, prefix in pairs:
            a, b = arm(op, f, budget), f"{prefix}_{budget}"
            cells = [(r["cells"][a], old[paper.uid(r["page"])]["cells"][b]) for r in rows]
            counts = {k: sum(x[k] == y[k] for x, y in cells) for k in ("prediction", "score", "kept_tokens")}
            x, y = (np.array([c[j][paper.CLOCK] for c in cells]) for j in (0, 1))
            times = {}
            for metric, reducer in (("mean", np.mean), ("median", np.median), ("p95", lambda v: np.quantile(v, .95))):
                new, shield = float(reducer(x)), float(reducer(y))
                times[metric] = dict(rebuttal_ms=new, shield_ms=shield, delta_ms=new-shield)
            report.append(dict(rebuttal_arm=a, shield_arm=b, n=len(cells), identical_predictions=counts["prediction"],
                               identical_scores=counts["score"], identical_kept_tokens=counts["kept_tokens"],
                               identical_e2e_ttft=int(np.count_nonzero(x == y)), e2e_ttft_ms=times))
    fields = ("n", "identical_predictions", "identical_scores", "identical_kept_tokens", "identical_e2e_ttft")
    totals = {key: sum(r[key] for r in report) for key in fields}
    return dict(arms=report, totals=totals, exact_match=all(totals[k] == totals["n"] for k in fields[1:4]))


def build_floor(archive, master):
    part = archive.root / REBUTTAL / FLOOR
    manifest, meta = read(part / "manifest.json"), read(part / "meta.json")["identity"]
    old_manifest = archive.manifests["p4", "matrix"]
    check(meta == manifest["identity"] and meta["model"] == old_manifest["identity"]["model"] == M8
          and meta["model_revisions"][M8] == old_manifest["identity"]["revision"]
          and meta["part"] == FLOOR and meta["seed"] == paper.SEED, "Floor experiment identity mismatch")
    order = manifest["order"]
    rows = list(archive.predictions(part, order).values())
    pages = [r["page"] for r in rows]
    old = archive.books["p4", "matrix"]
    check(pages == archive.panels["panel_160"] and order == list(old) == list(map(paper.uid, pages))
          and paper.digest(pages) == manifest["pages_sha256"] == meta["pages_sha256"] == old_manifest["pages_sha256"]
          == master["provenance"]["panel_digests"]["digests"]["panel_160"], "Frozen panel or page order changed")
    for key, row in zip(order, rows, strict=True):
        paper.same_pages(row, old[key])
    strata = Counter(map(paper.stratum, pages))
    check(strata == dict(zip(paper.STRATA, (48, 32, 32, 24, 24), strict=True)), "Fixed panel strata changed")
    names = meta["arms"]
    requested = {a for *_, left, right in contrast_requests() for a in (left, right)}
    check(set(names) == requested and len(names) == 22, "Wrong floor arm design")
    arms = floor_summary(rows, names, read(part / "summary.json")["panel_160"])
    return dict(panel="panel_160", n=len(rows), pages_sha256=meta["pages_sha256"], strata=dict(strata),
                arms=arms, archived_arm_summaries_verified=len(arms), **floor_contrasts(rows, names),
                shield_p4_reconciliation=reconcile_floor(rows, old))


def optional_files(root, stem):
    paths = {gpu: root / REBUTTAL / gpu / f"{stem}_{gpu}.json" for gpu in OPTIONAL_GPUS}
    loaded = {gpu: p for gpu, p in paths.items() if p.is_file()}
    return loaded, dict(loaded=[gpu.upper() for gpu in loaded],
                        missing=[gpu.upper() for gpu in paths if gpu not in loaded])


def roof_curve(run, source, gpu, model, dtype, batch, rows, ks):
    rows = sorted(rows, key=lambda r: r["K"])
    by_k = {r["K"]: r for r in rows}
    check(len(rows) == len(by_k) and by_k.keys() <= set(ks), f"Duplicate or unexpected K in {source}/{model}/{batch}")
    measured = {}
    for k, r in by_k.items():
        ms = r.get("median_ms")
        if r.get("error") or r.get("oom"):
            check(ms is None, f"Failed roofline point has a median at K={k}")
            continue
        check(ms is not None and math.isfinite(ms) and ms > 0, f"Invalid roofline median at K={k}")
        if "times_ms" in r:
            check(len(r["times_ms"]) == r["iterations"] and median(r["times_ms"]) == ms, f"Event median at K={k}")
        measured[k] = ms
    base = measured.get(32)
    threshold = 1.05 * base if base is not None else None
    prefix = list(itertools.takewhile(measured.__contains__, ks))
    crossing = next((k for k in prefix if measured[k] > threshold), None)
    plateau = None
    if not prefix:
        status = "missing_baseline"
    elif crossing is None:
        plateau = prefix[-1]
        status = "no_crossing" if len(prefix) == len(ks) else "censored_at_gap"
    else:
        plateau = prefix[prefix.index(crossing) - 1]
        status = "crossed"
    sustained = None
    if base is not None:
        for k in reversed(ks):
            if k not in measured or measured[k] <= threshold:
                break
            sustained = k
    steps = {(a, b): 100 * (measured[b] / measured[a] - 1) for a, b in itertools.pairwise(ks)
             if a in measured and b in measured}
    jump = None
    if steps:
        a, b = max(steps, key=steps.get)
        jump = dict(K_from=a, K_to=b, jump_pct=steps[a, b])
    return dict(run=run, source=source, gpu=gpu, model=model, dtype=dtype, B=batch, status=status,
                K32_median_ms=base, threshold_ms=threshold, K_cross=crossing, K_plat=plateau, K_sustained=sustained,
                first_measured_crossing_K=next((k for k in measured if base is not None and measured[k] > threshold), None),
                K256_median_ms=measured.get(256), K256_over_K32=measured[256]/base if base and 256 in measured else None,
                K320_median_ms=measured.get(320), K352_median_ms=measured.get(352),
                step_320_to_352_pct=steps.get((320, 352)), max_step_jump=jump,
                missing_rows_K=[k for k in ks if k not in by_k], failed_K=[k for k in by_k if k not in measured],
                rows=rows)


def build_roofline(root, master):
    folder = root / REBUTTAL
    meta = read(folder / ROOF / "meta.json")["identity"]
    ks, batches = meta["K"], meta["B"]
    specs = {(M4, "bfloat16"), (M4, "float16"), (M8, "bfloat16")}
    check(meta["part"] == ROOF and meta["gpu_tag"] == "l4" and set(map(tuple, meta["model_dtypes"])) == specs
          and batches == [1, 2, 4] and ks == sorted(set(ks)) and ks[0] == 32, "Wrong R1 L4 roofline design")
    curves = []
    data = offline.archived(master, "roofline", "figure1_curves")
    knees = {(r["model"], r["B"]): r for r in offline.archived(master, "roofline", "knees")}
    groups = paper.group_rows(data, lambda r: (r["model"], r["batch_size"]))
    check(groups.keys() == knees.keys(), "Archived roofline group coverage")
    verified_knees = len(knees)
    for (model, batch), rows in groups.items():
        stage, part = {paper.DISPLAY[paper.Q4]: ("litmus", "roofline"), paper.DISPLAY[paper.IV]: ("shield", "p3"),
                       paper.DISPLAY[paper.Q8]: ("shield", "p4")}[model]
        env = master["provenance"]["environments"][stage]
        check(env["gpu"] == "NVIDIA L4", "Archived roofline GPU identity")
        curve = roof_curve(RUNS[stage], f"{stage}-01/{part}", "L4", model, env["dtype"].removeprefix("torch."),
                           batch, rows, ks)
        archived = knees[model, batch]
        check((curve["K_cross"], curve["K_plat"], curve["K32_median_ms"])
              == (archived["K_knee"], archived["last_plateau_K"], archived["baseline_median_ms"]),
              f"Archived knee differs for {model}/{batch}")
        curves.append(curve)
    options, availability = optional_files(root, "roofline")
    for gpu, path in {"l4": folder / ROOF / "roofline_l4.json", **options}.items():
        report = read(path)
        groups = paper.group_rows(report["rows"], lambda r: (r["model"], r["dtype"], r["batch_size"]))
        check(groups, f"Empty {gpu} roofline")
        if gpu == "l4":
            check(groups.keys() == {(m, d, b) for m, d in specs for b in batches}, "Missing L4 curve")
        logged = {(k["model"], k["dtype"], k["batch_size"]): k for k in report.get("knees", [])}
        if gpu == "l4" or logged:
            check(groups.keys() == logged.keys(), f"Incomplete logged knees for {gpu}")
        verified_knees += len(logged)
        for key, rows in sorted(groups.items()):
            model, dtype, batch = key
            curve = roof_curve(REBUTTAL, path.parent.name, gpu.upper(), MODEL_NAMES.get(model, model),
                               dtype, batch, rows, ks)
            if gpu == "l4":
                check(not curve["missing_rows_K"], f"Incomplete R1 L4 curve {key}")
            if key in logged:
                check(all(curve[f] == logged[key][f] for f in ("K_cross", "K_plat", "status"))
                      and curve["K32_median_ms"] == logged[key]["baseline_median_ms"], f"Logged knee differs for {key}")
            curves.append(curve)
    return dict(optional_gpus=availability, K_grid=ks, logged_knees_verified=verified_knees,
                archived_curve_table="master_paper_tables.json#roofline/figure1_curves",
                criterion="K_cross is the first sampled median strictly above 1.05 times the K=32 median. "
                          "A gap censors the first crossing. K_plat is its preceding K, or the last consecutive "
                          "measured K when no crossing is established. first_measured_crossing_K also looks past gaps.",
                sustained="K_sustained starts the earliest suffix of the K grid with a measured median above the "
                          "threshold at every point. A missing or failed point breaks the suffix.",
                steps="Percentage change is 100 times (next median / previous median - 1) on adjacent grid points "
                      "with timings. Ties for the largest increase use the earliest step.", curves=curves)


def selector_times(cells, plan):
    cpu, gpu = (plan.distribution([c[f"{device}_ms"] for c in cells]) for device in ("cpu", "gpu"))
    return dict(n=len(cells), cpu_ms=dict(zip(offline.STATS, map(float, cpu[0]), strict=True)),
                gpu_ms=dict(zip(offline.STATS, map(float, gpu[0]), strict=True)),
                gpu_minus_cpu_ms=offline.difference(gpu, cpu))


def mask_parity(tau, order, cells, l4_cells, references, reference_name):
    """The original p0 log has K and tensor equality. The image pack adds fresh L4 mask digests."""
    matches = Counter()
    mismatches = []
    for page, c, original in zip(order, cells, l4_cells, strict=True):
        baseline = original.get("gpu_mask_sha256")
        embedded = c.get("l4_mask_sha256")
        if embedded is not None:
            check(baseline in (None, embedded) and references.setdefault((page, tau), embedded) == embedded,
                  f"Conflicting L4 reference digests at {page}/{tau}")
        reference = baseline or embedded
        cpu, device = c.get("cpu_mask_sha256"), c.get("gpu_mask_sha256")
        for digest in (reference, cpu, device):
            check(digest is None or re.fullmatch(r"[0-9a-f]{64}", digest), f"Invalid mask SHA-256 at {page}/{tau}")
        if cpu is not None and device is not None:
            check(c["exact_mask"] == (cpu == device), f"Mask equality flag contradicts digests at {page}/{tau}")
        if None in (reference, cpu, device):
            continue
        both = cpu == device == reference
        matches.update(compared=1, cpu=cpu == reference, gpu=device == reference, both=both)
        if not both:
            mismatches.append(page)
        if "l4_mask_match" in c:
            check(c["l4_mask_match"] == (both and all(c[k] == original[k] for k in ("gpu_k", "cpu_k"))),
                  f"L4 replay flag contradicts mask or K at {page}/{tau}")
    n = matches["compared"]
    if n == 0:
        status = "unavailable"
    elif mismatches:
        status = "mismatch"
    else:
        status = "match" if n == len(order) else "partial"
    return dict(status=status, reference=reference_name, original_p0_hashes_available=all(
                    c.get("gpu_mask_sha256") is not None for c in l4_cells),
                compared=n, total=len(order), cpu_matches=matches["cpu"] if n else None,
                gpu_matches=matches["gpu"] if n else None, matches=matches["both"] if n else None,
                mismatch_pages=mismatches)


def build_selector(archive, master, audit):
    rows = archive.cohort("p0", "legacy")
    order = [paper.uid(r["page"]) for r in rows]
    frozen = audit["p0_selector_devices"]
    check(len(order) == 32 and order == frozen["page_order"], "Selector panel order differs from offline audit")
    taus = [str(r["tau"]) for r in frozen["thresholds"]]
    check(len(taus) == 2 and [round(float(t), 4) for t in taus] == [0.0, .2969], "Wrong selector thresholds")
    archived = defaultdict(dict)
    for r in offline.archived(master, "calibration", "selector_pages"):
        page, tau = r["page"], str(r["tau"])
        check(tau not in archived[page], f"Duplicate archived selector cell at {page}/{tau}")
        archived[page][tau] = {k: v for k, v in r.items() if k not in ("page", "stratum", "dataset", "tau")}
    check(list(archived) == order, "Archived selector panel order")
    path = archive.shield / "p0/selector_timing.json"
    l4 = read(path) if path.is_file() else archived
    check(list(l4) == order and all(l4[k] == archived[k] for k in order), "Raw/master selector rows differ")
    source = str(path.relative_to(archive.root)) if path.is_file() else "master_paper_tables.json#calibration/selector_pages"
    logs = [("L4", RUNS["shield"], source, "original shield-01/p0", [l4[k] for k in order])]
    options, availability = optional_files(archive.root, "selector_32")
    for gpu, path in options.items():
        data = read(path)
        records = data["rows"]
        check([r["call"] for r in records] == list(range(1, 33)) and [r["page"] for r in records] == order
              and all(c["image_sha256"] == r["page"]["image_sha256"] for c, r in zip(records, rows, strict=True)),
              f"{gpu} selector call order, page ID or RGB hash differs from shield p0")
        logs.append((gpu.upper(), REBUTTAL, str(path.relative_to(archive.root)), data["reference"],
                     [r["taus"] for r in records]))

    plans = {start: offline.EmpiricalDraws(rows[start:]) for start in (0, 1)}
    series, references = [], {}
    for gpu, run, source, reference, by_page in logs:
        check(all(set(r) == set(taus) for r in by_page), f"Selector threshold coverage for {gpu}")
        for t in taus:
            cells = [r[t] for r in by_page]
            check(all(math.isfinite(c[k]) and c[k] >= 0 for c in cells for k in ("cpu_ms", "gpu_ms")),
                  f"Invalid selector timing for {gpu}/{t}")
            item = dict(run=run, gpu=gpu, source=source, tau=float(t), n=len(cells),
                        exact_masks=sum(c["exact_mask"] for c in cells),
                        equal_k=sum(c["cpu_k"] == c["gpu_k"] for c in cells),
                        cold_call_1=dict(page=order[0], cpu_ms=cells[0]["cpu_ms"], gpu_ms=cells[0]["gpu_ms"]),
                        all_32=selector_times(cells, plans[0]), warm_31=selector_times(cells[1:], plans[1]),
                        mask_sha256_parity_vs_l4_p0=mask_parity(t, order, cells, [l4[k][t] for k in order],
                                                                references, reference))
            if gpu == "L4":
                old = next(r for r in frozen["thresholds"] if r["tau"] == float(t))
                check(item["exact_masks"] == old["exact_masks"] and item["equal_k"] == old["equal_kept_counts"],
                      "L4 mask/K counts differ from offline audit")
                for group in old["timings"]:
                    use = group["subset"]
                    if use == "first":
                        for dev in ("cpu_ms", "gpu_ms"):
                            offline.close(item["cold_call_1"][dev], group[dev]["mean"]["estimate"], "L4 first call")
                        continue
                    new = item[{"all": "all_32", "warm": "warm_31"}[use]]
                    for stat in offline.STATS:
                        for dev in ("cpu_ms", "gpu_ms"):
                            offline.close(new[dev][stat], group[dev][stat]["estimate"], "L4 selector " + stat)
                        for key in ("estimate", "ci95"):
                            offline.close(new["gpu_minus_cpu_ms"][stat][key], group["gpu_minus_cpu_ms"][stat][key],
                                          f"L4 {use} GPU minus CPU {stat} {key}")
            series.append(item)
    return dict(optional_gpus=availability, original_p0_source=logs[0][2], frozen_page_order=order,
                protocol="Call 1 is the first recorded image per threshold after calibration. CPU precedes GPU at "
                         "each threshold, with tensors prepositioned. Calls 2–32 use the remaining 31 images.",
                mask_reference="Shield p0 records tensor equality and both K values. The optional replay logs carry "
                               "per-device SHA-256 digests and fresh L4 reference digests for the same p0 images.",
                l4_offline_statistics_verified=True, thresholds=series)


def manifest_inventory(folder):
    """Count physical archive files once, recording checksum manifests and their unique payloads separately."""
    files = {p for p in folder.rglob("*") if p.is_file() and
             all(not part.startswith(".") for part in p.relative_to(folder).parts)}
    manifests = sorted(p for p in files if p.name == "checksums.sha256")
    covered, parts = set(), {}
    for path in manifests:
        listed = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
            check(entry, f"Malformed checksum entry in {path}")
            expected, name = entry.groups()
            target = path.parent / name
            check(Path(name).name == name and target in files and target not in listed and target != path,
                  f"Invalid or duplicated checksum path {target}")
            check(file_sha(target) == expected, f"Checksum mismatch for {target}")
            listed.add(target)
        eligible = {p for p in files if p.parent == path.parent and p.name not in ("checksums.sha256", "status.json", "run.log")}
        check(listed == eligible, f"Checksum manifest coverage differs in {path.parent}")
        parts[str(path.relative_to(folder))] = dict(sha256=file_sha(path), payload_files=len(listed))
        covered.update(listed)
    return files, covered, parts


def verify_master_hashes(archive, master, audit):
    expected = master["provenance"]["input_sha256"]
    check(all(expected.get(k) == v for k, v in audit["provenance"]["verified_input_sha256"].items()),
          "Offline and master input digests disagree")
    verified, missing = set(), []
    fallback = archive.shield / "p0/selector_timing.json"
    for name, digest in expected.items():
        path = archive.root / name
        if path == fallback and not path.exists():
            missing.append(name)  # The master table retains every individual call in frozen order.
            continue
        actual = archive.hashes.get(name) or file_sha(path)
        check(actual == digest, f"Master input checksum mismatch for {name}")
        verified.add(path)
    return verified, missing


def provenance(archive, master, audit, floor, roof, selector):
    root = archive.root
    master_files, missing = verify_master_hashes(archive, master, audit)
    saved = {r["run"]: r for r in offline.archived(master, "audit", "runs")}
    runs = []
    for short, run in RUNS.items():
        folder = root / run
        files, covered, manifests = manifest_inventory(folder)
        pinned = files & master_files
        manifest_paths = {folder / name for name in manifests}
        payloads = (covered | pinned) - manifest_paths
        file_counts = dict(archive_files=len(files), prediction_shards=sum(p.match("predictions_*.json") for p in files),
                           checksum_manifests=len(manifests), checksum_payload_files=len(covered),
                           master_verified_files=len(pinned), verified_payload_files=len(payloads),
                           other_files=len(files - payloads - manifest_paths))
        if short == "rebuttal":
            check(all(f"{part}/checksums.sha256" in manifests for part in (ROOF, FLOOR)), "Missing R1 checksum manifest")
            arms = list(floor["arms"].values())
            n = floor["n"] * len(arms)
            scored = sum(s["n"] for s in arms)
            oom = sum(s["oom_count"] for s in arms)
            counts = dict(scheduled=n, attempted=sum(s["live_count"] for s in arms), shared=sum(s["shared_count"] for s in arms),
                          skipped=0, scored=scored, failed=n-scored, oom=oom, unexpected_errors=n-scored-oom)
            status = read(folder / "status_l4.json")["status"]
        else:
            counts = {k: sum(v[k] for (r, _, _), v in archive.tallies.items() if r == short) for k in COUNTS}
            status = archive.status[short]["status"]
            check(status == saved[run]["status"] and all(counts[k] == saved[run][k] for k in COUNTS),
                  f"Prediction shards and archived totals differ for {run}")
        check(counts["scheduled"] == counts["scored"] + counts["failed"] ==
              counts["attempted"] + counts["shared"] + counts["skipped"], f"VLM accounting for {run}")
        points = [r for c in roof["curves"] if c["run"] == run for r in c["rows"]]
        pairs = sum(s["n"] for s in selector["thresholds"] if s["run"] == run)
        runs.append(dict(run=run, wrapper_status=status, vlm_cells=counts,
                         roofline=dict(points=len(points), timed=sum(r["median_ms"] is not None for r in points),
                                       oom=sum(bool(r.get("oom")) for r in points)),
                         selector_replay=dict(image_threshold_pairs=pairs, cpu_calls=pairs, gpu_calls=pairs,
                                              device_calls=2*pairs),
                         files=file_counts, checksum_details=manifests,
                         master_archive_file_count=saved[run]["files"] if run in saved else None))
    totals = {section: {k: sum(r[section][k] for r in runs) for k in runs[0][section]}
              for section in ("vlm_cells", "roofline", "selector_replay", "files")}
    return dict(runs=runs, totals=totals,
                units="VLM cells are archived arm–prompt entries, including shared observations and first-token "
                      "repeats. Each decoder point is one model/dtype/batch/K setting. Each selector image/threshold "
                      "pair contributes one CPU and one GPU call. Calibration and glyph probes are outside these counts.",
                inventory="Archive files are regular files under the five run directories, excluding hidden paths. "
                          "Verified payloads are the union of master-pinned files and files in SHA-256 manifests. "
                          "Each checksum manifest and each remaining file is counted once.",
                master_file="master_paper_tables.json",
                master_sha256=audit["provenance"]["master_sha256"], offline_file="rebuttal_offline_stats.json",
                offline_sha256=file_sha(root / "rebuttal_offline_stats.json"), missing_master_inputs=missing,
                legacy_run_tallies_verified=len(saved), shield_p4_status=archive.parts["p4"]["status"])


def build(root=OUT):
    master, audit = (read(root / name) for name in ("master_paper_tables.json", "rebuttal_offline_stats.json"))
    check(file_sha(root / "master_paper_tables.json") == audit["provenance"]["master_sha256"], "Offline/master linkage")
    check((paper.SEED, paper.DRAWS) == (42, 10000) and all((x["seed"], x["draws"]) == (paper.SEED, paper.DRAWS)
          for x in (master["bootstrap"], audit["method"])), "Bootstrap settings differ from the archives")
    archive = paper.Archive(root).load()
    floor = build_floor(archive, master)
    roof = build_roofline(root, master)
    selector = build_selector(archive, master, audit)
    return dict(schema="clearexit.rebuttal-master-summary.v1",
                method=dict(seed=paper.SEED, draws=paper.DRAWS, generator="NumPy PCG64", quantiles="linear",
                            confidence="Pointwise 95% percentile intervals at 0.025 and 0.975.",
                            sampling="Paired pages in frozen manifest order. Each stratum retains its size. "
                                     "Strata consume the random stream in order of first appearance.",
                            p_raw="(1 + count(abs(draw - delta) >= abs(delta) - 1e-12)) / (10000 + 1).",
                            holm="Two-sided step-down within each named family and endpoint. Each budget/operator "
                                 "has nine distinct within-floor pairs. Both budgets share four snap/raw tests and "
                                 "ten matched-operator tests. Repeated and reversed pairs count once in each family.",
                            direction="Left minus right. Signed score differences use the 0–1 score scale and "
                                      "percentage points (100 × Δ score). "
                                      "Mean and p95 TTFT differences subtract the two arm statistics in milliseconds."),
                r1_qwen8_floor=floor, roofline_comparison=roof, cross_gpu_selector=selector,
                provenance_5runs=provenance(archive, master, audit, floor, roof, selector),
                determinism=dict(builds=2, comparison="The CLI compares the complete UTF-8 bytes and SHA-256 of both "
                                 "files across two builds before writing them, then verifies the digests on disk."))


def availability(section, name):
    states = section["optional_gpus"]
    sentences = []
    for status, gpus in states.items():
        if gpus:
            verb = "is" if len(gpus) == 1 else "are"
            noun = "file" if len(gpus) == 1 else "files"
            sentences.append(f"The optional {name} {noun} for {' and '.join(gpus)} {verb} {status}.")
    return " ".join(sentences)


def headlines(doc):
    floor, roof, sel, prov = (doc[k] for k in (FLOOR, "roofline_comparison", "cross_gpu_selector", "provenance_5runs"))
    total = prov["totals"]
    vlm, files = total["vlm_cells"], total["files"]
    new = prov["runs"][-1]["vlm_cells"]
    sig = floor["holm_below_0_05"]
    yield (f"The Qwen8 sweep covers {len(floor['arms'])} arms on {floor['n']} pages. All {new['scored']:,} cells "
           f"scored across {new['attempted']:,} live attempts and {new['shared']:,} shared observations, with "
           f"{new['oom']} OOMs. All {floor['archived_arm_summaries_verified']} panel summaries reproduce.")
    yield (f"The {len(floor['contrasts'])} requested rows cover {floor['unique_pairs']} distinct arm pairs. "
           f"Holm p < 0.05 for {sig[SCORE]} score, {sig[MEAN]} mean TTFT and {sig[P95]} p95 TTFT differences.")
    pairs = {(r["left"], r["right"]): r for r in floor["contrasts"]}
    for left_op, lf, right_op, rf, label in (
        (RESIZE, 256, RESIZE, 0, "Snap32 resize, F=256 minus F=0"),
        (PIXEL, 256, PIXEL, 0, "PixelPrune, F=256 minus F=0"),
        (RESIZE, 0, RAW, 0, "Snap32 minus raw resize at F=0"),
        (PIXEL, 256, RESIZE, 256, "PixelPrune minus snap32 resize at F=256"),
    ):
        effects = []
        for b in BUDGETS:
            r = pairs[arm(left_op, lf, b), arm(right_op, rf, b)]
            effects.append(f"{r[SCORE]['delta_pp']:+.2f} pp and {r[MEAN]['delta']:+.2f} ms at {b}%")
        yield f"{label} changes score and mean TTFT by {' and by '.join(effects)}."
    recon = floor["shield_p4_reconciliation"]
    t = recon["totals"]
    shifts = [r["e2e_ttft_ms"]["mean"]["delta_ms"] for r in recon["arms"]]
    yield (f"Across {t['n']:,} shield-p4 comparisons, {t['identical_predictions']:,} predictions, "
           f"{t['identical_scores']:,} scores and {t['identical_kept_tokens']:,} kept-token counts agree exactly. "
           f"{t['identical_e2e_ttft']} clocks are identical. Per-arm mean TTFT shifts span "
           f"{min(shifts):+.2f} to {max(shifts):+.2f} ms (rebuttal minus shield).")
    c = next(c for c in roof["curves"] if c["source"] == ROOF and c["model"] == MODEL_NAMES[M4]
             and c["dtype"] == "bfloat16" and c["B"] == 1)
    new_l4_points = sum(len(c["rows"]) for c in roof["curves"] if c["source"] == ROOF)
    yield (f"The {len(roof['curves'])} decoder curves cover {total['roofline']['points']} points "
           f"({total['roofline']['timed']} timed, {total['roofline']['oom']} OOM), including {new_l4_points} "
           f"new L4 points. On the new L4 Qwen4 BF16 B=1 curve, K crosses at {c['K_cross']} and stays above "
           f"threshold from {c['K_sustained']}. "
           f"All {roof['logged_knees_verified']} logged knees reproduce. {availability(roof, 'roofline')}")
    for s in sel["thresholds"]:
        parity = s["mask_sha256_parity_vs_l4_p0"]
        yield (f"At τ={s['tau']:.4f} on {s['gpu']}, mean selector time (GPU minus CPU) is "
               f"{offline.ci(s['all_32']['gpu_minus_cpu_ms']['mean'])} ms for all 32 and "
               f"{offline.ci(s['warm_31']['gpu_minus_cpu_ms']['mean'])} ms for warm 31 (95% CI). "
               f"CPU/GPU exact masks {s['exact_masks']}/{s['n']}, equal K {s['equal_k']}/{s['n']}, "
               f"L4 SHA-256 parity {parity['status']}.")
    yield (f"The L4 selector statistics reproduce the offline audit. {availability(sel, 'selector')} "
           f"Five runs contain {vlm['scheduled']:,} VLM cells, {vlm['attempted']:,} live attempts, "
           f"{vlm['shared']:,} shared, {vlm['scored']:,} scored, {vlm['oom']} OOMs and "
           f"{vlm['unexpected_errors']} unexpected errors. Selector-only timing contributed "
           f"{total['selector_replay']['device_calls']} device calls.")
    yield (f"The four archived VLM tallies reconcile. The inventory counts {files['archive_files']:,} files. "
           f"SHA-256 checks cover {files['master_verified_files']:,} master inputs and "
           f"{files['checksum_payload_files']} payloads in {files['checksum_manifests']} manifests.")
    yield "Both generated files passed byte-for-byte and SHA-256 comparison across two builds."


def render_floor(doc, f):
    out = ["## r1_qwen8_floor",
           "The frozen panel strata in resampling order are " + ", ".join(f"{k} ({v})" for k, v in f["strata"].items()) + ".",
           "Peak is the largest recorded peak_vram_mib for the arm. Mean retention averages page K/N. "
           "Pooled retention is ΣK/ΣN.",
           offline.table(["Arm", "n", "Mean score", "TTFT mean ms", "TTFT p95 ms", "TTFT median ms", "Peak MiB",
                          "Mean K", "Mean K/N", "Pooled K/N", "Live", "Shared", "OOM"],
                         [[a, v["n"], f'{v["mean_score"]:.6f}', *(offline.num(v[k], 3) for k in
                           (MEAN, P95, "median_e2e_ttft_ms", "peak_mib", "mean_kept")),
                           f'{v["mean_retention"]:.6f}', f'{v["pooled_retention"]:.6f}',
                           v["live_count"], v["shared_count"], v["oom_count"]] for a, v in f["arms"].items()]),
           "### Paired contrasts",
           f"B = {doc['method']['draws']:,}, seed = {doc['method']['seed']}, NumPy PCG64. "
           + " ".join(doc["method"][k] for k in ("sampling", "confidence", "direction", "holm")),
           "The raw two-sided bootstrap p-value is `" + doc["method"]["p_raw"].rstrip(".") +
           "`. The p columns give raw / Holm-adjusted values. All intervals use linear interpolation."]
    for family, group in itertools.groupby(f["contrasts"], key=lambda r: r["family"]):
        rows = list(group)
        out.append(f"#### {family} · {rows[0][SCORE]['family_size']} hypotheses per endpoint")
        table = []
        for r in rows:
            vals = [r["comparison_set"], r["left"], r["right"], r["n"], offline.ep(r[SCORE], 5)]
            for m in ENDPOINTS:
                v = r[m]
                vals += [offline.ep(v, 3, 100 if m == SCORE else 1), f'{v["p_raw"]:.6f} / {v["p_holm"]:.6f}']
            table.append(vals)
        out.append(offline.table(["Set", "Left arm", "Right arm", "n", "Δ score [95% CI]", "Δ pp [95% CI]",
                                  "Score p", "Δ mean ms [95% CI]", "Mean p", "Δ p95 ms [95% CI]", "p95 p"], table))
    recon = f["shield_p4_reconciliation"]
    out += ["### Shield-01 p4 matrix reconciliation",
            "All joins use the frozen page identity, image SHA-256, question and answers. Times give rebuttal / shield / "
            "signed difference in ms. Each difference subtracts the corresponding session statistic.",
            offline.table(["Rebuttal arm", "Shield arm", "Paired n", "Identical predictions", "Identical scores",
                           "Identical K", "Identical TTFT", "Mean ms", "Median ms", "p95 ms"],
                          [[r["rebuttal_arm"], r["shield_arm"], r["n"], r["identical_predictions"], r["identical_scores"],
                            r["identical_kept_tokens"], r["identical_e2e_ttft"],
                            *[" / ".join(offline.num(v[k], 3) for k in ("rebuttal_ms", "shield_ms", "delta_ms"))
                              for v in r["e2e_ttft_ms"].values()]] for r in recon["arms"]])]
    return out


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:z.4f}"
    if isinstance(value, list):
        return ", ".join(display(v) for v in value)
    return str(value).replace("|", "&#124;").replace("\n", " ")


def render_roofline(roof):
    out = ["## roofline_comparison", availability(roof, "roofline"),
           " ".join(roof[k] for k in ("criterion", "sustained", "steps"))]
    table = []
    for c in roof["curves"]:
        jump = c["max_step_jump"]
        values = [c[k] for k in ("source", "gpu", "model", "dtype", "B", "K32_median_ms", "K_cross", "K_plat",
                                  "K_sustained", "K256_median_ms", "K256_over_K32", "K320_median_ms",
                                  "K352_median_ms", "step_320_to_352_pct")]
        maximum = f"{jump['K_from']} → {jump['K_to']} ({jump['jump_pct']:+.2f}%)" if jump else None
        table.append([display(v) for v in [*values, maximum, c["status"]]])
    out.append(offline.table(["Source", "GPU", "Model", "Dtype", "B", "K32 median ms", "K_cross", "K_plat",
                              "K_sustained", "K256 median ms", "K256/K32", "K320 median ms", "K352 median ms",
                              "320→352 %", "Maximum step", "Crossing"], table))
    out.append("### Full curve rows")
    for c in roof["curves"]:
        label = f"{c['source']} · {c['gpu']} · {c['model']} · {c['dtype']} · B={c['B']}"
        keys = dict.fromkeys(["K", "median_ms", *(k for r in c["rows"] for k in r if k not in ("model", "dtype", "batch_size"))])
        out += [f"<details><summary>{label}</summary>",
                offline.table(keys, [[display(r.get(k)) for k in keys] for r in c["rows"]])]
        if c["failed_K"] or c["missing_rows_K"]:
            out.append(f"Failed K values {c['failed_K']}. Missing K values {c['missing_rows_K']}. "
                       f"The first measured crossing allowing gaps is {display(c['first_measured_crossing_K'])}.")
        out.append("</details>")
    return out


def render_selector(sel):
    out = ["## cross_gpu_selector", " ".join((sel["protocol"], sel["mask_reference"])),
           f"{availability(sel, 'selector')} The L4 calls come from `{sel['original_p0_source']}`. "
           "All-32 and warm-31 intervals resample paired pages within their frozen task/resolution strata.",
           "CPU and GPU columns give mean / median / p95 in ms. Paired columns subtract the two device statistics "
           "within each resample. The threshold retains its archived precision."]
    first, times, masks = [], [], []
    for s in sel["thresholds"]:
        gpu, tau, cold = s["gpu"], s["tau"], s["cold_call_1"]
        first.append([gpu, tau, cold["page"], display(cold["cpu_ms"]), display(cold["gpu_ms"])])
        for group in ("all_32", "warm_31"):
            v = s[group]
            times.append([gpu, tau, group, v["n"],
                          *[" / ".join(display(v[d][k]) for k in offline.STATS) for d in ("cpu_ms", "gpu_ms")],
                          *[offline.ci(v["gpu_minus_cpu_ms"][k], 3) for k in offline.STATS]])
        p = s["mask_sha256_parity_vs_l4_p0"]
        masks.append([gpu, tau, f"{s['exact_masks']}/{s['n']}", f"{s['equal_k']}/{s['n']}", p["reference"],
                      p["status"], f"{p['compared']}/{p['total']}", display(p["cpu_matches"]), display(p["gpu_matches"]),
                      display(p["matches"]), ", ".join(p["mismatch_pages"]) or "—"])
    out += ["### Call 1", offline.table(["GPU", "τ", "First image", "CPU ms", "GPU ms"], first),
            "### All and warm calls", offline.table(["GPU", "τ", "Calls", "n", "CPU ms", "GPU ms",
            "Δ mean ms [95% CI]", "Δ median ms [95% CI]", "Δ p95 ms [95% CI]"], times),
            "### Mask and token-count parity", offline.table(["GPU", "τ", "Exact masks", "Equal K", "L4 reference",
            "SHA-256 parity", "Comparable / total", "CPU matches", "GPU matches", "Both match", "Mismatched pages"], masks)]
    return out


def render_provenance(prov):
    runs = prov["runs"]
    rows = [*runs, dict(run="Total", wrapper_status="—", master_archive_file_count=None, **prov["totals"])]
    out = ["## provenance_5runs", prov["units"],
           offline.table(["Run", "Wrapper", "Scheduled", "Attempted", "Shared", "Skipped", "Scored", "Failed",
                          "OOM", "Unexpected errors", "Roofline points", "Timed", "Roofline OOM",
                          "Image × τ pairs", "CPU calls", "GPU calls", "Device calls"],
                         [[r["run"], r["wrapper_status"], *[r["vlm_cells"][k] for k in COUNTS],
                           *[r["roofline"][k] for k in ("points", "timed", "oom")],
                           *[r["selector_replay"][k] for k in ("image_threshold_pairs", "cpu_calls", "gpu_calls",
                                                               "device_calls")]] for r in rows]),
           f"The rebuttal wrapper status covers L4. Shield p4 recorded `{prov['shield_p4_status']}`. "
           "The night wrapper recorded a failed exit and its archived Qwen8 stage is partial.",
           "### Archive files and SHA-256 checks", prov["inventory"],
           offline.table(["Run", "Files on disk", "Master snapshot files", "Prediction shards", "SHA manifests",
                          "Manifest payloads", "Master-pinned verified", "Distinct verified payloads", "Other files"],
                         [[r["run"], r["files"]["archive_files"], display(r["master_archive_file_count"]),
                           *[r["files"][k] for k in ("prediction_shards", "checksum_manifests", "checksum_payload_files",
                                 "master_verified_files", "verified_payload_files", "other_files")]] for r in rows]),
           offline.table(["Checksum manifest", "Verified payload files", "Manifest SHA-256"],
                         [[f"{r['run']}/{name}", v["payload_files"], v["sha256"]] for r in runs
                          for name, v in r["checksum_details"].items()]),
           f"The offline audit pins the master tables SHA-256 `{prov['master_sha256']}`. "
           f"The offline audit file has SHA-256 `{prov['offline_sha256']}`. "
           f"The number of master input files absent from disk is {len(prov['missing_master_inputs'])}."]
    if prov["missing_master_inputs"]:
        out.append("The master tables supply the rows for " + ", ".join(prov["missing_master_inputs"]) + ".")
    return out


def render(doc):
    parts = ["# Rebuttal master summary", "\n".join("- " + line for line in headlines(doc)),
             *render_floor(doc, doc[FLOOR]), *render_roofline(doc["roofline_comparison"]),
             *render_selector(doc["cross_gpu_selector"]), *render_provenance(doc["provenance_5runs"])]
    return "\n\n".join(parts) + "\n"


def serialize(doc):
    return {JSON: json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", MD: render(doc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, nargs="?", const=MD, default=MD, metavar="MARKDOWN",
                        help="Markdown report (fixed at results/overnight/rebuttal_master_summary.md)")
    args = parser.parse_args()
    if args.output.resolve() != MD or any(p.is_symlink() for p in (JSON, MD)):
        parser.error("Use the designated rebuttal_master_summary.md output path.")
    doc = build()
    outputs = serialize(doc)
    paper.page_draws.cache_clear()
    repeat = serialize(build())
    digests = {}
    for path, content in outputs.items():
        first, second = content.encode("utf-8"), repeat[path].encode("utf-8")
        digests[path] = paper.sha(first)
        check(first == second and digests[path] == paper.sha(second), f"Two builds differ for {path}")
    for path, content in outputs.items():
        atomic(path, content)
        check(file_sha(path) == digests[path], f"Output verification failed for {path}")
        print(f"{digests[path]}  {path.relative_to(ROOT)}")
    for line in headlines(doc):
        print(line)


if __name__ == "__main__":
    main()
