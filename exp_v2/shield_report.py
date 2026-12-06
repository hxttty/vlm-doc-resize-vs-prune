"""Rebuild summaries from persisted observations and estimate cost from archived L4 timings."""

from collections import Counter, defaultdict
from functools import lru_cache
from statistics import fmean

import numpy as np

from .checkpoints import atomic, read
from .litmus_suite import ADDON, MAIN, NIGHT


def runtime_estimate(root):
    """Charge generation and CPU preparation separately; use Qwen4 strata for all model mixes."""
    from .shield_suite import MODEL, matrix_jobs, ocr_jobs

    @lru_cache(None)
    def rows(run, model, ds):
        out = {}
        for f in (root / run / model / ds).glob("predictions_*.json"):
            out.update(read(f))
        return out

    litmus = "clearexit-v2-litmus-01"
    if not rows(litmus, MAIN, "OCRBench"):
        return dict(available=False, reason="Requires local night-01 and litmus-01 timing shards")
    panel = {"tail": 48, "DocVQA": 32, "OCRBench": 32, "ChartQA": 24, "TextVQA": 24}
    methods = dict(
        full="full",
        clearexit="clearexit_eq_50",
        previt="previt_grad_50",
        geo_post="geoprune_50",
        geo_pre="geoprune_50",
        resize="naive_resize_adapt_50",
        pixel="pixelprune_tau_50",
    )

    @lru_cache(None)
    def history(model, stratum, kind, first=False):
        ds = "DocVQA" if stratum == "tail" else stratum
        ds_rows = rows(litmus, MAIN, ds)
        keys = [
            key
            for key, page in ds_rows.items()
            if ds != "DocVQA"
            or (page["naive_resize_adapt_50"]["original_tokens"] > 4096) == (stratum == "tail")
        ]
        mode = methods.get(kind, kind)
        is_litmus = mode.startswith(("pixelprune", "naive_resize"))
        if model != MAIN and (is_litmus or ds == "TextVQA"):
            # No 8B historical resize, PixelPrune or TextVQA arms. Transfer measured
            # latency ratios on a common model arm (ChartQA proxy for absent TextVQA).
            proxy = "ChartQA" if ds == "TextVQA" else stratum
            base = history(MAIN, stratum, kind, first)
            return base * history(model, proxy, "previt", first) / history(MAIN, proxy, "previt", first)
        source = rows(litmus if is_litmus else NIGHT, model, ds)
        if kind == "clearexit" and model in (MAIN, MODEL["p4"]):
            addon = "qwen3_4b_plateau_fair" if model == MAIN else "qwen3_8b_adapt"
            measured = rows(ADDON, addon, ds)
            if measured:
                mode = "clearexit_L5_adapt_50" if model == MAIN else "clearexit_L8_adapt_50"
                source = measured
        times = []
        for key in keys:
            cell = source.get(key, {}).get(mode, {})
            if cell.get("generation_wall_ms") is None:
                continue
            native = ds_rows[key]["pixelprune_tau0"]
            prep = cell.get("preprocess_ms", native["preprocess_ms"] - native["selector_ms"])
            times.append((cell["prefill_wall_ms"] if first else cell["generation_wall_ms"]) + prep)
        if not times:
            raise ValueError(f"Missing historical timings for {model}/{stratum}/{mode}")
        return fmean(times) / 1000

    def seconds(model, mix, kinds):
        return sum(n * sum(history(model, ds, k) for k in kinds) for ds, n in mix.items())

    def kind(arm):
        if arm.name.endswith("tau0"):
            return "pixelprune_tau0"
        if arm.kind == "resize" and not arm.floor:
            return "naive_resize_50"
        return arm.kind

    @lru_cache(None)
    def geometry_sample(model, stratum):
        ds = "DocVQA" if stratum == "tail" else stratum
        measured = rows(NIGHT, model, ds)
        if not measured:
            measured = rows(NIGHT, MAIN, ds)  # TextVQA geometry proxy.
        pages = []
        for key, page in measured.items():
            q4 = rows(litmus, MAIN, ds)[key]
            n4 = q4["naive_resize_adapt_50"]["original_tokens"]
            if ds == "DocVQA" and (n4 > 4096) != (stratum == "tail"):
                continue
            ref = page.get("previt_grad_50", {})
            if ref.get("score") is not None:
                pages.append((ref["original_tokens"], page, q4))
        return pages

    def budget_saving(model, mix):
        # Use only observed 50 -> 35 changes on above-floor images. Charge 25% as
        # 35%. Leave raw PixelPrune and selectors with no paired measurement at 50%.
        total = 0.0
        for ds, count in mix.items():
            pages = geometry_sample(model, ds)
            for b in (35, 25):
                savings = []
                for n, page, _ in pages:
                    hi, lo = (page.get("clearexit_eq_" + pct, {}) for pct in ("50", "35"))
                    dt = (
                        hi["prefill_wall_ms"] - lo["prefill_wall_ms"]
                        if hi.get("score") is not None and lo.get("score") is not None and n * b >= 25600
                        else 0
                    )
                    savings.append(dt / 1000)
                total += count * fmean(savings)
        return total

    minutes = {"p0": 18.0}  # calibration, probe, parity and model setup allowance
    counts = {"p0": 32}
    ocr = [kind(a) for a, _ in ocr_jobs()]
    minutes["p1"] = seconds(MAIN, {"OCRBench": 1000}, ocr) / 60
    # On the native plateau, full, adaptive resize and adaptive PixelPrune use
    # identical decoder inputs. All three have an independent timed prefill.
    samples = geometry_sample(MAIN, "OCRBench")
    saved_decode = sum(
        2 * (p["full"]["generation_wall_ms"] - p["full"]["prefill_wall_ms"])
        for n, p, _ in samples
        if n <= 256
    ) / len(samples)
    minutes["p1"] -= 1000 * saved_decode / 60000
    counts["p1"] = 1000 * len(ocr)
    for p in ("p2", "p3", "p4"):
        model = MODEL[p]
        arms = [kind(a) for a, _ in matrix_jobs(model)]
        total = seconds(model, panel, arms)
        count = 160 * len(arms)
        total -= budget_saving(model, panel)
        repeats = {"tail": 4, "DocVQA": 4, "OCRBench": 8, "ChartQA": 8, "TextVQA": 8}
        total += 9 * sum(
            n * max(history(model, ds, k, True) for k in ("resize", "clearexit")) for ds, n in repeats.items()
        )
        # The live dispatch is physically co-measured with the winning matrix arm.
        # Full has one matrix observation, so pay for both other budgets on small pages.
        for ds, n in panel.items():
            pages = geometry_sample(model, ds)
            total += (
                2
                * n
                * fmean(
                    (p["full"]["prefill_wall_ms"] + q["pixelprune_tau0"]["preprocess_ms"]) / 1000
                    if size <= 256 and p.get("full", {}).get("score") is not None
                    else 0
                    for size, p, q in pages
                )
            )
        count += 480 + 288
        if p == "p2":
            # The 32 OCR pages can reuse p1 measurements; reserve fresh controller clocks
            # because p1 observations did not pass through the frozen dispatch.
            total += 3 * 32 * history(MAIN, "OCRBench", "clearexit", True)
            total -= seconds(
                MAIN, {"OCRBench": 32}, [k for k in ocr if k not in ("clearexit", "previt", "geo_pre")]
            )
            total += seconds(model, {"tail": 80}, [kind(a) for a, _ in matrix_jobs(model, (50,), tail=True)])
            total += seconds(model, {"tail": 48, "DocVQA": 32}, ["geo_pre", "geo_post"])
            total += seconds(model, {"OCRBench": 128}, ["resize"] * 4)
            count += 480 + 160 + 512
        if p in ("p2", "p4"):
            total += seconds(
                model,
                {"tail": 4, "DocVQA": 4, "OCRBench": 8, "ChartQA": 8, "TextVQA": 8},
                ["resize", "clearexit"] * 2,
            )
            count += 128
        else:
            total += seconds(model, {"tail": 48, "DocVQA": 32, "OCRBench": 16}, ["clearexit"] * 12)
            count += 96 * 12
        minutes[p] = total / 60 + (5 if p in ("p3", "p4") else 0)
        counts[p] = count
    hours = sum(minutes.values()) / 60
    return dict(
        basis="night-01, add-on and litmus-01 L4 generation, prefill and input-preparation measurements; hot caches",
        assumptions=[
            "80 extra tail pages; three independent first-token repeats per model, page and budget.",
            "Shared live matrix observations, overlapping OCR rows and identical native continuations credited.",
            "50% timings proxy unmeasured budgets; above-floor ClearExit uses the observed 35% prefill delta for 35/25%.",
            "Separate >4096 DocVQA stratum; missing 8B arms scaled by measured PreViT ratios.",
            "18 min Qwen4 setup/probe/calibration; 5 min setup/knee/calibration per 8B.",
            "Stress case adds 20% to all phases. Cold downloads and Spot downtime are unbounded.",
        ],
        evaluations=counts,
        minutes={k: round(v, 1) for k, v in minutes.items()},
        estimated_hours=round(hours, 2),
        plus_20pct_hours=round(hours * 1.2, 2),
        ceiling_hours=7.5,
        headroom_minutes=round(450 - 60 * hours, 1),
    )


def num(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def controller_summary(pages, repeats):
    lines = []
    for b in (50, 35, 25):
        if repeats:
            cvs, spans = [], []
            for entry in pages.values():
                cells = [entry["cells"].get(f"controller_{b}_repeat{i}") for i in range(1, 4)]
                if any(c is None or c["error"] for c in cells):
                    continue
                times = [c["e2e_ttft_ms"] for c in cells]
                spans.append(max(times) - min(times))
                cvs.append(float(np.std(times, ddof=1)) / fmean(times))
            lines.append(
                f"- {b}% · {len(cvs)} pages with three live repeats · median within-page CV "
                f"{num(float(np.median(cvs)) * 100 if cvs else None, 1)}% · "
                f"median max–min TTFT {num(float(np.median(spans)) if spans else None, 1)} ms."
            )
        else:
            counts = Counter(
                entry["cells"][f"controller_{b}"].get("chosen_branch", "unrecorded")
                for entry in pages.values()
                if f"controller_{b}" in entry["cells"]
            )
            lines.append(f"- {b}% · " + ", ".join(f"{branch} {n}" for branch, n in sorted(counts.items())))
    return lines


def paired_interval(pages, terms):
    """Paired contrasts on independent frozen pages, preserving task and tail counts."""
    strata = defaultdict(list)
    for entry in pages:
        cells = [entry["cells"].get(name) for name, _ in terms]
        if any(c is None or c["error"] for c in cells):
            continue
        page = entry["page"]
        stratum = page["dataset"], page["dataset"] == "DocVQA" and page["native_qwen4_n"] > 4096
        strata[stratum].append(
            [
                sum(weight * c[metric] for c, (_, weight) in zip(cells, terms, strict=True))
                for metric in ("score", "e2e_ttft_ms")
            ]
        )
    n = sum(map(len, strata.values()))
    if not n:
        return 0, "—", "—"
    rng = np.random.default_rng(42)
    boot = np.zeros((10000, 2))
    point = np.zeros(2)
    for entries in strata.values():
        values = np.asarray(entries)
        boot += values[rng.integers(len(values), size=(len(boot), len(values)))].sum(axis=1)
        point += values.sum(axis=0)
    scale = np.array([100.0, 1.0]) / n
    lo, hi = np.quantile(boot * scale, [0.025, 0.975], axis=0)
    return n, *(f"{m:+.2f} [{l:+.2f}, {h:+.2f}]" for m, l, h in zip(point * scale, lo, hi, strict=True))


def matched_summary(folder, pages):
    from .shield_suite import MODEL, method_names

    cohort = folder.name
    model = MODEL[folder.parent.name]
    contrasts = []
    if cohort in ("matrix", "tail"):
        budgets = (50,) if cohort == "tail" else (50, 35, 25)
        for b in budgets:
            names = method_names(model, b)
            terms = [(names["clear"], 1), (names["adapt"], -1)]
            contrasts.append((f"ClearExit − adaptive resize, {b}%", pages, terms))
            if b != 50:
                base = method_names(model, 50)
                contrasts.append(
                    (
                        f"Change in ClearExit − resize, {b}% minus 50%",
                        pages,
                        terms + [(base["clear"], -1), (base["adapt"], 1)],
                    )
                )
    elif cohort == "geo_paired":
        contrasts.append(
            (
                "GeoPrune pre − post, matched K",
                pages,
                [("geoprune_pre_merger_matched_50", 1), ("geoprune_post_merger_matched_50", -1)],
            )
        )
    elif cohort == "factorial":
        for lo, hi in ((257, 512), (513, 1024)):
            group = [p for p in pages if lo <= p["page"]["native_qwen4_n"] <= hi]
            for label, terms in (
                ("Floor with snap off", [("resize_floor1_snap0", 1), ("resize_floor0_snap0", -1)]),
                ("Snap with floor off", [("resize_floor0_snap1", 1), ("resize_floor0_snap0", -1)]),
                (
                    "Floor × snap",
                    [
                        ("resize_floor1_snap1", 1),
                        ("resize_floor1_snap0", -1),
                        ("resize_floor0_snap1", -1),
                        ("resize_floor0_snap0", 1),
                    ],
                ),
            ):
                contrasts.append((f"{label}, N={lo}–{hi}", group, terms))
    elif cohort == "attribution":
        contrasts.append(
            (
                "Cached L5 − absent, Sobel and anchors enabled",
                pages,
                [("residual_cached_L5_sobel1_anchors1", 1), ("residual_absent_sobel1_anchors1", -1)],
            )
        )
    if not contrasts:
        return []
    lines = [
        "",
        "Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.",
        "",
        "| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for label, entries, terms in contrasts:
        n, quality, latency = paired_interval(entries, terms)
        lines.append(f"| {label} | {n} | {quality} | {latency} |")
    return lines


def summary(out, status):
    lines = [
        "# ClearExit shield",
        "",
        "| Part | Status | Scheduled | Live evaluations | Shared observations | Skipped dependencies | Failed | Live OOMs |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for part, info in sorted(status.items()):
        if part != "run":
            lines.append(
                f"| {part} | {info['status']} | {info.get('scheduled', 0)} | {info.get('attempted', 0)} | "
                f"{info.get('shared', 0)} | {info.get('skipped', 0)} | "
                f"{info.get('failed', 0)} | {info.get('oom', 0)} |"
            )
            if "error" in info:
                lines.append(f"\n{part} failed with {info['error']}\n")
    lines += [
        "",
        "TTFT is one wall clock from decoded RGB input to synchronized first-token logits. "
        "Preparation includes routing, resize, transfer and input selection. ViT and decoder times are "
        "inside model TTFT. Selector time inside a ViT exit is also inside ViT time. "
        "Peak allocated memory is measured through the synchronized first token. "
        "Controller requests verify the live execution signature, first token and realized K before "
        "reusing a scored decode. Joint matrix/controller observations share one measured clock. "
        "Threshold zero has no requested token budget.",
        "",
        "Calibration uses 22 DocVQA, 21 ChartQA and 21 TextVQA validation images. "
        "The complete OCRBench image set, legacy pages and both scored panels are excluded.",
    ]
    tail = read(out / "panels/index.json", {}).get("tail")
    if tail:
        lines += [
            "",
            f"DocVQA contributed {tail['panel_high']} high-resolution panel pages and "
            f"{tail['extra_found']}/80 additional unseen high-resolution pages.",
        ]
    selector = read(out / "p0/selector_timing.json")
    if selector:
        times = defaultdict(list)
        for page in selector.values():
            for tau, cell in page.items():
                times[tau].append(cell)
        lines += [
            "",
            "## Official selector wall time",
            "",
            "| τ | Pages | Exact masks | CPU ms | GPU ms |",
            "|---:|---:|---:|---:|---:|",
        ]
        for tau, cells in times.items():
            lines.append(
                f"| {tau} | {len(cells)} | {sum(c['exact_mask'] for c in cells)} | "
                f"{fmean(c['cpu_ms'] for c in cells):.2f} | {fmean(c['gpu_ms'] for c in cells):.2f} |"
            )
    for manifest in sorted(out.glob("p*/*/manifest.json")):
        folder = manifest.parent
        pages = {}
        for f in folder.glob("predictions_*.json"):
            pages.update(read(f))
        if not pages:
            continue
        groups = defaultdict(list)
        strata = defaultdict(list)
        for entry in pages.values():
            for name, cell in entry["cells"].items():
                groups[name].append((cell, entry["cells"].get("full")))
                if folder.name == "ocrbench":
                    subsets = ["official", entry["category"]]
                    subsets += [
                        k
                        for k in ("in_legacy_400", "in_fresh_600", "image_disjoint_from_legacy_400")
                        if entry["page"][k]
                    ]
                    for subset in subsets:
                        strata[subset, name].append(cell)
        lines += [
            "",
            f"## {folder.relative_to(out)}",
            "",
            "| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | "
            "Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, pairs in sorted(groups.items()):
            ok = [c for c, _ in pairs if c["score"] is not None]
            matched = [
                (c["score"], f["score"])
                for c, f in pairs
                if c["score"] is not None and f and f["score"] is not None
            ]
            times = [c["e2e_ttft_ms"] for c in ok]
            peak = max((c["peak_vram_mib"] for c in ok if c["peak_vram_mib"] is not None), default=None)
            retention = (
                sum(c["kept_tokens"] for c in ok) / sum(c["original_tokens"] for c in ok) if ok else None
            )
            lines.append(
                f"| {name} | {len(ok)}/{len(pairs)} | {num(fmean(c['score'] for c in ok) if ok else None)} | "
                f"{len(matched)} | {num(fmean(c for c, f in matched) if matched else None)} / "
                f"{num(fmean(f for c, f in matched) if matched else None)} | "
                f"{num(fmean(times) if times else None, 1)} / {num(np.percentile(times, 95) if times else None, 1)} | "
                f"{num(peak, 0)} | {num(fmean(c['kept_ratio'] for c in ok) if ok else None)} / {num(retention)} |"
            )
        if strata:
            lines += [
                "",
                "| OCRBench subset | Arm | Correct / prompts | Completed |",
                "|---|---|---:|---:|",
            ]
            for (subset, name), cells in sorted(strata.items()):
                ok = [c for c in cells if c["score"] is not None]
                lines.append(
                    f"| {subset} | {name} | {sum(int(c['score']) for c in ok)}/{len(cells)} | {len(ok)} |"
                )
        if folder.name in ("controller", "controller_repeats"):
            lines += ["", *controller_summary(pages, repeats=folder.name == "controller_repeats")]
        lines += matched_summary(folder, list(pages.values()))
        if folder.name == "attribution":
            lines += [
                "",
                "| Residual vs absent | Sobel | Anchors | Paired pages | Δ score | Δ E2E ms | Δ selector ms |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for mode in ("cached_L5", "recomputed"):
                for g in (0, 1):
                    for a in (0, 1):
                        suffix = f"_sobel{g}_anchors{a}"
                        pairs = [
                            (
                                r["cells"].get("residual_" + mode + suffix),
                                r["cells"].get("residual_absent" + suffix),
                            )
                            for r in pages.values()
                        ]
                        pairs = [
                            (c, base)
                            for c, base in pairs
                            if c and base and not c["error"] and not base["error"]
                        ]
                        delta = [
                            num(fmean(c[k] - base[k] for c, base in pairs) if pairs else None)
                            for k in ("score", "e2e_ttft_ms", "selector_ms")
                        ]
                        lines.append(f"| {mode} | {g} | {a} | {len(pairs)} | " + " | ".join(delta) + " |")
    atomic(out / "summary_shield.md", "\n".join(lines) + "\n")
