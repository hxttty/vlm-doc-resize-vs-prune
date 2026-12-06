#!/usr/bin/env python3
"""Paired score and model-TTFT inference from read-only exp_v2 prediction shards."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import binomtest

if __package__:
    from . import analyze_results as clean
else:
    import analyze_results as clean


REFERENCES = ("clearexit_eq_50", "clearexit_adapt_50", "clearexit_L5_adapt_50")
BINARY = {"OCRBench", "ChartQA", *clean.MC}
BUCKETS = ("all", "<=256", ">256")
POOLS = ("macro", "micro", "binary_micro")
FORMAT = "clearexit-paired-stats-v1"


def load_runs(runs):
    stages, configs = {}, {}
    for run in runs:
        manifests = sorted(run.glob("*/*/manifest.json"))
        if not manifests:
            raise ValueError(f"No stage/benchmark manifests in {run}")
        for path in manifests:
            folder = path.parents[1]
            if folder not in configs:
                config = folder / "configuration.json"
                configs[folder] = clean.read(config) if config.is_file() else {}
            family = next((f for f in clean.FAMILIES if folder.name == f or folder.name.startswith(f + "_")),
                          folder.name)
            names = [m["name"] for m in configs[folder].get("methods", [])]
            src = clean.load_source(path, folder.name, family, names)
            stages.setdefault(folder, {})[src.dataset] = src
    return stages, configs


def method_sources(folder, src, stages, configs):
    origins = dict.fromkeys(src.methods, src)
    # This includes the canonical external full for ablations. Same-stage
    # measurements always take precedence, even when a run is incomplete.
    wanted = ("full", *REFERENCES)
    keys = ("model", "revision", "backend", "dtype", "processor", "gpu", "torch", "transformers", "cuda",
            "max_new_tokens")
    order = sorted(stages, key=lambda f: (f.parent != folder.parent, f.name != clean.group_name(f.name), str(f)))
    for other in order:
        donor = stages[other].get(src.dataset)
        if donor is None or donor.family != src.family or other == folder:
            continue
        if any(configs[folder].get(k) != configs[other].get(k) for k in keys):
            continue
        missing = [m for m in wanted if m not in origins and m in donor.methods and donor.methods[m]]
        if missing and all(donor.rows.get(k) == row for k, row in src.rows.items()):
            origins.update(dict.fromkeys(missing, donor))
    return origins


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def roundoff_zero(value):
    # Subtracting resampled means of identical rational scores can give roundoff.
    return 0.0 if abs(value) < 1e-12 else float(value)


def interval(draws):
    return list(map(roundoff_zero, np.quantile(draws, [0.025, 0.975])))


def difference(means, draws):
    delta = roundoff_zero(means[0] - means[1])
    # A null-centered bootstrap test, distinct from a percentile tail count.
    extreme = np.count_nonzero(np.abs(draws - delta) >= abs(delta) - 1e-12)
    return dict(reference=float(means[0]), baseline=float(means[1]), delta=delta,
                bootstrap_mean_delta=roundoff_zero(draws.mean()), ci95=interval(draws),
                p_boot=float((1 + extreme) / (1 + len(draws))))


class Benchmark:
    def __init__(self, src, origins, n_boot, seed):
        self.src, self.origins = src, origins
        self.n_boot, self.seed = n_boot, seed
        self.names = sorted(origins)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.valid, self.timed, self.tokens, self.kept = {}, {}, {}, {}
        self.cells = {name: donor.methods[name] for name, donor in origins.items()}
        self.meta = dict(manifest=src.path, manifest_sha256=src.sha, n_manifest=len(src.rows), methods={},
                         cohorts={})
        for name in self.names:
            records = self.cells[name]
            valid, timed, kept = set(), set(), {}
            errors, ooms, missing = [], [], []
            for key in sorted(src.rows):
                if key not in records:
                    missing.append(key)
                    continue
                cell = records[key]
                if "error" in cell or "score" not in cell:
                    errors.append(key)
                    if re.search(r"out.?of.?memory|\boom\b", str(cell.get("error", "")), re.I):
                        ooms.append(key)
                    continue
                score, size, k = cell["score"], cell.get("original_tokens"), cell.get("kept_tokens")
                if (not number(score) or not 0 <= score <= 1 or (src.dataset in BINARY and score not in (0, 1))
                        or not isinstance(size, int) or not isinstance(k, int) or not 0 < k <= size):
                    raise ValueError(f"Invalid score or visual token counts at {src.path}, {key}/{name}")
                if self.tokens.setdefault(key, size) != size:
                    raise ValueError(f"Different original grids at {src.path}, {key}/{name}")
                valid.add(key)
                kept[key] = k
                t = cell.get("model_ttft_ms")
                if number(t) and t > 0:
                    timed.add(key)
            self.valid[name], self.timed[name], self.kept[name] = valid, timed, kept
            self.meta["methods"][name] = dict(manifest=origins[name].path, manifest_sha256=origins[name].sha,
                                               n_score=len(valid), invalid_ttft_ids=sorted(valid - timed),
                                               error_ids=errors, oom_ids=ooms, missing_ids=missing)
        self.ids = {bucket: {k for k, n in self.tokens.items() if bucket == "all"
                             or (n <= 256) == (bucket == "<=256")} for bucket in BUCKETS}
        self.cache = {}

    def bootstrap(self, ids):
        """All methods share the bootstrap counts for an identical ordered ID set."""
        ids = tuple(sorted(ids))
        if ids in self.cache:
            return self.cache[ids]
        tag = f"c{len(self.meta['cohorts']) + 1}"
        encoded = json.dumps([self.seed, self.src.dataset, ids], ensure_ascii=False).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(encoded).digest(), "big"))
        hashes = [self.src.rows[k].get("image_sha256") for k in ids]
        self.meta["cohorts"][tag] = dict(ids=ids, n_images=len(set(hashes)) if all(hashes) else None)
        n, m = len(ids), len(self.names)
        values = np.full((n, m, 2), np.nan)
        for j, name in enumerate(self.names):
            for i, key in enumerate(ids):
                if key in self.valid[name]:
                    values[i, j, 0] = self.cells[name][key]["score"]
                if key in self.timed[name]:
                    values[i, j, 1] = self.cells[name][key]["model_ttft_ms"]
        # Multinomial frequencies are exactly IID sampling of n paired IDs with replacement.
        draws = np.empty((self.n_boot, m * 2))
        probs = np.full(n, 1 / n)
        for first in range(0, self.n_boot, 256):
            chunk = draws[first:first + 256]
            counts = rng.multinomial(n, probs, size=len(chunk))
            chunk[:] = (counts @ values.reshape(n, -1)) / n
        result = tag, values.mean(axis=0), draws.reshape(self.n_boot, m, 2)
        self.cache[ids] = result
        return result

    def part(self, ref, base, bucket):
        ids = self.valid[ref] & self.valid[base] & self.ids[bucket]
        part = Part(self.src.dataset, len(ids))
        if not ids:
            return part
        pair = [self.index[ref], self.index[base]]
        part.cohort, means, draws = self.bootstrap(ids)
        part.score = means[pair, 0]
        part.score_draws = draws[:, pair[0], 0] - draws[:, pair[1], 0]
        part.keep = np.array([np.mean([self.kept[name][k] / self.tokens[k] for k in sorted(ids)])
                              for name in (ref, base)])
        part.same_k = sum(self.kept[ref][k] == self.kept[base][k] for k in ids)
        if self.src.dataset in BINARY:
            differences = [self.cells[ref][k]["score"] - self.cells[base][k]["score"] for k in ids]
            part.b, part.c = differences.count(1), differences.count(-1)
        timed = ids & self.timed[ref] & self.timed[base]
        part.nt = len(timed)
        if timed:
            part.time_cohort, means, draws = self.bootstrap(timed)
            part.time = means[pair, 1]
            part.time_draws = draws[:, pair, 1]
        return part


@dataclass
class Part:
    ds: str
    n: int
    nt: int = 0
    cohort: str | None = None
    time_cohort: str | None = None
    score: np.ndarray | None = None
    score_draws: np.ndarray | None = None
    time: np.ndarray | None = None
    time_draws: np.ndarray | None = None
    keep: np.ndarray | None = None
    same_k: int = 0
    b: int = 0
    c: int = 0


def weighted(parts, field, weights):
    return sum(getattr(p, field) * w for p, w in zip(parts, weights)) / sum(weights)


def mcnemar(b, c):
    discordant = b + c
    p = float(binomtest(b, discordant, 0.5).pvalue) if discordant else 1.0
    return dict(b=b, c=c, p_exact=p)


def comparison(ref, base, scope, bucket, parts):
    coverage = {p.ds: dict(n=p.n, n_ttft=p.nt, score_cohort=p.cohort, ttft_cohort=p.time_cohort) for p in parts}
    row = dict(reference=ref, baseline=base, scope=scope, bucket=bucket, coverage=coverage,
               n=sum(p.n for p in parts), n_ttft=sum(p.nt for p in parts), n_same_kept=sum(p.same_k for p in parts),
               mean_prompt_retention=None, score=None, mcnemar=None, ttft_ms=None, speedup=None, p_holm=None)
    scored = [p for p in parts if p.n]
    if not scored:
        return row
    weights = [1 if scope == "macro" else p.n for p in scored]
    row["score"] = difference(weighted(scored, "score", weights), weighted(scored, "score_draws", weights))
    row["mean_prompt_retention"] = dict(zip(("reference", "baseline"), weighted(scored, "keep", weights).tolist()))
    if scope != "macro" and all(p.ds in BINARY for p in scored):
        row["mcnemar"] = mcnemar(sum(p.b for p in scored), sum(p.c for p in scored))
    timed = [p for p in parts if p.nt]
    if timed:
        weights = [1 if scope == "macro" else p.nt for p in timed]
        means = weighted(timed, "time", weights)
        draws = weighted(timed, "time_draws", weights)
        row["ttft_ms"] = difference(means, draws[:, 0] - draws[:, 1])
        row["speedup"] = dict(ratio=float(means[1] / means[0]), ci95=interval(draws[:, 1] / draws[:, 0]))
    return row


def adjust(rows):
    families = defaultdict(list)
    for row in rows:
        if row["score"]:
            p = row["mcnemar"]["p_exact"] if row["mcnemar"] else row["score"]["p_boot"]
            families[row["reference"], row["scope"], row["bucket"]].append((p, row))
    for family in families.values():
        last = 0.0
        for i, (p, row) in enumerate(sorted(family, key=lambda x: x[0])):
            last = max(last, min(1.0, (len(family) - i) * p))
            row["p_holm"] = last


def matched_model_inputs(stages):
    """Check whether a high-token prompt is the same input across processors."""
    ref, base = "clearexit_eq_50", "previt_grad_50"
    groups = defaultdict(list)
    for folder, datasets in stages.items():
        for ds in ("OCRBench", "DocVQA"):
            src = datasets.get(ds)
            if (src and src.stage in {src.family, src.family + "_main"}
                    and ref in src.methods and base in src.methods):
                groups[folder.parent, ds].append(src)
    results = []
    for (run, ds), sources in groups.items():
        if len({s.family for s in sources}) < 2:
            continue
        first = sources[0]
        common = set.intersection(*(set(s.rows) for s in sources))
        patterns = defaultdict(list)
        for k in sorted(common):
            if any(s.rows[k] != first.rows[k] for s in sources):
                continue
            cells = [s.methods[m].get(k, {}) for s in sources for m in (ref, base)]
            if any("error" in c or "score" not in c for c in cells):
                continue
            labels = tuple("<=256" if s.methods[ref][k]["original_tokens"] <= 256 else ">256" for s in sources)
            patterns[labels].append(k)
        for labels, ids in sorted(patterns.items()):
            arms = {}
            for src, label in zip(sources, labels):
                diffs = [src.methods[ref][k]["score"] - src.methods[base][k]["score"] for k in ids]
                arms[src.stage] = dict(bucket=label, delta=float(np.mean(diffs)),
                                       mcnemar=mcnemar(diffs.count(1), diffs.count(-1)) if ds in BINARY else None)
            results.append(dict(run_dir=str(run), dataset=ds, ids=ids, n=len(ids), stages=arms))
    return results


METHODS = [
    "The canonical analyze_results.load_source re-scores MMBench and CV-Bench-Count with extract_option. "
    "All other tasks use the stored benchmark score. The pairing unit is a manifest prompt ID within a benchmark.",
    "Each contrast uses both methods' successful scores. Timing further requires finite positive model_ttft_ms "
    "in both cells. JSON records exact ID sets, failures, source manifests, benchmark weights via counts and budget matches.",
    "Each physical stage contributes its own results. A compatible stage can supply a missing full or named reference "
    "when model/runtime fields and every target manifest row match. Each comparison has at least one native arm. "
    "Source paths identify cross-stage timings and overlapping repeats. Configured, incomplete arms retain their own data.",
    "Score and TTFT deltas are observed reference minus baseline means. JSON also gives the mean resampled delta. "
    "Speedup divides baseline mean TTFT by reference mean TTFT. "
    "A ratio above one favors ClearExit. Macro uses arithmetic means with equal weight per nonempty benchmark, "
    "including for each side of the speedup ratio. Micro weights by paired prompts. binary_micro contains only binary tasks.",
    "Paired bootstrap draws resample prompts within each benchmark at fixed sizes, independently across benchmarks. "
    "The same draws carry both methods and timings. CIs are 2.5th/97.5th percentiles. The two-sided bootstrap p is "
    "(1 + count(|delta* − delta| ≥ |delta|))/(B + 1), including numerical ties. Sampling is conditional on the "
    "observed benchmarks and L4 runs. Repeated questions on an image can narrow a prompt-level CI.",
    "For binary prompt averages, b counts reference-only successes and c baseline-only successes. The primary "
    "binary test is the two-sided exact Binomial(b+c, 0.5), with p=1 at zero discordance. Mixed scores and "
    "equal-benchmark macro means use the bootstrap. Holm adjusts the primary score p across available comparators "
    "within each stage, reference, scope and bucket. CIs and timing tests are pointwise.",
    "Buckets use original merged visual tokens. An empty stratum has n=0 and no estimate. A bucket macro covers "
    "the benchmarks with observations there. Population equivalence requires a prespecified margin and suitable "
    "bounds. Accuracy and latency exclude failed predictions, including OOMs, from that pair.",
]


def audit(runs, n_boot, seed):
    stages, configs = load_runs(runs)
    result = dict(format=FORMAT, run_dirs=list(map(str, runs)), n_boot=n_boot, seed=seed, methods=METHODS, stages=[])
    for folder, datasets in stages.items():
        meta, rows, pools = {}, [], defaultdict(list)
        for ds, src in datasets.items():
            origins = method_sources(folder, src, stages, configs)
            bench = Benchmark(src, origins, n_boot, seed)
            meta[ds] = bench.meta
            for ref in REFERENCES:
                if ref not in origins:
                    continue
                for base in bench.names:
                    if base == ref or (origins[ref] is not src and origins[base] is not src):
                        continue
                    for bucket in BUCKETS:
                        part = bench.part(ref, base, bucket)
                        pools[ref, base, bucket].append(part)
                        if bucket == "all" or ds == "OCRBench":
                            rows.append(comparison(ref, base, ds, bucket, [part]))
        for (ref, base, bucket), parts in pools.items():
            for scope in POOLS:
                included = [p for p in parts if scope != "binary_micro" or p.ds in BINARY]
                if included:
                    rows.append(comparison(ref, base, scope, bucket, included))
        adjust(rows)
        result["stages"].append(dict(run_dir=str(folder.parent), stage=folder.name, model=configs[folder].get(
            "model", next(iter(datasets.values())).family), datasets=meta, comparisons=rows))
    result["matched_model_inputs"] = matched_model_inputs(stages)
    return result


def markdown(report):
    lines = ["# ClearExit paired statistical audit", "",
             f"{report['n_boot']:,} paired bootstrap draws per estimate, seed {report['seed']}.", ""]

    def ci(metric, key="delta", scale=1, digits=2):
        if not metric:
            return "—"
        point, (low, high) = metric[key], metric["ci95"]
        return f"{point * scale:.{digits}f} [{low * scale:.{digits}f}, {high * scale:.{digits}f}]"

    def prob(p):
        return "—" if p is None else f"{p:.4g}"

    lines += ["## Equal-budget ClearExit against PreViT-Grad", "",
              "Each nonempty benchmark has equal weight. Score differences are in percentage points. Positive "
              "TTFT differences mean ClearExit takes longer. The high-token row uses the benchmarks represented there.", ""]
    overview = []
    for stage in report["stages"]:
        for r in stage["comparisons"]:
            if (r["reference"] == "clearexit_eq_50" and r["baseline"] == "previt_grad_50" and r["scope"] == "macro"
                    and r["bucket"] in ("all", ">256") and r["score"]):
                overview.append([stage["stage"], r["bucket"], r["n"], ci(r["score"], scale=100), prob(r["score"]["p_boot"]),
                                 prob(r["p_holm"]), ci(r["ttft_ms"]), ci(r["speedup"], "ratio", digits=3)])
    if overview:
        lines += clean.table(["Stage", "Original tokens", "Paired n", "Δ score pp [95% CI]", "Boot p", "Holm p",
                              "Δ TTFT ms [95% CI]", "Speedup [95% CI]"], overview)
    else:
        lines += ["This run has no paired fixed-budget PreViT-Grad comparator.", ""]
    if report["matched_model_inputs"]:
        lines += ["## Same prompts across processors", "",
                  "These exploratory OCRBench and DocVQA comparisons use identical manifest rows completed by both "
                  "fixed-50 arms in each participating primary stage. Each row is a distinct combination of the models' "
                  "original-token buckets. Each model cell gives its bucket, ClearExit minus PreViT score in pp, and "
                  "reference-only/baseline-only successes on OCRBench. JSON lists the exact shared IDs.", ""]
        by_run = defaultdict(list)
        for entry in report["matched_model_inputs"]:
            by_run[entry["run_dir"]].append(entry)
        for run, entries in by_run.items():
            names = sorted({name for e in entries for name in e["stages"]})
            lines += [f"Run directory `{run}`.", ""]
            table = []
            for e in entries:
                cells = []
                for name in names:
                    item = e["stages"].get(name)
                    if item is None:
                        cells.append("—")
                        continue
                    mc = item["mcnemar"]
                    flips = f", {mc['b']}/{mc['c']}" if mc else ""
                    cells.append(f"{item['bucket']}, {100 * item['delta']:+.2f}{flips}")
                table.append([e["dataset"], e["n"], *cells])
            lines += clean.table(["Benchmark", "Matched n", *names], table)
    lines += ["## Reading the tests", ""]
    lines.extend(f"- {note}" for note in METHODS)
    lines += ["", "K= counts prompts with identical final kept-token counts. JSON gives arm means, exact sample "
              "membership, benchmark coverage, distinct images and retained fractions.", ""]
    for stage in report["stages"]:
        lines += [f"## {stage['stage']} · {stage['model']}", "", f"Run directory `{stage['run_dir']}`.", ""]
        header = ["Scope", "Original tokens", "Comparator", "n / timed / K=", "Δ score pp [95% CI]", "Boot p",
                  "b / c", "Exact p", "Holm p", "Δ TTFT ms [95% CI]", "TTFT boot p", "Speedup [95% CI]"]
        for ref in REFERENCES:
            rows = [r for r in stage["comparisons"] if r["reference"] == ref]
            if not rows:
                continue
            lines += [f"### Reference `{ref}`", ""]
            def line(r):
                mc = r["mcnemar"]
                return [r["scope"], r["bucket"], r["baseline"], f"{r['n']} / {r['n_ttft']} / {r['n_same_kept']}",
                        ci(r["score"], scale=100), prob(r["score"]["p_boot"] if r["score"] else None),
                        f"{mc['b']} / {mc['c']}" if mc else "—", prob(mc["p_exact"] if mc else None),
                        prob(r["p_holm"]), ci(r["ttft_ms"]), prob(r["ttft_ms"]["p_boot"] if r["ttft_ms"] else None),
                        ci(r["speedup"], "ratio", digits=3)]
            scopes = [*POOLS, *stage["datasets"]]
            rows.sort(key=lambda r: (scopes.index(r["scope"]), BUCKETS.index(r["bucket"]), r["baseline"]))
            lines += clean.table(header, map(line, rows))
        if not stage["comparisons"]:
            lines += ["No configured reference or compatible external reference was available.", ""]
        for ds, data in stage["datasets"].items():
            exceptions = []
            for m, info in data["methods"].items():
                if info["manifest"] != data["manifest"]:
                    exceptions.append(f"{m} from {Path(info['manifest']).parents[1]}")
                if info["error_ids"] or info["missing_ids"] or info["invalid_ttft_ids"]:
                    exceptions.append(f"{m} had {len(info['error_ids'])} errors ({len(info['oom_ids'])} OOM), "
                                      f"{len(info['missing_ids'])} missing, {len(info['invalid_ttft_ids'])} invalid timings")
            if exceptions:
                lines += [f"- {ds} — " + ". ".join(exceptions) + "."]
        lines.append("")
    return "\n".join(lines)


def check_output(path, suffix, runs):
    dest = path.resolve()
    protected = {"manifest.json", "configuration.json", "stage.json", "audit.json", "run_configuration.json",
                 "status.json", "summary_overnight.md", "analysis_clean.json", "analysis_clean.md"}
    if (path.suffix != suffix or path.is_symlink() or dest.name in protected or dest.match("predictions_*.json")
            or (dest.exists() and (not dest.is_file() or dest.stat().st_nlink != 1))):
        raise ValueError(f"Invalid or protected report destination {path}")
    for run in runs:
        if dest.is_relative_to(run) and dest.parent != run:
            raise ValueError(f"Cannot write inside checkpoint subdirectories: {path}")
        if dest.parent == run and dest.is_file():
            with dest.open(encoding="utf-8") as stream:
                start = stream.read(100)
            marker = FORMAT if suffix == ".json" else "# ClearExit paired statistical audit"
            if marker not in start:
                raise ValueError(f"Refusing to overwrite an existing run input: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, nargs="+", action="extend", type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    runs = sorted({p.resolve() for p in args.run_dir})
    if args.n_boot < 1 or args.out_md.resolve() == args.out_json.resolve():
        parser.error("Use positive --n-boot and distinct report destinations")
    try:
        check_output(args.out_md, ".md", runs)
        check_output(args.out_json, ".json", runs)
    except ValueError as exc:
        parser.error(str(exc))
    data = audit(runs, args.n_boot, args.seed)
    outputs = [(args.out_json, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"),
               (args.out_md, markdown(data))]
    for path, content in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    count = sum(len(s["comparisons"]) for s in data["stages"])
    print(f"{len(data['stages'])} stages, {count} contrasts including empty strata. Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
