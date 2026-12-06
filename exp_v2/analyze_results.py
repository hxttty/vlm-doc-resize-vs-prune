#!/usr/bin/env python3
"""Offline paired analysis of exp_v2 checkpoints. Requires only Python's standard library."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, geometric_mean

MC = {"MMBench", "CV-Bench-Count"}
CORE = ("OCRBench", "DocVQA", "ChartQA", "MMBench")
FAMILIES = {"qwen3_4b": "Qwen3-VL-4B", "qwen3_8b": "Qwen3-VL-8B", "internvl3_8b": "InternVL3-8B"}
ABLATIONS = {"qwen3_4b_ablation", "qwen3_4b_ewsg_iso", "qwen3_4b_sensitivity"}
MEANS = ("kept_tokens", "model_ttft_ms", "vit_ms", "llm_prefill_ms", "peak_vram_mib")
PREFIX = re.compile(r"^(?:(?:the\s+)?answer\b(?:\s+is\b)?|option\b)\s*[:\-]?\s*", re.I)
WRAPPED = re.compile(r"^(?:\(([A-Z])\)|\[([A-Z])\])", re.I | re.ASCII)
BARE = re.compile(r"^([A-Z])(?=\s*(?:[.)\]:-]|$))", re.I | re.ASCII)


def extract_option(text):
    text = text.strip()
    prefix = PREFIX.match(text)
    if prefix:
        text = text[prefix.end():]
    wrapped = WRAPPED.match(text)
    if wrapped:
        return (wrapped[1] or wrapped[2]).upper()
    match = re.match(r"^([A-Z])\b", text, re.I | re.ASCII) if prefix else BARE.match(text)
    return match[1].upper() if match else None


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def group_name(stage):
    if stage in ABLATIONS:
        return "qwen3_4b_ablation"
    return {"qwen3_4b_plateau_fair": "qwen3_4b_main", "qwen3_8b_adapt": "qwen3_8b"}.get(stage, stage)


@dataclass
class Source:
    stage: str
    family: str
    dataset: str
    path: str
    sha: str
    rows: dict
    methods: dict  # method -> {sample_id: prediction cell}


def load_source(path, stage, family, configured):
    raw = path.read_bytes()
    rows = {}
    for row in json.loads(raw)["rows"]:
        key = str(row["id"])
        if key in rows:
            raise ValueError(f"Duplicate manifest ID {key} at {path}")
        rows[key] = row
    methods = {m: {} for m in configured}
    for shard in sorted(path.parent.glob("predictions_*.json")):
        for key, cells in read(shard).items():
            if not isinstance(cells, dict):
                continue
            if key not in rows:
                raise ValueError(f"Unknown sample {key} at {shard}")
            for name, cell in cells.items():
                if not isinstance(cell, dict):
                    continue
                records = methods.setdefault(name, {})
                if key in records:
                    raise ValueError(f"Duplicate prediction {key}/{name} at {shard}")
                if "error" not in cell and path.parent.name in MC:
                    answers = {extract_option(a) for a in rows[key]["answers"]}
                    if not answers or None in answers:
                        raise ValueError(f"Invalid ground truth at {path} for {key}")
                    cell["score"] = int(extract_option(cell["prediction"]) in answers)
                records[key] = cell
    return Source(stage, family, path.parent.name, str(path), digest(raw), rows, methods)


def combine(sources):
    first = sources[0]
    methods, origins = {}, {}
    for s in sources:
        if s.sha != first.sha or s.rows.keys() != first.rows.keys():
            raise ValueError(f"Cannot pair different manifests: {first.path} and {s.path}")
        for name, cells in s.methods.items():
            label = name
            if label in methods:
                # Preserve independent repeats, including timing differences.
                label = f"{name} [{Path(s.path).parents[2].name}/{s.stage}]"
            if label in methods:
                raise ValueError(f"Ambiguous repeated method {label} at {s.path}")
            methods[label] = cells
            origins[label] = s.path
    return methods, origins


def metrics(cells, full):
    def avg(field):
        return fmean(c[field] for c in cells) if cells else None

    result = {"n_paired": len(cells), "score": avg("score")}
    result.update({"mean_" + field: avg(field) for field in MEANS})
    result["kept_ratio_macro"] = fmean(c["kept_tokens"] / c["original_tokens"] for c in cells) if cells else None
    result["kept_ratio_total"] = (
        sum(c["kept_tokens"] for c in cells) / sum(c["original_tokens"] for c in cells) if cells else None
    )
    result["speedup_vs_full"] = (
        sum(c["model_ttft_ms"] for c in full) / sum(c["model_ttft_ms"] for c in cells) if full and cells else None
    )
    return result


def bucket(tokens):
    if tokens <= 256:
        return "<=256"
    return "257-768" if tokens <= 768 else ">768"


def analyze_group(sources, baselines, pools):
    s = sources[0]
    methods, origins = combine(sources)
    if "full" not in methods:
        for base in baselines:
            if (base.family, base.dataset) != (s.family, s.dataset) or "full" not in base.methods:
                continue
            if all(base.rows.get(k) == row for k, row in s.rows.items()):
                methods["full"] = {k: base.methods["full"][k] for k in s.rows if k in base.methods["full"]}
                origins["full"] = base.path
                break

    paired = set(s.rows)
    errors = {}
    failed_full = []
    for method, records in methods.items():
        ok = {k for k, c in records.items() if "error" not in c and "score" in c}
        paired &= ok
        bad = records.keys() - ok
        oom = 0
        for k in sorted(bad):
            reason = records[k].get("error", "missing score")
            oom += bool(re.search(r"out.?of.?memory|\boom\b", reason, re.I))
            if method.split()[0] == "full":
                tokens = next((v[k]["original_tokens"] for v in methods.values()
                               if k in v and v[k].get("original_tokens") is not None), None)
                failed_full.append(dict(method=method, sample_id=k, original_tokens=tokens, error=reason))
        errors[method] = dict(errors=len(bad), oom=oom, missing=len(s.rows) - len(records))
    ids = sorted(paired)
    full = [methods["full"][k] for k in ids] if "full" in methods else []
    table = {}
    for method, records in methods.items():
        cells = [records[k] for k in ids]
        table[method] = {**metrics(cells, full), **errors[method]}
        if pools is None:
            continue
        for scope in (["combined", "OCRBench"] if s.dataset == "OCRBench" else ["combined"]):
            for label in ("<=256", "257-768", ">768"):
                p = pools.setdefault((scope, label, method), {})
                p[s.dataset] = ([], [])
            for i, cell in enumerate(cells):
                if full and full[i]["original_tokens"] != cell["original_tokens"]:
                    raise ValueError(f"Original token mismatch at {s.path}, {ids[i]}/{method}")
                p = pools[scope, bucket(cell["original_tokens"]), method][s.dataset]
                p[0].append(cell)
                if full:
                    p[1].append(full[i])
    return dict(manifests={src.path: src.sha for src in sources}, method_sources=origins,
                n_manifest=len(s.rows), paired_ids=ids, methods=table, failed_full=failed_full)


def summarize(datasets, family, pools):
    target = CORE + (("TextVQA", "CV-Bench-Count") if family == "qwen3_4b" else ())
    macro = {}
    for name in sorted({m for d in datasets.values() for m in d["methods"]}):
        coverage = [ds for ds in target if ds in datasets and datasets[ds]["methods"].get(name, {}).get("n_paired")]
        rows = [datasets[ds]["methods"][name] for ds in coverage]
        complete = len(coverage) == len(target)
        macro[name] = dict(datasets=coverage, target=len(target),
                           macro_score=fmean(r["score"] for r in rows) if complete else None,
                           geomean_speedup=geometric_mean(r["speedup_vs_full"] for r in rows)
                           if complete and all(r["speedup_vs_full"] for r in rows) else None)
    buckets = []
    for (scope, label, method), parts in pools.items():
        cells = [c for batch, _ in parts.values() for c in batch]
        full = [c for _, batch in parts.values() for c in batch]
        buckets.append(dict(scope=scope, bucket=label, method=method, datasets=list(parts),
                            **metrics(cells, full if len(full) == len(cells) else [])))
    return macro, buckets


def report(runs, probe):
    stages, grouped, audits, sources = {}, defaultdict(list), {}, []
    stage_status = {}
    for run in runs:
        paths = sorted(run.glob("*/*/manifest.json"))
        if not paths:
            raise ValueError(f"No dataset manifests under {run}")
        for state_path in sorted(run.glob("*/stage.json")):
            state = read(state_path)
            stage_status[str(state_path.parent)] = dict(
                status=state.get("status"), error=state.get("error"),
                datasets={ds: {k: info[k] for k in ("status", "error", "requested") if k in info}
                          for ds, info in state.get("datasets", {}).items()},
            )
        for path in paths:
            folder = path.parents[1]
            stage = folder.name
            family = next((f for f in FAMILIES if stage == f or stage.startswith(f + "_")), stage)
            config = folder / "configuration.json"
            configured = [m["name"] for m in read(config)["methods"]] if config.exists() else []
            src = load_source(path, stage, family, configured)
            sources.append(src)
            grouped[group_name(stage), family, src.dataset].append(src)
        for path in sorted(run.glob("*/audit.json")):
            data = read(path)
            audits[str(path)] = dict(population=data["population"], layers=data["layer_means"])
    if probe:
        with probe.open(encoding="utf-8", newline="") as stream:
            layers = {r["layer"]: {k: float(v) if v else None for k, v in r.items() if k != "layer"}
                      for r in csv.DictReader(stream)}
        audits[str(probe)] = dict(population="Qwen3-VL-4B probe3", layers=layers)
    primary = sorted(sources, key=lambda s: s.stage != group_name(s.stage))
    for src in sources:
        key = str(Path(src.path).parents[1])
        stages.setdefault(key, {})[src.dataset] = analyze_group([src], primary, None)
    groups = {}
    for group, family in sorted({(g, f) for g, f, _ in grouped}):
        pools, datasets = {}, {}
        for (g, f, ds), batch in grouped.items():
            if (g, f) == (group, family):
                batch.sort(key=lambda s: s.stage != group)
                datasets[ds] = analyze_group(batch, primary, pools)
        macro, buckets = summarize(datasets, family, pools)
        groups[group] = dict(model=FAMILIES.get(family, family), datasets=datasets, macro=macro, buckets=buckets)
    return dict(run_dirs=list(map(str, runs)), stages=stages, stage_status=stage_status, comparisons=groups, spectral_audits=audits)


COLUMNS = {"n_paired": "Paired n", "errors": "Errors", "oom": "OOM", "missing": "Missing",
           "score": "Score", "mean_kept_tokens": "Kept tokens", "kept_ratio_macro": "Kept (macro)",
           "kept_ratio_total": "Kept (total)", "mean_model_ttft_ms": "TTFT ms", "mean_vit_ms": "ViT ms",
           "mean_llm_prefill_ms": "LLM prefill ms", "mean_peak_vram_mib": "Peak MiB",
           "speedup_vs_full": "TTFT speedup"}


def table(headers, rows):
    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v).replace("|", "\\|").replace("\n", " ")

    return ["| " + " | ".join(map(fmt, row)) + " |" for row in (headers, ["---"] * len(headers), *rows)] + [""]


def dataset_section(ds, data):
    lines = [f"#### {ds}", "", f"{data['n_manifest']} manifest prompts. SHA-256 "
             + ", ".join(f"`{v}`" for v in sorted(set(data["manifests"].values()))) + ".", ""]
    if "full" in data["methods"]:
        lines += [f"Full baseline from `{Path(data['method_sources']['full']).parents[1]}`.", ""]
    lines += table(["Method", *COLUMNS.values()],
                   ([m, *(r[k] for k in COLUMNS)] for m, r in data["methods"].items()))
    if data["failed_full"]:
        lines += table(["Failed method", "Sample ID", "Original visual tokens", "Error"],
                       (r.values() for r in data["failed_full"]))
    return lines


def markdown(data):
    lines = ["# Paired visual pruning results", "",
             "Within each table, every metric uses prompts completed by every listed method. "
             "MC scores use the leading option in the stored response. Other datasets retain stored scores. "
             "Errors count failed records across the whole manifest, including OOM. Missing counts absent records. "
             "Failed full-prompt sizes use a sibling method when necessary. "
             "TTFT speedup divides total full TTFT by total method TTFT on the same prompts.", "",
             "## Cross-benchmark results", "",
             "Benchmarks have equal weight. Aggregates require every target benchmark. "
             "A dash indicates unavailable coverage or timing.", ""]
    for group, g in data["comparisons"].items():
        lines += [f"### {g['model']} · {group}", ""]
        lines += table(["Method", "Datasets / target", "Macro score", "Geometric mean TTFT speedup"],
                       ([m, f"{len(r['datasets'])}/{r['target']}", r["macro_score"], r["geomean_speedup"]]
                        for m, r in g["macro"].items()))
    lines += ["## Per-stage paired measurements", ""]
    for stage, datasets in data["stages"].items():
        status = data["stage_status"].get(stage, {}).get("status", "unknown")
        lines += [f"### {stage} · {status}", ""]
        for ds, d in datasets.items():
            lines += dataset_section(ds, d)
    for name, g in data["comparisons"].items():
        if any(len(d["manifests"]) > 1 for d in g["datasets"].values()):
            lines += [f"## Merged paired measurements · {name}", ""]
            for ds, d in g["datasets"].items():
                lines += dataset_section(ds, d)
        lines += [f"## Original visual-token buckets · {name}", "",
                  "Combined rows pool paired prompts across the listed datasets.", ""]
        fields = [k for k in COLUMNS if k not in ("errors", "oom", "missing")]
        lines += table(["Scope", "Datasets", "Tokens", "Method", *(COLUMNS[k] for k in fields)],
                       ([r["scope"], ", ".join(r["datasets"]), r["bucket"], r["method"], *(r[k] for k in fields)]
                        for r in g["buckets"]))
    lines += ["## Layer-wise spectral audits", ""]
    for path, audit in data["spectral_audits"].items():
        lines += [f"### {path}", "", audit["population"], ""]
        layers = audit["layers"]
        fields = list(dict.fromkeys(k for row in layers.values() for k in row))
        lines += table(["Layer", *fields], ([layer, *(row.get(k) for k in fields)] for layer, row in layers.items()))
    return "\n".join(lines)


def write_report(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.close()
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, nargs="+", action="extend", type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--probe3-csv", type=Path)
    args = parser.parse_args()
    runs = list(dict.fromkeys(p.resolve() for p in args.run_dir))
    outputs = [args.out_md, args.out_json]
    if outputs[0].resolve() == outputs[1].resolve():
        parser.error("Reports require distinct destinations")
    for p in outputs:
        if (p.is_symlink() or p.name == "manifest.json" or p.match("predictions_*.json")
                or p.resolve() == Path(__file__).resolve()
                or (args.probe3_csv and p.resolve() == args.probe3_csv.resolve())
                or p.suffix in {".log", ".csv"}
                or p.name in {"audit.json", "stage.json", "configuration.json", "run_configuration.json",
                              "status.json", "summary_overnight.md"}):
            parser.error(f"Protected input or checkpoint directory: {p}")
    data = report(runs, args.probe3_csv)
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    write_report(args.out_md, markdown(data))
    write_report(args.out_json, payload)
    datasets = [d for s in data["stages"].values() for d in s.values()]
    print(f"{len(data['stages'])} stages, {len(datasets)} stage/dataset tables, "
          f"{sum(len(d['paired_ids']) for d in datasets)} paired stage/prompts, "
          f"{len(data['spectral_audits'])} spectral audits. Wrote {args.out_md} and {args.out_json}.")


if __name__ == "__main__":
    main()
