#!/usr/bin/env python3
"""Audit the Neurocomputing source against the three archived JSONs, without TeX or third-party packages.

Run from the project or manuscript directory, or pass the project path.
-o FILE writes the same UTF-8 report as stdout, including all findings on failure.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
import json
from math import isclose
from pathlib import Path
import re


MODELS = ("Qwen3-VL-4B", "InternVL3-8B", "Qwen3-VL-8B")
MATRIX = dict(zip(MODELS, ("matrix.qwen3_4b_main_matrix", "matrix.internvl3_8b_matrix", "matrix.qwen3_8b_matrix")))
BUDGETS = (50, 35, 25)
FLOORS = (0, 64, 96, 128, 256)
FIGURES = ("roofline", "glyph_probe", "framework", "ocrbench_pareto", "panel_pareto", "diagnostics", "qwen8_floor")
DECLARATION = "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process"
FORBIDDEN = {"multirow", "enumitem", "algorithm2e", "pgfplots", "siunitx"}
# Each table's required data rows and zero-based first measured column.
DATA_LAYOUT = {
    "runs": (6, 2), "roofline_xpu": (20, 4), "ocr": (11, 2), "mechanism": (4, 1), "device": (6, 1),
    "panel_summary": (14, 2), "interactions": (9, 2), "q8_floor": (22, 3), "tail": (8, 1), "attribution": (12, 1),
    "discovery": (22, 2), "q4": (20, 2), "iv": (20, 2), "q8": (20, 3), "selector_cf": (12, 2),
    "categories": (13, 1), "weights": (18, 2), "textvqa_power": (6, 2), "controller": (9, 3),
    "factorial": (8, 3), "replay": (12, 3),
}
OCR_CODES = {
    "F": "full", "P0": "pixelprune_tau0", "PF": "pixelprune_adapt_50", "RF": "naive_resize_adapt_50",
    "G": "geoprune_pre_merger_adapt_50", "S": "previt_grad_adapt_50", "C": "clearexit_L5_adapt_50",
    "R": "naive_resize_50", "P": "pixelprune_tau_50",
}
VAL = re.compile(r"\\val\s*\{([^{}]*)\}")
SOURCE_ERRORS = (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, AttributeError)
INPUT_ERRORS = (OSError,) + SOURCE_ERRORS
WORDS = "zero one two three four five six seven eight nine ten".split()


@dataclass
class Report:
    summary: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    comparisons: Counter = field(default_factory=Counter)

    def check(self, ok, message):
        if not ok:
            self.errors.append(message)

    def render(self):
        return "\n".join([*self.summary, *("FAIL: " + s for s in self.errors),
                          f"{len(self.errors)} mismatches"]) + "\n"


def unique(records, **where):
    matches = [row for row in records if all(row[k] == v for k, v in where.items())]
    if len(matches) != 1:
        raise ValueError(f"expected one JSON record for {where}, found {len(matches)}")
    return matches[0]


def pick(value, path):
    for part in path.split("."):
        if isinstance(value, list):
            if not part.isdecimal():
                raise ValueError(f"invalid list index {part!r}")
            value = value[int(part)]
        else:
            value = value[part]
    return value


def printed(value, spec):
    if spec in ("i", "count"):
        if int(value) != value:
            raise ValueError(f"nonintegral count {value}")
        return str(int(value)) if spec == "i" else f"{int(value):,}".replace(",", r"\,")
    if spec == "bare":
        return f"{value:.3f}".removeprefix("0")
    return format(value, ".5g" if spec == "p" else spec)


def project(record, **fields):
    return {name: pick(record, path) for name, path in fields.items()}


def roof_values(curve):
    points = {p["K"]: p["median_ms"] for p in curve["rows"] if p.get("median_ms") is not None}
    baseline = points[32]
    grid = sorted(points)
    above = [k for k in grid if points[k] > 1.05 * baseline]
    first = above[0]
    sustained = next(k for k in above if all(points[j] > 1.05 * baseline for j in grid if j >= k))
    return dict(k32_ms=baseline, k256_ms=points[256], k256_ratio=points[256] / baseline,
                K_cross=first, K_plat=grid[grid.index(first) - 1], K_sustained=sustained)


def selector_values(record):
    values = project(record, tau="tau", call1_cpu="cold_call_1.cpu_ms", call1_gpu="cold_call_1.gpu_ms",
                     warm_med_cpu="warm_31.cpu_ms.median", warm_med_gpu="warm_31.gpu_ms.median",
                     all_mean_cpu="all_32.cpu_ms.mean", all_mean_gpu="all_32.gpu_ms.mean",
                     all_delta="all_32.gpu_minus_cpu_ms.mean.estimate",
                     all_ci0="all_32.gpu_minus_cpu_ms.mean.ci95.0", all_ci1="all_32.gpu_minus_cpu_ms.mean.ci95.1")
    values["ratio"] = values["all_mean_gpu"] / values["all_mean_cpu"]
    return values


def floor_values(record):
    return project(record, score_pp="score.delta_pp", score_ci0="score.ci95_pp.0", score_ci1="score.ci95_pp.1",
                   score_ph="score.p_holm", ms="mean_e2e_ttft_ms.delta", ms_ci0="mean_e2e_ttft_ms.ci95.0",
                   ms_ci1="mean_e2e_ttft_ms.ci95.1", ms_ph="mean_e2e_ttft_ms.p_holm")


def power_values(record):
    return project(record, sd_pp="paired_sd_pp.estimate", mde_05="mde_pp.uncorrected.estimate",
                   mde_6="mde_pp.six_worst_step.estimate", mde_75="mde_pp.seventy_five_worst_step.estimate",
                   holm_6="frozen.p_holm_6_exploratory", loo_delta="leave_one_out.effect_pp",
                   loo_ci0="leave_one_out.ci95_pp.0", loo_ci1="leave_one_out.ci95_pp.1",
                   loo_holm_75="leave_one_out.p_holm_75", loo_holm_6="leave_one_out.p_holm_6_exploratory")


def cf_values(arms, budget, stat, tiled=False):
    pixel = ("pixelprune_tile" if tiled else "pixelprune") + f"_adapt_{budget}"
    resize = ("internvl_resize" if tiled else "naive_resize") + f"_adapt_{budget}"
    record = arms[pixel]
    paired = record["vs_resize"][resize]["difference_of_statistics_ms"]
    measured, cf = (paired[metric][stat] for metric in ("e2e_ttft_ms", "e2e_no_selector_ms"))
    values = dict(meas=record["e2e_ttft_ms"][stat]["estimate"], cf=record["e2e_no_selector_ms"][stat]["estimate"],
                  dm=measured["estimate"], dm0=measured["ci95"][0], dm1=measured["ci95"][1],
                  dc=cf["estimate"], dc0=cf["ci95"][0], dc1=cf["ci95"][1])
    if stat == "mean":
        values["sel"] = record["subtracted_selector_ms"]["mean"]["estimate"]
    return values


class Archive:
    def __init__(self, folder):
        def read(name):
            return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

        self.master = read("master_paper_tables")
        self.reb = read("rebuttal_master_summary")
        self.off = read("rebuttal_offline_stats")
        self.tables = {f"{section}.{name}": table["rows"] for section, data in self.master["sections"].items()
                       for name, table in data["tables"].items()}
        self.runs = self.reb["provenance_5runs"]
        self.curves = self.reb["roofline_comparison"]["curves"]
        self.selectors = self.reb["cross_gpu_selector"]["thresholds"]
        self.floor = self.reb["r1_qwen8_floor"]
        self.power = self.off["power_and_textvqa"]
        self.tail = self.off["tail_70"]
        self.bypass = self.off["ocrbench_bypass"]
        self.completion = self.off["qwen8_completion"]
        self.tables.update({
            "reb.runs": self.runs["runs"], "reb.totals": [self.runs["totals"]],
            "reb.roof": [roof_values(c) for c in self.curves],
            "reb.sel": {f"{s['gpu']}_{'pos' if s['tau'] > 0 else '0'}": selector_values(s) for s in self.selectors},
            "reb.q8_arms": self.floor["arms"], "off.tail70": self.tail["arms"], "off.bypass": self.bypass["arms"],
            "off.power": list(map(power_values, self.power["interactions"])),
        })
        floor_refs = {}
        for rec in self.floor["contrasts"]:
            if rec["comparison_set"] == "vs_F0":
                op, floor, budget = rec["left"].rsplit("_", 2)
                prefix = {"naive_resize_s32": "r", "pixelprune_tau": "p"}[op]
                if rec["right"] != f"{op}_f0_{budget}":
                    raise ValueError(f"unexpected floor comparator {rec['right']} for {rec['left']}")
                floor_refs[f"{prefix}{budget}_{floor[1:]}"] = floor_values(rec)
        self.tables["reb.q8_con"] = floor_refs
        cf_rows = {}
        for part, arms in self.off["counterfactual"].items():
            self.tables[f"off.{part}_cf"] = arms
            for budget in ((50,) if part == "p1" else BUDGETS):
                cf_rows[f"{part}_{budget}"] = cf_values(arms, budget, "mean", part == "p3")
        for stat in ("mean", "p95"):
            cf_rows[f"tail_{stat}"] = cf_values(self.tail["arms"], 50, stat)
        self.tables["off.cf_row"] = cf_rows

    def one(self, table, **where):
        return unique(self.tables[table], **where)

    def resolve(self, ref):
        table, key = ref.removeprefix("@").split(":")
        records = self.tables[table]
        if isinstance(records, list):
            if not re.fullmatch(r"0|[1-9]\d*", key):
                raise ValueError(f"expected a nonnegative row index, got {key!r}")
            return records[int(key)]
        return records[key]

    def curve(self, gpu, batch=1, model=MODELS[0], dtype="float16", run="rebuttal"):
        return unique(self.curves, run=f"clearexit-v2-{run}-01", gpu=gpu, model=model, dtype=dtype, B=batch)


# A percent sign or brace is escaped only after an odd run of backslashes.
COMMENT = re.compile(r"(?<!\\)(?:\\\\)*(%)")


def split_comment(line):
    match = COMMENT.search(line)
    return (line[:match.start(1)], line[match.end(1):]) if match else (line, "")


def active(text):
    return "\n".join(split_comment(line)[0] for line in text.splitlines())


def duplicates(names):
    return sorted(k for k, n in Counter(names).items() if n > 1)


def groups(text, command):
    return [name.strip() for arg in re.findall(r"\\(?:" + command + r")\*?\s*(?:\[[^\]]*\]\s*)*\{([^{}]*)\}", text)
            for name in arg.split(",")]


def balance(text, name, report):
    braces, envs = [], []
    tokens = r"\\(begin|end)\s*\{([^{}]+)\}|\\(?:[A-Za-z@]+|.)|[{}]"
    for m in re.finditer(tokens, text):
        token, cmd, env = m[0], m[1], m[2]
        if cmd == "begin":
            envs.append(env)
        elif cmd == "end":
            expected = envs.pop() if envs else None
            report.check(expected == env, f"{name}:{1 + text.count(chr(10), 0, m.start())}: {token}, open environment {expected}")
        elif token == "{":
            braces.append(m.start())
        elif token == "}":
            if braces:
                braces.pop()
            else:
                report.errors.append(f"{name}:{1 + text.count(chr(10), 0, m.start())}: unmatched closing brace")
    for offset in braces:
        report.errors.append(f"{name}:{1 + text.count(chr(10), 0, offset)}: unclosed brace")
    report.check(not envs, f"{name}: unclosed environments {envs}")


def env_blocks(text, name):
    return list(re.finditer(r"\\begin\s*\{" + name + r"\}(.*?)\\end\s*\{" + name + r"\}", text, re.S))


def structural(tex, raw, folder, report):
    name = "manuscript/main.tex"
    previous_errors = len(report.errors)
    balance(tex, name, report)
    documents = env_blocks(tex, "document")
    report.check(len(documents) == 1, f"document environments: {len(documents)}, expected 1")
    body = documents[0][1] if documents else tex
    preamble = tex.partition(r"\begin{document}")[0]
    for command, expected, area in (
        ("documentclass", r"\documentclass[3p,11pt]{elsarticle}", preamble),
        ("journal", r"\journal{Neurocomputing}", preamble),
        ("bibliographystyle", r"\bibliographystyle{elsarticle-num}", body),
        ("bibliography", r"\bibliography{references}", body),
    ):
        found = re.findall(r"\\" + command + r"\s*(?:\[[^\]]*\]\s*)?\{[^{}]*\}", area)
        report.check(found == [expected], f"{command}: found {found}, expected {expected}")
    appendix = re.split(r"\\appendix\b", body)
    sections = [len(re.findall(r"\\section\s*\{", part)) for part in appendix]
    report.check(sections == [8, 3], f"numbered main/appendix sections: {sections}, expected [8, 3]")
    algorithms = re.findall(r"\\begin\s*\{algorithm\*?\}", body)
    report.check(len(algorithms) == 1, f"algorithm count {len(algorithms)}, expected 1")
    heading = r"\section*{" + DECLARATION + "}"
    before_bib = body.partition(r"\bibliographystyle")[0]
    declaration = before_bib.rpartition(heading)[2].strip()
    numbered_main = list(re.finditer(r"\\section\s*\{", appendix[0]))
    declaration_ok = (body.count(heading) == 1 and heading in before_bib and bool(declaration)
                      and numbered_main and before_bib.index(heading) > numbered_main[-1].start()
                      and not re.search(r"\\(?:part|(?:sub)*section|paragraph|begin|end|input|appendix|bibliography)\b|\n\s*\n", declaration)
                      and re.search(r"\\bibliographystyle\{elsarticle-num\}\s*(?:\{\s*\\small\s*)?\\bibliography\{references\}", body))
    report.check(declaration_ok, "expected the end GenAI declaration and its statement immediately before the bibliography")
    abstracts, keywords = env_blocks(body, "abstract"), env_blocks(body, "keyword")
    # Whitespace-delimited typeset words (hyphenated compounds, inline formulas and numbers count once).
    words = len(abstracts[0][1].split()) if len(abstracts) == 1 else 0
    kw = [s.strip() for s in re.split(r"\\sep\b", keywords[0][1])] if len(keywords) == 1 else []
    report.check(150 <= words <= 250, f"abstract length {words} words, expected 150–250")
    report.check(len(kw) == len({k.casefold() for k in kw}) == 6 and all(kw), f"expected six nonempty keywords, found {kw}")
    figures = env_blocks(body, r"figure\*?")
    expected = [f"figures/fig{i}_{suffix}.tex" for i, suffix in enumerate(FIGURES, 1)]
    inputs = groups(body, "input")
    report.check(Counter(inputs) == Counter(expected), f"figure inputs: {inputs}, expected one each of {expected}")
    report.check(len(figures) == 7, f"figure count {len(figures)}, expected 7")
    for block in figures:
        report.check(len(groups(block[1], "input")) == 1 and
                     re.search(r"\\centering\s*\\resizebox\{\\linewidth\}\{!\}\{\\input\{figures/[^{}]+\}\}", block[1]),
                     f"expected one full-width TikZ input in figure at {block[1][:100].strip()}")
    sources = [(name, tex)]
    marker_sources = [(name, raw)]
    for path in expected:
        fragment = folder / path
        if not fragment.is_file():
            report.errors.append(f"missing TikZ input {path}")
            continue
        original = fragment.read_text(encoding="utf-8")
        data = active(original)
        report.check(len(env_blocks(data, "tikzpicture")) == 1, f"{path}: expected a TikZ picture")
        balance(data, path, report)
        sources.append((path, data))
        marker_sources.append((path, original))
    combined = "\n".join(s for _, s in sources)
    packages = sorted(set(groups(combined, "usepackage|RequirePackage")) & FORBIDDEN)
    report.check(not packages, f"forbidden packages: {packages}")
    placeholders = re.compile(r"\b(?:TODO|TBD|FIXME|XXX+|PLACEHOLDER)\b|\?\?|\\(?:hl|todo)\s*\{")
    markers = Counter()
    for path, data in marker_sources:
        for n, line in enumerate(data.splitlines(), 1):
            for kind, pattern in (("placeholder", placeholders), ("Markdown bold", re.compile(r"\*\*"))):
                for match in pattern.finditer(line):
                    markers[kind] += 1
                    report.errors.append(f"{path}:{n}: {kind} token {match[0]!r}: {line.strip()}")
    content = "\n".join([body, *(fragment for _, fragment in sources[1:])])
    labels = groups(content, "label")
    refs = groups(content, "ref|eqref|pageref|autoref|autopageref|vref|[Cc]ref|[Cc]pageref|nameref")
    refs.extend(re.findall(r"\\hyperref\[([^\]]+)\]", content))
    cites = set(groups(content, "cite|citet|citep|citealt|citealp|citeauthor|citeyear|citeyearpar|Citet|Citep"))
    bib = (folder / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"(?im)^\s*@(?!comment\b|string\b|preamble\b)\w+\s*[{(]\s*([^,\s]+)\s*,", bib)
    undefined = (cites | (set(groups(content, "nocite")) - {"*"})) - set(keys)
    uncited, missing = set(keys) - cites, set(refs) - set(labels)
    for issue, items in (("duplicate labels", duplicates(labels)), ("unresolved references", sorted(missing)),
                         ("duplicate BibTeX keys", duplicates(keys)), ("undefined citations", sorted(undefined)),
                         ("uncited BibTeX keys", sorted(uncited))):
        report.check(not items, f"{issue}: {', '.join(items)}")
    report.check(len(set(keys)) == 42, f"found {len(set(keys))} BibTeX keys, expected 42")
    report.summary.extend([
        f"Neurocomputing TeX structure and bibliography checks produced {len(report.errors)-previous_errors} finding(s).",
        f"Numbered main/appendix sections {sections}, {len(figures)} figures, {len(inputs)} inputs, {len(algorithms)} algorithm(s). "
        f"GenAI declaration immediately before bibliography: {'yes' if declaration_ok else 'no'}.",
        f"Abstract {words} words, {len(kw)} keywords, {len(packages)} forbidden packages, "
        f"{markers['placeholder']} placeholders, {markers['Markdown bold']} Markdown bold markers",
        f"{len(set(keys))} BibTeX keys, {len(cites)} cited, {len(undefined)} undefined, {len(uncited)} uncited. "
        f"{len(duplicates(labels))} duplicate labels, {len(missing)} unresolved cross-references",
    ])


def highlights(folder, report):
    path = folder / "SUBMISSION_PACKAGE_NEUROCOMPUTING.md"
    if path.is_file():
        sections = re.findall(r"(?mi)^##\s+(?:\d+\.\s*)?Highlights\b[^\n]*\n([\s\S]*?)(?=^##\s|\Z)", path.read_text(encoding="utf-8"))
        report.check(len(sections) == 1, f"{path.name}: expected one Highlights section, got {len(sections)}")
        bullets = re.findall(r"(?m)^\s*[-*+][ \t]([^\n]*(?:\n[ \t]{2,}[^\n]+)*)", sections[0]) if sections else []
    elif (folder / "highlights.txt").is_file():
        path = folder / "highlights.txt"
        bullets = re.findall(r"(?m)^\s*[-*+][ \t]([^\n]+)", path.read_text(encoding="utf-8"))
    else:
        report.summary.append("Highlights check skipped (no SUBMISSION_PACKAGE_NEUROCOMPUTING.md or highlights.txt found)")
        return
    bullets = [re.sub(r"\n[ \t]+", " ", b) for b in bullets]
    report.check(len(bullets) == 5, f"{path.name}: expected five Highlights, found {len(bullets)}")
    suffix = re.compile(r"(?:[\[(]\s*\d+(?:\s*/\s*85)?\s*[)\]]|[–—-]\s*\d+\s*/\s*85"
                        r"|\b\d+\s*(?:char(?:acter)?s?\b|字)|\b(?:char(?:acter)?s?(?:\s*count)?|count|length)\s*[:=]\s*\d+)"
                        r"(?:[,\s]*(?:incl(?:uding)?\.?|with)\s+spaces?)?[\s)\]*_.]*(?:-->)?$", re.I)
    for i, bullet in enumerate(bullets, 1):
        report.check(bool(bullet.strip()), f"{path.name}: empty Highlight {i}")
        report.check(len(bullet) <= 85, f"{path.name} Highlight {i}: {len(bullet)} characters (limit 85): {bullet}")
        report.check(not suffix.search(bullet), f"{path.name} Highlight {i}: count-annotation suffix: {bullet}")
    report.summary.append(f"{len(bullets)} Highlights with lengths {', '.join(str(len(b)) for b in bullets)} including spaces. "
                          f"{sum(bool(suffix.search(b)) for b in bullets)} count-annotation suffixes")


@dataclass
class Row:
    number: int
    table: str
    literal: str
    refs: list
    header: str = ""

    @property
    def location(self):
        return f"manuscript/main.tex:{self.number} [tab:{self.table}]"

    def cells(self):
        return [VAL.sub(r"\1", c.strip()) for c in self.literal.partition(r"\\")[0].split("&")]


def audit_annotations(raw, tex, archive, report):
    rows = defaultdict(list)
    locations, labels, blocks = {}, [], {}
    for m in env_blocks(tex, r"table\*?"):
        names = groups(m[1], "label")
        label = names[0].removeprefix("tab:") if len(names) == 1 else "<unlabelled>"
        labels.append(label)
        blocks[label] = m[1]
        start = 1 + tex.count("\n", 0, m.start())
        locations.update(dict.fromkeys(range(start, start + m[0].count("\n") + 1), label))
    expected = set(DATA_LAYOUT) | {"taxonomy", "deployment"}
    report.check(Counter(labels) == Counter(sorted(expected)), f"table inventory: missing {sorted(expected-set(labels))}, "
                 f"unexpected {sorted(set(labels)-expected)}, repeated {duplicates(labels)}")
    fields, headers = Counter(), {}
    for n, line in enumerate(raw.splitlines(), 1):
        literal, comment = split_comment(line)
        label = locations.get(n, "<outside a table>")
        manifest = re.fullmatch(r"\s*data\b(.*)", comment)
        seen = VAL.findall(literal)
        if not manifest:
            if literal.startswith("Model &"):
                headers[label] = literal
            if seen:
                report.errors.append(f"manuscript/main.tex:{n}: missing %data for {literal.strip()}")
            continue
        row = Row(n, label, literal, [], headers.get(label, ""))
        rows[label].append(row)
        report.check(label in DATA_LAYOUT, f"{row.location}: unexpected annotation: {line}")
        # Detect bare numbers even if someone deletes both a \val wrapper and its manifest field.
        # Label columns (including Qwen8 completion and the controller's explicit zero route)
        # are checked by binding() against independently selected records.
        _, first_metric = DATA_LAYOUT.get(label, (0, 0))
        for cell in literal.partition(r"\\")[0].split("&")[first_metric:]:
            if re.search(r"\d", VAL.sub("", cell)):
                report.errors.append(f"{row.location}: unannotated numeric content in {cell.strip()}\n  {line}")
        record = ref = None
        fields_after_ref = 0
        wanted = []
        for token in manifest[1].split():
            if token.startswith("@"):
                if ref and not fields_after_ref:
                    report.errors.append(f"{row.location}: {ref} has no field before {token}\n  {line}")
                ref, record = token, None
                fields_after_ref = 0
                row.refs.append(ref)
                try:
                    record = archive.resolve(ref)
                except SOURCE_ERRORS as e:
                    report.errors.append(f"{row.location}: cannot resolve {ref}: {e}\n  {line}")
                continue
            fields_after_ref += 1
            expected_value = value = None
            try:
                path, spec, *scale = token.split("|")
                if len(scale) > 1 or not ref:
                    raise ValueError("expected @source:key field|format[|scale]")
                if record is not None:
                    value = pick(record, path)
                    expected_value = printed(value * float(scale[0]) if scale else value, spec)
            except SOURCE_ERRORS as e:
                report.errors.append(f"{row.location}: invalid {ref} {token}: {e}\n  {line}")
            wanted.append((f"{ref} {token}", expected_value, value))
        if ref and not fields_after_ref:
            report.errors.append(f"{row.location}: {ref} has no fields\n  {line}")
        report.check(bool(wanted) and bool(seen), f"{row.location}: empty displayed row or annotation: {line}")
        for i, (actual, wanted_cell) in enumerate(zip_longest(seen, wanted), 1):
            source, expected_value, raw_value = wanted_cell or ("<missing field annotation>", None, None)
            if wanted_cell is None or actual is None or (expected_value is not None and actual != expected_value):
                got = r"\val{" + actual + "}" if actual is not None else "<missing cell>"
                report.errors.append(f"{row.location} value {i}, {source}: printed {got}, expected {expected_value} "
                                     f"(source {raw_value!r})\n  {line}")
        fields[label] += len(seen)
    for label, (expected_count, _) in DATA_LAYOUT.items():
        report.check(len(rows[label]) == expected_count, f"tab:{label}: {len(rows[label])} annotated rows, expected {expected_count}")
    count = sum(len(lines) for lines in rows.values())
    unique_refs = {ref for group in rows.values() for row in group for ref in row.refs}
    report.summary.append(f"{len(labels)} tables, {len(fields)} annotated data tables, {count} annotated rows, "
                          f"{sum(fields.values())} displayed values, {len(unique_refs)} distinct source records")
    return rows, blocks


def arm_id(model, operator, budget):
    resize = "internvl_resize" if model == MODELS[1] else "naive_resize"
    pixel = "pixelprune_tile" if model == MODELS[1] else "pixelprune"
    clear = dict(zip(MODELS, ("clearexit_L5", "clearexit", "clearexit_L8")))[model]
    if operator == "Full" and budget == "--":
        return "full"
    if operator == r"PixelPrune $\tau=0$" and budget == "--":
        return pixel + "_tau0"
    prefix = {"Plain scaling": resize, "Floored scaling": resize + "_adapt", "PreViT-Grad": "previt_grad_matched",
              "ClearExit": clear + "_matched", "PixelPrune floored": pixel + "_adapt", "PixelPrune raw": pixel + "_tau"}
    if int(budget) not in BUDGETS:
        raise ValueError(f"unexpected matrix budget {budget}")
    return f"{prefix[operator]}_{budget}"


def binding(row, cells, state, a, category_codes):
    """Return expected source pointers from visible context only, never from the row's manifest."""
    def ref(name, **where):
        records = a.tables[name]
        return f"@{name}:{records.index(unique(records, **where))}"

    def carry(i):
        if cells[i]:
            state[i] = cells[i]
        return state[i]

    table = row.table
    if table in ("q4", "iv", "q8", "panel_summary"):
        budget, operator = carry(0), cells[1]
        models = MODELS if table == "panel_summary" else (dict(zip(("q4", "iv", "q8"), MODELS))[table],)
        refs = []
        for model in models:
            arm = arm_id(model, operator, budget)
            name = MATRIX[model]
            matrix_ref = ref(name, model=model, budget=None if budget == "--" else int(budget), arm=arm)
            refs.append(matrix_ref)
            if table == "q8":
                rec = a.one(name, arm=arm)
                if cells[2] != f"{rec['n']}/{rec['scheduled']}":
                    raise ValueError(f"printed completion {cells[2]}, expected {rec['n']}/{rec['scheduled']} for {arm}")
                refs.append(ref("matrix.qwen8_full_completers", arm=arm, n=a.completion["full_completers"]))
            if table == "panel_summary" and operator not in ("Full", "Floored scaling"):
                refs.extend((f"@off.p{MODELS.index(model)+2}_cf:{arm}", matrix_ref))
        return refs
    if table == "ocr":
        arm = re.search(r"\\path\{([^}]+)\}", cells[1])[1]
        if cells[0] == "--" and arm in ("resize_bypass_only", "pixelprune_bypass_only"):
            return [f"@off.bypass:{arm}"]
        if arm != OCR_CODES[cells[0]]:
            raise ValueError(f"OCRBench code {cells[0]} means {OCR_CODES[cells[0]]}, printed {arm}")
        official = ref("ocrbench.official", arm=arm)
        return [official, f"@off.p1_cf:{arm}", official]
    if table == "categories":
        aliases = {"Handwritten mathematical expressions": "Handwritten Mathematical Expression Recognition",
                   "Document-oriented VQA": "Doc-oriented VQA", "Scene text-centric VQA": "Scene Text-centric VQA",
                   "Legacy questions": "in_legacy_400", "Fresh questions": "in_fresh_600",
                   "Image-disjoint from legacy": "image_disjoint_from_legacy_400"}
        subset = aliases.get(cells[0], cells[0])
        name = "ocrbench.subsets" if subset.startswith(("in_", "image_")) else "ocrbench.categories"
        names = {x["subset"].casefold(): x["subset"] for x in a.tables[name]}
        return [ref(name, subset=names[subset.casefold()], arm=OCR_CODES[code]) for code in category_codes]
    if table == "mechanism":
        contrast = OCR_CODES["PF"] + " − " + OCR_CODES["P"]
        if cells[0] == "All prompts":
            pair = ref("ocrbench.primary_contrasts", contrast=contrast)
            arms = [ref("ocrbench.official", arm=OCR_CODES[k]) for k in ("P", "PF")]
        else:
            stratum = {r"$N\leq256$": "N≤256", "$N>256$": "N>256", r"\quad raw $K<256$": "N>256, raw K<256"}[cells[0]]
            pair = ref("ocrbench.mechanism_contrasts", stratum=stratum, contrast=contrast)
            arms = [ref("ocrbench.mechanism_arms", stratum=stratum, arm=OCR_CODES[k]) for k in ("P", "PF")]
        return [pair, *arms, pair]
    if table == "roofline_xpu":
        run, gpu = re.fullmatch(r"\\texttt\{(\w+)\} / (\w+) \(\d+\)", carry(0)).groups()
        dtype = {"BF16": "bfloat16", "FP16": "float16"}[cells[2]]
        curve = a.curve(gpu, int(cells[3]), cells[1], dtype, run)
        return [f"@reb.roof:{a.curves.index(curve)}"]
    if table == "device":
        gpu, tau = cells[:2]
        s = unique([s for s in a.selectors if f"{s['tau']:.4f}" == tau], gpu=gpu)
        return [f"@reb.sel:{gpu}_{'pos' if s['tau'] else '0'}"]
    if table == "q8_floor":
        budget = int(carry(0).removesuffix(r"\%"))
        op = {"Resize (raw)": "naive_resize_raw", r"Resize (\texttt{s32})": "naive_resize_s32",
              "PixelPrune": "pixelprune_tau"}[cells[1]]
        floor = int(cells[2])
        arm = f"{op}_f{floor}_{budget}"
        refs = [f"@reb.q8_arms:{arm}"]
        if floor:
            refs.append(f"@reb.q8_con:{'p' if op == 'pixelprune_tau' else 'r'}{budget}_{floor}")
        return refs
    if table == "attribution":
        residual = {"Absent": "absent", "Cached L5": "cached_L5", "Recomputed": "recomputed"}[carry(0)]
        return [ref("diagnostics.attribution_cells", residual=residual, sobel=int(cells[1]), anchors=int(cells[2]))]
    if table == "factorial":
        return [ref("diagnostics.factorial_cells", native_N=carry(0).replace("--", "–"), arm=f"resize_floor{cells[1]}_snap{cells[2]}")]
    if table == "replay":
        model = carry(0)
        donor = {r"$\tau=0$": "pixelprune_tau0", r"$\tau_{50}$": "pixelprune_tau_50"}[carry(1)]
        ops = {"PixelPrune": donor, "ClearExit": {MODELS[0]: "clearexit_L5_at_", MODELS[2]: "clearexit_L8_at_"}[model] + donor,
               r"Resize (cond.\ on $K$)": "naive_resize_at_" + donor}
        return [ref("diagnostics.pixel_k_replay_arms", model=model, donor=donor, arm=ops[cells[2]])]
    if table == "runs":
        if cells[0] == f"Total ({len(a.runs['runs'])} runs)":
            return ["@reb.totals:0"]
        run = "clearexit-v2-" + re.fullmatch(r"\\texttt\{([^}]+)\}", cells[0])[1]
        previous = [ref("audit.runs", run=run)] if any(x["run"] == run for x in a.tables["audit.runs"]) else []
        return previous + [ref("reb.runs", run=run)]
    if table in ("textvqa_power", "interactions"):
        model, method = carry(0), cells[1]
        method = {"ClearExit": "ClearExit", "PreViT-Grad": "PreViT", "Floored PixelPrune": "adaptive PixelPrune"}[method]
        contrast = method + " − adaptive resize"
        refs = []
        if table == "interactions":
            refs = [ref("matrix.primary_contrasts", model=model, budget=b, comparison=comp, contrast=contrast)
                    for b, comp in [(50, "level"), (35, "level"), (25, "level"), (25, "25% minus 50%")]]
        if method != "adaptive PixelPrune":
            records = a.power["interactions"]
            refs.append(f"@off.power:{records.index(unique(records, model=model, contrast=contrast))}")
        return refs
    if table == "controller":
        model, budget = carry(0), int(cells[1])
        rec = a.one("diagnostics.controllers", model=model, budget=budget)
        counts = rec["branch_counts"]
        expected = "/".join(str(counts.get(k, 0)) for k in ("full", "resize", "clearexit"))
        if cells[2] != expected:
            raise ValueError(f"printed route counts {cells[2]}, expected {expected}")
        contrast = rec["arm"] + " − " + arm_id(model, "Floored scaling", budget)
        return [ref("diagnostics.controllers", model=model, budget=budget),
                ref("diagnostics.controller_contrasts", model=model, contrast=contrast),
                ref("diagnostics.repeat_stability", model=model, budget=budget)]
    if table == "selector_cf":
        cohort, n = re.fullmatch(r"(.+) \(\$n=(\d+)\$\)", carry(0)).groups()
        budget, stat = re.fullmatch(r"(\d+)\\% (mean|p95)", cells[1]).groups()
        if cohort == "DocVQA tail, " + MODELS[0] and int(n) == a.tail["n"] and budget == "50":
            return [f"@off.cf_row:tail_{stat}"]
        parts = {"OCRBench, " + MODELS[0]: "p1", **{"Panel, " + m: f"p{i}" for i, m in enumerate(MODELS, 2)}}
        part = parts[cohort]
        if int(n) != a.off["counterfactual"][part]["full"]["scheduled"] or stat != "mean":
            raise ValueError(f"invalid cohort size/statistic {n}/{stat}")
        return [f"@off.cf_row:{part}_{budget}"]
    if table == "tail":
        label = cells[0]
        if label == r"PixelPrune $\tau=0$" or label.endswith(r"(25\% anchor)"):
            op = label.removesuffix(r" (25\% anchor)")
            arm = arm_id(MODELS[0], op, "--" if op == label else 25)
            return [ref("matrix.qwen3_4b_main_strata", stratum="DocVQA_highN", arm=arm)]
        arm = arm_id(MODELS[0], label.removesuffix(r" (50\%)"), "--" if label == "Full" else 50)
        refs = [ref("tail.tail_arms", subset=s, arm=arm) for s in ("panel", "extra", "pooled")]
        if arm in (OCR_CODES["PF"], OCR_CODES["RF"]):
            cf = "@off.tail70:" + arm
            refs.extend((cf, refs[-1], cf))
        return refs
    if table == "weights":
        model, budget = carry(0), int(cells[1])
        name = MATRIX[model]
        arms = [arm_id(model, op, budget) for op in ("Floored scaling", "ClearExit")]
        if "Doc high" in row.header:
            return [ref(name.removesuffix("_matrix") + "_strata", stratum=s, arm=arm)
                    for s in ("DocVQA_highN", "DocVQA_other", "ChartQA", "OCRBench", "TextVQA") for arm in arms]
        if "Panel & Macro" in row.header:
            return [ref(name, arm=arm) for arm in arms] + [ref("matrix.weighted", model=model, arm=arm) for arm in arms]*4
        raise ValueError(f"unknown weighting table header {row.header}")
    if table == "discovery":
        name = {"Qwen3-VL-4B, four tasks": "qwen4_four", "Qwen3-VL-4B, six tasks": "qwen4_six",
                "InternVL3-8B, four tasks": "internvl3_8b_legacy", "Qwen3-VL-8B, four tasks": "qwen3_8b_legacy"}[carry(0)]
        ops = {"Full": "full", "DivPrune": "divprune_50", "DART-style (post-proj.)": "dart_50", "GeoPrune": "geoprune_50",
               "Random early": "random_early_50", "Uniform grid": "uniform_grid_50", "Plain resize": "naive_resize_50",
               "Floored resize": "naive_resize_adapt_50", "Floored ClearExit L5": "clearexit_L5_adapt_50",
               r"PixelPrune $\tau=0$": "pixelprune_tau0", "Calibrated PixelPrune": "pixelprune_tau_50",
               "Floored PreViT": "previt_grad_adapt_50", "Two-stage ClearExit": "clearexit_eq_50",
               "PreViT": "previt_grad_50", "Floored ClearExit L8": "clearexit_L8_adapt_50"}
        return [ref("discovery." + name, arm=ops[cells[1]], subset="common full completers" if name == "qwen3_8b_legacy" else "scheduled")]
    return None


def semantic_rows(tables, blocks, tex, a, report):
    # The archive has timings, not manufacturer specifications. Check the printed ridge
    # labels against the stated TFLOP/s and GB/s in the methods (1 TFLOP/s = 1000 GFLOP/s).
    specs = re.findall(r"(\d+)\\,FLOP/byte on (?:NVIDIA|Tesla) (L4|T4|V100-SXM2) "
                       r"\((\d+)\\,TFLOP/s, (\d+)\\,GB/s", tex)
    ridges = {}
    for shown, gpu, throughput, bandwidth in specs:
        calculated = format(int(throughput)*1000/int(bandwidth), ".0f") if int(bandwidth) else "<undefined>"
        ridges[gpu.removesuffix("-SXM2")] = calculated
        report.check(shown == calculated, f"methods {gpu}: printed ridge {shown}, expected {calculated} from {throughput} TFLOP/s and {bandwidth} GB/s")
    report.check(set(ridges) == {"L4", "T4", "V100"}, "missing throughput/bandwidth for a roofline GPU")
    for row in tables["roofline_xpu"]:
        label = row.cells()[0]
        m = re.search(r"/ (\w+) \((\d+)\)$", label)
        if m:
            report.check(m[2] == ridges.get(m[1]), f"{row.location}: printed {label}, expected ridge {ridges.get(m[1])}")
    header = re.search(r"Category or subset & (.*?)\\\\", blocks.get("categories", ""))
    codes = [c.strip() for c in header[1].split("&")[1:]] if header else []
    report.check(Counter(codes) == Counter(list(OCR_CODES)), f"tab:categories OCRBench column codes: {codes}")
    for name, entries in tables.items():
        state = {}
        for row in entries:
            try:
                expected = binding(row, row.cells(), state, a, codes)
                if expected is not None:
                    report.check(row.refs == expected, f"{row.location}: label requires {' '.join(expected)}, "
                                 f"annotated {' '.join(row.refs)}\n  {row.literal.strip()}")
            except SOURCE_ERRORS as e:
                report.errors.append(f"{row.location}: invalid row label or source binding ({e})\n  {row.literal.strip()}")
    complete = {
        "q4": [MATRIX[MODELS[0]]], "iv": [MATRIX[MODELS[1]]], "q8": [MATRIX[MODELS[2]], "matrix.qwen8_full_completers"],
        "q8_floor": ["reb.q8_arms", "reb.q8_con"], "roofline_xpu": ["reb.roof"], "device": ["reb.sel"],
        "ocr": ["ocrbench.official", "off.p1_cf"], "categories": ["ocrbench.categories", "ocrbench.subsets"],
        "attribution": ["diagnostics.attribution_cells"], "factorial": ["diagnostics.factorial_cells"],
        "replay": ["diagnostics.pixel_k_replay_arms"], "runs": ["reb.runs", "reb.totals"],
        "controller": ["diagnostics.controllers"], "selector_cf": ["off.cf_row"], "textvqa_power": ["off.power"],
    }
    for label, sources in complete.items():
        for name in sources:
            records = a.tables[name]
            keys = records if isinstance(records, dict) else range(len(records))
            expected = Counter(f"@{name}:{key}" for key in keys)
            used = Counter(ref for row in tables[label] for ref in set(row.refs) if ref.startswith(f"@{name}:"))
            report.check(used == expected, f"tab:{label} {name} coverage: missing {list((expected-used).elements())}, "
                         f"duplicated/unexpected {list((used-expected).elements())}")
    report.summary.append("Semantic row coverage: " + ", ".join(f"{k} {len(tables[k])}" for k in
                          ("q4", "iv", "q8", "attribution", "factorial", "replay", "q8_floor", "roofline_xpu", "device")) +
                          f", {len(a.tables['ocrbench.official'])} official OCRBench arms, "
                          f"{len({x['subset'] for x in a.tables['ocrbench.categories']})} categories")


# Match each estimate in its own grammatical position. A sign, CI endpoint, repeated
# denominator or a different GPU's number elsewhere in the paragraph cannot satisfy it.
NUMBER = (r"([+\-−]?(?:(?:\d{1,3}(?:(?:,|\{,\}|\\,)\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
          r"(?:\\times10\^\{[+-]?\d+\}|[eE][+-]?\d+)?"
          r"|(?i:" + "|".join(WORDS) + r"|infinite))")


def canonical(number):
    s = str(number).replace("{,}", "").replace(r"\,", "").replace(",", "")
    if s.lower() in WORDS:
        return str(WORDS.index(s.lower()))
    return re.sub(r"\\times10\^\{([+-]?\d+)\}", lambda m: f"e{int(m[1])}", s)


@dataclass
class Passage:
    name: str
    text: str
    first_line: int
    report: Report

    def claim(self, template, *values):
        parts = template.split("#")
        if len(parts) != len(values) + 1:
            raise ValueError(f"wrong number of verification fields in {template!r}")
        pattern = NUMBER.join(re.escape(p).replace(r"\ ", r"\s+") for p in parts)
        if not parts[0]:
            pattern = r"(?<![\w.+-])" + pattern
        if not parts[-1]:
            pattern += r"(?!\d|\.\d)"
        matches = list(re.finditer(pattern, self.text))
        if len(matches) != 1:
            expected = "".join(part + str(v) for part, v in zip(parts, values)) + parts[-1]
            # Retain the actual TeX even if an edit breaks a unit, delimiter or number syntax.
            anchors = sorted((s.strip() for s in parts if len(s.strip()) >= 5), key=len, reverse=True)
            evidence = ""
            for anchor in anchors:
                lines = [(self.first_line+i, line) for i, line in enumerate(self.text.splitlines()) if anchor in line]
                if len(lines) == 1:
                    n, line = lines[0]
                    evidence = f"\n  manuscript/main.tex:{n}: {line}"
                    break
            self.report.errors.append(f"{self.name}: expected one claim ({len(matches)} found): {expected}{evidence}")
            return
        m = matches[0]
        for i, expected in enumerate(values, 1):
            self.report.comparisons[self.name] += 1
            if canonical(m[i]) != canonical(expected):
                n = self.first_line + self.text.count("\n", 0, m.start(i))
                self.report.errors.append(f"manuscript/main.tex:{n} [{self.name}]: printed {m[i]}, expected {expected}\n  {m[0]}")

    def row(self, priority):
        lines = [(self.first_line + i, s) for i, s in enumerate(self.text.splitlines()) if priority in s.split("&", 1)[0]]
        if len(lines) != 1:
            self.report.errors.append(f"{self.name}: expected one row for {priority!r}, found {len(lines)}")
            return Passage(self.name, "", self.first_line, self.report)
        n, line = lines[0]
        return Passage(self.name, line, n, self.report)


def passages(tex, report):
    sections = {}
    marks = list(re.finditer(r"(?m)^\\section(?=[{*])", tex))
    for i, mark in enumerate(marks):
        end = marks[i+1].start() if i+1 < len(marks) else len(tex)
        label = re.search(r"\\label\{(?:sec|app):([^{}]+)\}", tex[mark.start():end].split("\n", 1)[0])
        if label:
            sections[label[1]] = (mark.start(), end)
    for m in env_blocks(tex, "abstract"):
        sections["Abstract"] = m.span(1)
    for m in env_blocks(tex, "table"):
        if r"\label{tab:deployment}" in m[1] and "discussion" in sections:
            start, end = sections["discussion"]
            if start < m.start() < end:
                sections["tab:deployment"] = m.span(1)
    return {name: Passage(name, tex[start:end], tex.count("\n", 0, start) + 1, report) for name, (start, end) in sections.items()}


def formatted(values, spec, scale=1):
    return [format(x * scale, spec) for x in values]


def interval(metric, spec="+.2f", scale=1, point="delta"):
    return formatted([metric[point], *metric["ci95"]], spec, scale)


def ocr_pair(a, left, right):
    return a.one("ocrbench.primary_contrasts", contrast=left + " − " + right)


def scaled_arm(a, model, op, budget):
    return a.one(MATRIX[model], arm=arm_id(model, op, budget))


def interaction(a, model, operator, budget=25, comparison="25% minus 50%"):
    return a.one("matrix.primary_contrasts", model=model, budget=budget, comparison=comparison,
                 contrast=operator + " − adaptive resize")


def floor_pair(a, op, floor, budget, comparison="vs_F0", previous=0):
    left = f"{op}_f{floor}_{budget}"
    right_op = "naive_resize_raw" if comparison in ("snap_and_floor", "snap_only") else op
    return unique(a.floor["contrasts"], comparison_set=comparison, left=left, right=f"{right_op}_f{previous}_{budget}")


def abstract_checks(p, a):
    c = p.claim
    totals = a.runs["totals"]
    n = a.completion["n"]
    pair = ocr_pair(a, OCR_CODES["PF"], OCR_CODES["P"])
    bypass = unique(a.bypass["comparisons"], left="pixelprune_bypass_only", right=OCR_CODES["P"])
    c("# runs totaling # scheduled evaluation cells, # decoder-prefill timings across # graphics processors",
      len(a.runs["runs"]), totals["vlm_cells"]["scheduled"], totals["roofline"]["timed"], len({x["gpu"] for x in a.curves}))
    c("and # selector timings", totals["selector_replay"]["device_calls"])
    c("crosses at # tokens on T4, # on L4 and # on V100-SXM2", *(roof_values(a.curve(g))["K_cross"] for g in ("T4", "L4", "V100")))
    c("On # official optical character recognition benchmark", a.bypass["n"])
    c(r"a #-token floor recovers # net answers for PixelPrune (# from bypassing small images; cluster Holm $p=#$) while saving #\,ms",
      max(FLOORS), a.bypass["arms"][OCR_CODES["PF"]]["correct"] - a.bypass["arms"][OCR_CODES["P"]]["correct"],
      bypass["wins"] - bypass["losses"], f"{pair['score']['p_boot_holm']:.5f}", f"{-pair['e2e_ttft_ms']['delta']:.2f}")
    c("On # unseen pages across # checkpoints from # families", n, len(MODELS), len({m.split("-")[0] for m in MODELS}))
    clear = [interaction(a, model, "ClearExit")["score"] for model in MODELS]
    grad = interaction(a, MODELS[1], "PreViT")["score"]
    c(r"tightening from #\% to #\% shifts all matched-count", max(BUDGETS), min(BUDGETS))
    c(r"ClearExit: $#$, $#$, $#$ percentage points; none clears #-test Holm adjustment, whereas InternVL3 PreViT-Grad does, $p=#$",
      *formatted([x["delta"] for x in clear], "+.2f", 100), grad["family_size"], f"{grad['p_holm']:.4f}")
    knee = roof_values(a.curve("L4", model=MODELS[2], dtype="bfloat16"))
    c(r"a #-point floor sweep separates sub-millisecond hardware floors ($#$--$#$) from a paid quality floor ($#$)",
      len(FLOORS), knee["K_plat"], knee["K_cross"], max(FLOORS))
    c("compressed arms complete #/# pages where full resolution fails on #/#",
      min(v["completed"] for k, v in a.completion["arms"].items() if k != "full"), n, a.completion["full_failures"], n)
    tail = a.tail["arms"]
    anchor = a.off["original_48"]["models"]["p2"]["arms"]["naive_resize_adapt_25"]
    c(r"On # large document pages at #\%, PixelPrune cuts 95th-percentile latency from # to #\,s (Holm $p=#$), while #\% resizing reaches #\,s on the #-page subset",
      a.tail["n"], 50, *formatted([tail[OCR_CODES[k]]["e2e_ttft_ms"]["p95"]["estimate"] for k in ("RF", "PF")], ".2f", .001),
      f"{a.tail['archived_raw_p95_Holm']:.4f}", 25, f"{anchor['e2e_ttft_ms']['p95']['estimate']/1000:.2f}", anchor["n"])


def setup_checks(p, a):
    c = p.claim
    totals = a.runs["totals"]
    vlm, roof, sel = (totals[key] for key in ("vlm_cells", "roofline", "selector_replay"))
    c(r"Table~\ref{tab:runs} reconciles # scheduled VLM evaluation cells (# live attempts, # shared observations, # scored, # full-arm OOMs) across # archived files, alongside # timed Roofline points (# OOM) and # selector-only device calls (# image--threshold pairs)",
      *(vlm[k] for k in ("scheduled", "attempted", "shared", "scored", "oom")), totals["files"]["archive_files"],
      roof["timed"], roof["oom"], sel["device_calls"], sel["image_threshold_pairs"])
    c("represent # independent documents", vlm["scheduled"])
    # The bundled scorer averages min(1, matches among the nine remaining annotators / 3).
    folds = max(int(k) for rec in a.power["textvqa_by_model"].values() for k in rec["match_count_histogram"])
    ks = (1, 2, 3)
    loo = [sum(min(1, (k - (i < k))/3) for i in range(folds))/folds for k in ks]
    c(r"awards $\min(1,k/#)$ for $k$ matching annotators (#/#/# for $k=#,#,#$)", 3,
      *formatted([min(1, k/3) for k in ks], ".3f"), *ks)
    c("averages # leave-one-annotator-out (LOO) folds (#/#/#)", folds, *formatted(loo, ".3f"))
    c("the full #-fold LOO regrading sensitivity", folds)
    populations = a.off["provenance"]["populations"]
    strata = a.floor["strata"]
    n = sum(strata.values())
    c("contains # unique images disjoint by decoded RGB SHA-256 from all # discovery images: # high-resolution DocVQA pages",
      populations["panel_unique_images"], populations["discovery_unique_images"], strata["DocVQA_highN"])
    c("# other DocVQA pages, # ChartQA, # OCRBench and # TextVQA images", *(strata[k] for k in ("DocVQA_other", "ChartQA", "OCRBench", "TextVQA")))
    sizes = [strata["DocVQA_other"] + strata["DocVQA_highN"], strata["ChartQA"], strata["OCRBench"], strata["TextVQA"]]
    c(r"task weights of #\% DocVQA, #\% ChartQA, #\% OCRBench and #\% TextVQA", *formatted([x/n for x in sizes], ".0f", 100))
    c(r"\texttt{docvqa\_tail\_extra}, $n=#$) yields # pooled large pages", a.tail["extra"], a.tail["n"])
    taus = [a.one("calibration.frozen_thresholds", model=m, budget=b)["tau"] for m in MODELS[:2] for b in BUDGETS]
    c(r"$\tau=#/#/#$ on both Qwen models; $#/#/#$ on InternVL3-8B", *formatted(taus, ".4f"))
    c("official #-question OCRBench spans # unique images", a.bypass["n"], a.bypass["images"])
    c("across # bootstrap draws (seed #)", a.master["bootstrap"]["draws"], a.master["bootstrap"]["seed"])
    c("family (# contrasts for OCRBench, # for the primary multi-budget matrix, # for the controller",
      *(len(a.tables[t]) for t in ("ocrbench.primary_contrasts", "matrix.primary_contrasts", "diagnostics.controller_contrasts")))


def discovery_checks(p, a):
    c = p.claim
    def arm(name):
        return a.one("discovery.qwen4_four", subset="scheduled", arm=name)
    full, resize = arm("full"), arm(OCR_CODES["RF"])
    c(r"native vision encoding consumed #\,ms of Qwen3-VL-4B's #\,ms mean latency across # four-task prompts",
      f"{full['mean_vit_ms']:.1f}", f"{full['mean_model_ttft_ms']:.1f}", full["n"])
    c(r"trailed floored resizing (# at #\,ms)", f"{resize['score']:.3f}", f"{resize['mean_model_ttft_ms']:.1f}")
    c("Random early (#) and uniform grid (#) pruning", *formatted([arm(x)["score"] for x in ("random_early_50", "uniform_grid_50")], ".3f"))
    q = a.one("discovery.qwen4_six_contrasts", contrast="clearexit_L5_adapt_50 − previt_grad_adapt_50")
    iv = a.one("discovery.internvl3_8b_legacy_contrasts", contrast="clearexit_eq_50 − previt_grad_50")
    c(r"On six tasks ($n=#$), ClearExit L5 minus PreViT-Grad was $#$\,pp [$#,#$] (Holm $p=#$)",
      q["n"], *interval(q["score"], "+.2f", 100), f"{q['score']['p_holm']:.3f}")
    c(r"on InternVL3-8B ($n=#$) two-stage ClearExit led PreViT-Grad by $#$\,pp [$#,#$] (Holm $p=#$)",
      iv["n"], f"{100*iv['score']['delta']:.2f}", *formatted(iv["score"]["ci95"], "+.2f", 100), f"{iv['score']['p_holm']:.4f}")


def roof_checks(p, a):
    c = p.claim
    c("summarize all # decoder-prefill curves (# timed points, # OOM)", len(a.curves),
      sum(len(x["rows"]) for x in a.curves), sum(len(x["failed_K"]) for x in a.curves))
    for dtype in ("bfloat16", "float16"):
        c(r"crosses at $K_\times=#,#,#$ for $B=#,#,#$ in both precisions",
          *(roof_values(a.curve("L4", b, dtype=dtype))["K_cross"] for b in (1, 2, 4)), 1, 2, 4)
    bf, fp = (a.curve("L4", dtype=dtype) for dtype in ("bfloat16", "float16"))
    c(r"($K_{256}/K_{32}=#$), so sustained departure begins at $K_{\mathrm{sust}}=#$ (matching \texttt{litmus-01}'s $#$)",
      f"{roof_values(bf)['k256_ratio']:.2f}", roof_values(bf)["K_sustained"],
      roof_values(a.curve("L4", dtype="bfloat16", run="litmus"))["K_sustained"])
    steps = [100 * (unique(x["rows"], K=352)["median_ms"]/unique(x["rows"], K=320)["median_ms"] - 1) for x in (bf, fp)]
    c(r"($#\%$ in BF16, $#\%$ in FP16; $M=#$ total tokens)", *formatted(steps, "+.1f"), unique(fp["rows"], K=352)["total_tokens"])
    q8 = [roof_values(a.curve("L4", b, MODELS[2], "bfloat16")) for b in (1, 2, 4)]
    c(r"replicates $B=1$ ($K_\times=#$, $K_{\mathrm{plat}}=#$) exactly across sessions and drops to $K_\times=#$ at $B=2,4$",
      q8[0]["K_cross"], q8[0]["K_plat"], q8[1]["K_cross"])
    t4, l4, v100 = [roof_values(a.curve(g)) for g in ("T4", "L4", "V100")]
    c(r"T4 lowers Qwen3-VL-4B's crossing to $K_\times=#$ ($B=1$) and $#$ ($B=2,4$)", t4["K_cross"], roof_values(a.curve("T4", 2))["K_cross"])
    c(r"prefill from # to #\,ms ($#\times$), versus $#\times$ on L4 FP16 (# to #\,ms)",
      *formatted([t4["k32_ms"], t4["k256_ms"], t4["k256_ratio"], l4["k256_ratio"], l4["k32_ms"], l4["k256_ms"]], ".2f"))
    vs = [roof_values(a.curve("V100", b)) for b in (1, 2, 4)]
    c(r"both T4 and L4: $K_\times=#,#,#$ for $B=1,2,4$", *(x["K_cross"] for x in vs))
    c(r"baseline across batch sizes (#, # and #\,ms)", *formatted([x["k32_ms"] for x in vs], ".2f"))
    c(r"until $K=#$ ($K_{256}/K_{32}=#$)", v100["K_cross"], f"{v100['k256_ratio']:.2f}")


def ocr_checks(p, a):
    c = p.claim
    rec = {k: a.one("ocrbench.official", arm=v) for k, v in OCR_CODES.items()}
    c("On the official #-prompt OCRBench (# unique images", a.bypass["n"], a.bypass["images"])
    c(r"full resolution answers # correctly at #\,ms", rec["F"]["correct"], f"{rec['F']['mean_e2e_ttft_ms']:.1f}")
    c(r"($\tau=0$) answers # at #\,ms", rec["P0"]["correct"], f"{rec['P0']['mean_e2e_ttft_ms']:.1f}")
    c(r"(\path{pixelprune_adapt_50}) scores # at #\,ms", rec["PF"]["correct"], f"{rec['PF']['mean_e2e_ttft_ms']:.1f}")
    vs_full = ocr_pair(a, OCR_CODES["RF"], "full")["score"]
    c(r"at #\,ms with # correct ($#$\,pp [$#,#$] vs.\ full; cluster-bootstrap Holm $p=#$, promptwise exact McNemar Holm $p=#$)",
      f"{rec['RF']['mean_e2e_ttft_ms']:.1f}", rec["RF"]["correct"], *interval(vs_full, "+.2f", 100),
      f"{vs_full['p_boot_holm']:.3f}", f"{vs_full['p_holm']:.3f}")
    for prefix, subset, codes in [("document-oriented VQA", "Doc-oriented VQA", ("RF", "PF")),
                                 ("key information extraction", "Key Information Extraction", ("PF", "RF"))]:
        x, y = [a.one("ocrbench.categories", subset=subset, arm=OCR_CODES[k]) for k in codes]
        c(prefix + r" (# vs.\ #/#)", x["correct"], y["correct"], y["n"])
    disjoint = [a.one("ocrbench.subsets", subset="image_disjoint_from_legacy_400", arm=OCR_CODES[k]) for k in ("RF", "PF")]
    c("On the # prompts image-disjoint from the legacy #-prompt subset, they score # and #",
      disjoint[0]["n"], a.one("ocrbench.subsets", subset="in_legacy_400", arm="full")["n"], *(x["correct"] for x in disjoint))
    pix = ocr_pair(a, OCR_CODES["PF"], OCR_CODES["P"])
    resize = ocr_pair(a, OCR_CODES["RF"], OCR_CODES["R"])
    def net(x):
        return x["wins"] - x["losses"]
    pix_b = unique(a.bypass["comparisons"], left="pixelprune_bypass_only", right=OCR_CODES["P"])
    res_b = unique(a.bypass["comparisons"], left="resize_bypass_only", right=OCR_CODES["R"])
    res_large = unique(a.bypass["comparisons"], left="resize_bypass_only", right=OCR_CODES["RF"])
    scientific = format(pix["score"]["p_holm"], ".2e").replace("e-0", "e-")
    c(r"lifts accuracy from # to # ($#$\,pp [$#,#$]; image-cluster Holm $p=#$, promptwise exact McNemar Holm $p=#$)",
      rec["P"]["correct"], rec["PF"]["correct"], *interval(pix["score"], "+.2f", 100), f"{pix['score']['p_boot_holm']:.5f}", scientific)
    c(r"\emph{reducing} mean E2E TTFT by $#$\,ms", f"{-pix['e2e_ttft_ms']['delta']:.2f}")
    c("# of the # net recovered answers (# wins, # losses) arise on the # small prompts", net(pix_b),
      rec["PF"]["correct"]-rec["P"]["correct"], pix_b["wins"], pix_b["losses"], a.bypass["small_n"])
    small = a.one("ocrbench.mechanism_contrasts", stratum="N≤256", contrast=pix["contrast"])
    c(r"avoids running its selector ($#$\,ms)", f"{small['e2e_ttft_ms']['delta']:+.2f}")
    stratum = "N>256, raw K<256"
    big = a.one("ocrbench.mechanism_contrasts", stratum=stratum, contrast=pix["contrast"])
    discord = big["score"]["mcnemar"]
    c(r"on the # larger prompts with raw $K<256$ (mean $K=#{\to}#$) adds only # net items ($#$\,pp [$#,#$], Holm $p=#$) at $#$",
      big["n"], *formatted([a.one("ocrbench.mechanism_arms", stratum=stratum, arm=OCR_CODES[k])["mean_kept"] for k in ("P", "PF")], ".0f"),
      discord["left_only"]-discord["right_only"], *interval(big["score"], "+.2f", 100), f"{big['score']['p_boot_holm']:g}", f"{big['e2e_ttft_ms']['delta']:+.2f}")
    arms = a.bypass["arms"]
    bp, br = arms["pixelprune_bypass_only"], arms["resize_bypass_only"]
    c(r"bypass-only policy reaches #/# at #\,ms ($#$\,ms vs.\ raw PixelPrune)", bp["correct"], bp["n"],
      f"{bp['mean_e2e_ms']['estimate']:.1f}", f"{pix_b['delta_mean_e2e_ms']['estimate']:+.2f}")
    gain = rec["RF"]["correct"] - rec["R"]["correct"]
    c(r"gains # net answers over \path{naive_resize_50} ($#$\,pp [$#,#$]; cluster Holm $p=#$, exact McNemar Holm $p=#$) at $#$\,ms",
      gain, *interval(resize["score"], "+.2f", 100), f"{resize['score']['p_boot_holm']:.5f}", f"{resize['score']['p_holm']:.3g}", f"{resize['e2e_ttft_ms']['delta']:+.2f}")
    c(r"bypass-only resizing recovers # of the # answers (#/# at #\,ms; # wins, # losses",
      net(res_b), gain, br["correct"], br["n"], f"{br['mean_e2e_ms']['estimate']:.1f}", res_b["wins"], res_b["losses"])
    c("leaving # net answers across the # larger prompts (# wins, # losses)", -net(res_large), a.bypass["large_n"], res_large["losses"], res_large["wins"])


def device_checks(p, a):
    c = p.claim
    sels = a.tables["reb.sel"]
    gpus = ("L4", "T4", "V100")
    n = a.selectors[0]["n"]
    c("the exact same # Qwen3-VL-4B images", n)
    c("return #/# identical masks", a.selectors[0]["exact_masks"], n)
    hashes = unique(a.selectors, gpu="T4", tau=0)["mask_sha256_parity_vs_l4_p0"]
    c("digests on #/# images", hashes["matches"], hashes["total"])
    c(r"cold first call (#/#/#\,ms on L4/T4/V100), reaching warm medians of #, # and #\,ms",
      *formatted([sels[g+"_0"][k] for k in ("call1_gpu", "warm_med_gpu") for g in gpus], ".2f"))
    c(r"At calibrated $\tau=#$", f"{sels['L4_pos']['tau']:.4f}")
    pos = [sels[g+"_pos"] for g in gpus]
    cpu = [x["all_mean_cpu"] for x in pos]
    c(r"from $\approx#$--$#$\,ms on CPU to #\,ms on L4 ($#\times$), #\,ms on T4 ($#\times$) and #\,ms on V100-SXM2 ($#\times$)",
      *formatted([min(cpu), max(cpu)], ".0f"), *formatted([x[k] for x in pos for k in ("all_mean_gpu", "ratio")], ".2f"))


def panel_checks(p, a):
    c = p.claim
    n = a.floor["n"]
    c(r"Across all # panel page--model--budget triples (# pages $\times$ # checkpoints $\times$ # budgets)",
      n*len(MODELS)*len(BUDGETS), n, len(MODELS), len(BUDGETS))
    clear = [interaction(a, m, "ClearExit")["score"] for m in MODELS]
    grad = interaction(a, MODELS[1], "PreViT")["score"]
    c(r"the primary #-contrast Holm threshold ($p_{\mathrm{H},75}=#, #, #$)", grad["family_size"], *formatted([x["p_holm"] for x in clear], ".3f"))
    c(r"PreViT-Grad interaction clears it ($#$\,pp, $p_{\mathrm{H},75}=#$)", f"{100*grad['delta']:+.2f}", f"{grad['p_holm']:.4f}")
    power = a.tables["off.power"]
    bounds = [v for k in ("mde_05", "mde_6", "mde_75") for v in (min(x[k] for x in power), max(x[k] for x in power))]
    c(r"MDEs span #--#\,pp uncorrected, #--#\,pp at $\alpha=0.05/6$, and #--#\,pp at $\alpha=0.05/75$", *formatted(bounds, ".2f"))
    sig = [x["holm_6"] for x in power if x["holm_6"] < .05]
    c(r"in an exploratory #-test Holm sensitivity restricted to the matched-$K$ interactions, # of # clear 0.05 ($#, #, #, #$)",
      len(power), len(sig), len(power), *formatted(sig, ".4f"))
    pixel = [interaction(a, m, "adaptive PixelPrune")["score"] for m in (MODELS[0], MODELS[2])]
    c(r"large Qwen PixelPrune interactions ($#$ and $#$\,pp, both $p_{\mathrm{H},75}=#$)",
      *formatted([x["delta"] for x in pixel], "+.2f", 100), f"{pixel[0]['p_holm']:.4f}")
    c(r"($r_\Sigma=#$ vs.\ $#$ at 25\%)", *formatted([scaled_arm(a, MODELS[0], op, 25)["pooled_retention"]
                                                          for op in ("PixelPrune floored", "Floored scaling")], ".3f"))
    checks = a.off["timers"]["checks"]["all_successful_arm_rows"]
    c(r"positive latency on all # successful confirmation arm observations ($\min=#$\,ms",
      checks["n"], f"{checks['min_e2e_no_selector_ms']:.2f}")
    cf = a.tables["off.cf_row"]
    for part, label in zip(("p1", "p2", "p3", "p4"), ("OCRBench", *MODELS)):
        r = cf[part+"_50"]
        c(r"from $#$ to $#$\,ms [$#,#$] on " + label, *formatted([r[k] for k in ("dm", "dc", "dc0", "dc1")], "+.1f"))
    for i, model in enumerate(MODELS, 2):
        r = cf[f"p{i}_25"]
        rt = scaled_arm(a, model, "Floored scaling", 25)["mean_e2e_ttft_ms"]
        c(model + r" ($#$ vs.\ $#$\,ms)", f"{r['cf']:.1f}", f"{rt:.0f}")
    c(r"and only $#$\,ms faster", f"{-cf['p4_25']['dc']:.1f}")
    c(r"while losing $#$, $#$ and $#$\,pp", *formatted([-interaction(a, m, "adaptive PixelPrune", comparison="level")["score"]["delta"]
                                                          for m in MODELS], ".1f", 100))
    selectors = [scaled_arm(a, m, "ClearExit", b)["mean_selector_ms"] for m in MODELS for b in BUDGETS]
    c(r"ClearExit's selector adds only #--#\,ms", *formatted([min(selectors), max(selectors)], ".0f"))
    changed, total = a.power["changed_textvqa_cells"], a.power["total_textvqa_cells"]
    c("LOO evaluator changes #/# arm--page scores", changed, total)
    clear_loo = [unique(a.power["interactions"], model=m, contrast="ClearExit − adaptive resize")["leave_one_out"] for m in MODELS]
    c(r"ClearExit interactions shift from $#, #, #$\,pp to $#, #, #$\,pp ($p_{\mathrm{H},75}=#, #, #$)",
      *formatted([x["delta"] for x in clear], "+.2f", 100), *formatted([x["effect_pp"] for x in clear_loo], "+.2f"),
      *formatted([x["p_holm_75"] for x in clear_loo], ".3f"))
    grad_loo = unique(a.power["interactions"], model=MODELS[1], contrast="PreViT − adaptive resize")["leave_one_out"]
    c(r"PreViT-Grad stays significant at $#$\,pp ($p_{\mathrm{H},75}=#$)", f"{grad_loo['effect_pp']:+.2f}", f"{grad_loo['p_holm_75']:.4f}")
    density = a.tables["matrix.density_interactions"]
    c(r"yielded #/# Holm-significant density interactions (at 25\%, panel-weighted $#$, $#$, $#$\,pp",
      sum(x["score"]["p_holm"] < .05 for x in density), len(density),
      *formatted([unique(density, model=m, budget=25, stratum="panel-weighted")["score"]["delta"] for m in MODELS], "+.2f", 100))


def completion_checks(p, a):
    c = p.claim
    q = a.completion
    n, done, failed = q["n"], q["full_completers"], q["full_failures"]
    full, resized = (q["arms"][arm] for arm in ("full", "naive_resize_adapt_25"))
    unconditional = a.one(MATRIX[MODELS[2]], arm="full")["score_sum"] / n
    failures = Counter(x["original_tokens"] for x in q["failure_pages"])
    c("full summarizes its #/# successful requests (# OOMs); every compressed arm reflects #/# completions",
      done, n, failed, resized["completed"], n)
    c("on #/# high-resolution DocVQA pages", failed, n)
    c(r"(# with $N=#$, # with $#$, # with $#$)", *(val for k, count in failures.most_common() for val in (count, k)))
    c("observed #/# failures in every compressed arm", max(n-v["completed"] for k, v in q["arms"].items() if k != "full"), n)
    c(r"yields # for full versus # for 25\% floored resizing (which scored # on all # failed pages)",
      f"{unconditional:.3f}", f"{resized['score_zero_for_failure_160']['estimate']:.3f}", f"{resized['score_on_9_full_oom']['estimate']:.1f}", failed)
    c("full's unconditional empirical p95 is #", q["full_unconditional_p95_if_failed_TTFT_is_infinite"])
    pair = resized["paired_151_vs_full"]
    c(r"Conditioned on the # common completers, 25\% floored resizing scores # vs.\ # ($#$\,pp [$#,#$], Holm $p=#$) while saving #\,ms",
      done, *formatted([x["common_151"]["mean_score"]["estimate"] for x in (resized, full)], ".3f"),
      *interval(pair["score"], "+.2f", 100), f"{pair['score']['p_holm']:g}", f"{-pair['e2e_ttft_ms']['delta']:.0f}")
    pix, scale = (scaled_arm(a, MODELS[2], k, 50) for k in ("PixelPrune floored", "Floored scaling"))
    c(r"on all-# mean latency (# vs.\ #\,ms), but reverses on the # common completers (# vs.\ #\,ms)",
      n, *formatted([x["mean_e2e_ttft_ms"] for x in (pix, scale)], ".0f"), done,
      *formatted([q["arms"][x["arm"]]["common_151"]["e2e_ttft_ms"]["mean"]["estimate"] for x in (pix, scale)], ".0f"))
    c(r"stats are among its #/# successes (unconditional score assigning 0 to the # OOM failures is #; unconditional empirical p95 is infinite because $#/#=#\%$ fail)",
      done, n, failed, f"{unconditional:.3f}", failed, n, f"{100*failed/n:.3f}")
    for m, template in [(MODELS[0], r"ticks up from # at 50\% to # at 25\% ($#$\,pp [$#,#$], Holm $p=#$"),
                        (MODELS[2], r"and from # to # on Qwen3-VL-8B ($#$\,pp [$#,#$], Holm $p=#$")]:
        move = a.one("matrix.resize_25_vs_50", model=m, stratum="all")
        score = a.one("matrix.resize_budget_contrasts", model=m, stratum="all")["score"]
        c(template, *formatted([move["score50"], move["score25"]], ".4f"), *interval(score, "+.2f", 100), f"{score['p_holm']:g}")
    move = a.one("matrix.resize_25_vs_50", model=MODELS[0], stratum="all")
    c("# pages rose, # fell, # tied", *(move[k] for k in ("score_up", "score_down", "score_tied")))
    text = a.one("matrix.resize_25_vs_50", model=MODELS[0], stratum="TextVQA")
    c(r"all # TextVQA pages became newly floor-bound at 25\% (contributing $#$\,pp", text["newly_floor_bound"], f"{100*text['contribution_to_panel']:+.3f}")
    weighted = [a.one("matrix.weighted", model=MODELS[2], arm=arm_id(MODELS[2], op, 25)) for op in ("Floored scaling", "ClearExit")]
    c(r"gap from #/# to #/# (# vs.\ #\,ms", *formatted([scaled_arm(a, MODELS[2], op, 25)["score"] for op in ("Floored scaling", "ClearExit")], ".3f"),
      *formatted([x["equal_task_natural_doc"] for x in weighted], ".3f"), *formatted([x["equal_task_natural_doc_e2e_ms"] for x in weighted], ".0f"))
    score = a.one("matrix.resize_budget_contrasts", model=MODELS[1], stratum="all")["score"]
    high = a.one("matrix.resize_25_vs_50", model=MODELS[1], stratum="DocVQA_highN")
    c(r"drops score by #\,pp [$#,#$] (Holm $p=#$; high-resolution DocVQA contributes $#$\,pp)",
      f"{-100*score['delta']:.2f}", *formatted(score["ci95"], "+.2f", 100), f"{score['p_holm']:.4f}", f"{100*high['contribution_to_panel']:+.3f}")
    c("targets unattainable on #/#/# of # pages", *(scaled_arm(a, MODELS[1], "Floored scaling", b)["unattainable_target"] for b in BUDGETS), n)


def floor_checks(p, a):
    c = p.claim
    arms = a.floor["arms"]
    resize, pixel = "naive_resize_s32", "pixelprune_tau"
    knee = roof_values(a.curve("L4", model=MODELS[2], dtype="bfloat16"))
    c(r"L4 Roofline plateau ($K_{\mathrm{plat}}=#$, $K_\times=#$) and the frozen confirmation policy ($F=#$)",
      knee["K_plat"], knee["K_cross"], max(FLOORS))
    c(r"interleaved sweep of all # arms on \texttt{panel\_160}", len(arms))
    floors = sorted({int(arm.split("_")[-2][1:]) for arm in arms})
    c(r"($F\in\{#,#,#,#,#\}$ with $q=32$ snapping", *floors)
    c(r"and $F\in\{#,#,#,#,#\}$ for PixelPrune, at #\% and #\%", *floors, min(BUDGETS), max(BUDGETS))
    c("# live and # shared observations, # OOM)", *(sum(x[k] for x in arms.values()) for k in ("live_count", "shared_count", "oom_count")))
    parity = a.floor["shield_p4_reconciliation"]
    pairs = parity["arms"]
    count = sum(x["n"] for x in pairs)
    c(r"Across all # overlapping cells ($#\times#$)", count, len(pairs), a.floor["n"])
    c(r"matched #/# identically, while cross-session mean TTFT drifted by $#$ to $#$\,ms",
      sum(x["identical_predictions"] for x in pairs), count,
      *formatted([fn(x["e2e_ttft_ms"]["mean"]["delta_ms"] for x in pairs) for fn in (min, max)], "+.1f"))
    for op in (resize, pixel):
        low = [floor_pair(a, op, f, 25) for f in (64, 96)]
        scores = formatted([x["score"]["delta_pp"] for x in low], "+.2f")
        ms = formatted([x["mean_e2e_ttft_ms"]["delta"] for x in low], "+.2f")
        if op == resize:
            c(r"$#$ to $#$\,pp for only $#$ to $#$\,ms on snapped resizing", *scores, *ms)
        else:
            c(r"$#$ to $#$\,pp ($p_{\mathrm{H}}\leq#$) for $#$ to $#$\,ms on PixelPrune",
              *scores, f"{max(x['score']['p_holm'] for x in low):.4f}", *ms)
    steps = [floor_pair(a, op, 256, 25, "consecutive", 128) for op in (resize, pixel)]
    # The single multiplier summarizes both 25% operators: incremental cost from
    # 128 to 256 divided by the cumulative cost up to 128, pooled across operators.
    earlier = [floor_pair(a, op, 128, 25) for op in (resize, pixel)]
    multiplier = sum(x["mean_e2e_ttft_ms"]["delta"] for x in steps) / sum(x["mean_e2e_ttft_ms"]["delta"] for x in earlier)
    c(r"incurring a $#\times$ larger latency step", f"{multiplier:.0f}")
    c(r"($#$\,ms on resizing and $#$\,ms on PixelPrune for $128{\to}256$, both $p_{\mathrm{H}}=#$)",
      *formatted([x["mean_e2e_ttft_ms"]["delta"] for x in steps], "+.2f"), f"{steps[0]['mean_e2e_ttft_ms']['p_holm']:.4f}")
    c(r"additional $#$\,pp (resizing) and $#$\,pp (PixelPrune, $p_{\mathrm{H}}=#$)",
      *formatted([x["score"]["delta_pp"] for x in steps], "+.2f"), f"{steps[1]['score']['p_holm']:.4f}")
    both = floor_pair(a, resize, 256, 25, "snap_and_floor")
    c(r"versus raw $F=0$ yields $#$\,pp [$#,#$] ($p_{\mathrm{H}}=#$) at $#$\,ms",
      *interval(both["score"], "+.2f", 100), f"{both['score']['p_holm']:.4f}", f"{both['mean_e2e_ttft_ms']['delta']:+.2f}")
    matched = [x for x in a.floor["contrasts"] if x["comparison_set"] == "matched_F" and x["budget_pct"] == 25]
    ranges = [format(fn(x[k][v] for x in matched), spec) for k, v, spec in
              [("score", "delta_pp", "+.2f"), ("mean_e2e_ttft_ms", "delta", "+.1f")] for fn in (min, max)]
    c(r"trails snapped resizing by $#$ to $#$\,pp and adds $#$ to $#$\,ms (all Holm $p=#$)", *ranges, f"{matched[0]['score']['p_holm']:.4f}")
    pp128 = floor_pair(a, pixel, 128, 50)
    c(r"resizing scores identically (#) across $F=0$--$128$ and dips descriptively at $F=256$ (#, $#$\,ms)",
      f"{arms[resize+'_f0_50']['mean_score']:.3f}", f"{arms[resize+'_f256_50']['mean_score']:.3f}",
      f"{floor_pair(a, resize, 256, 50)['mean_e2e_ttft_ms']['delta']:+.2f}")
    c(r"PixelPrune captures #\% of its $F=256$ score (#) by $F=128$ while running #\,ms faster than raw ($p_{\mathrm{H}}=#$)",
      f"{100*arms[pixel+'_f128_50']['mean_score']/arms[pixel+'_f256_50']['mean_score']:.0f}", f"{arms[pixel+'_f256_50']['mean_score']:.3f}",
      f"{-pp128['mean_e2e_ttft_ms']['delta']:.2f}", f"{pp128['mean_e2e_ttft_ms']['p_holm']:.4f}")
    step = floor_pair(a, pixel, 256, 50, "consecutive", 128)
    c(r"from 128 to 256 adds $#$\,ms for # extra score", f"{step['mean_e2e_ttft_ms']['delta']:+.2f}",
      f"{step['score']['delta_pp'] or 0:g}")  # A verbal zero has no sign.
    snap = [floor_pair(a, resize, 0, b, "snap_only") for b in (25, 50)]
    c(r"\texttt{s32} minus \texttt{raw} is $#$\,pp [$#,#$] ($#$\,ms) at 25\% and $#$\,pp [$#,#$] ($#$\,ms) at 50\%",
      *(v for x in snap for v in (*interval(x["score"], "+.2f", 100), f"{x['mean_e2e_ttft_ms']['delta']:+.2f}")))
    c(r"unchanged across $F$ (#/#\,ms at 25\%; #/#\,ms at 50\%)",
      *formatted([arms[f"{op}_f0_{b}"]["p95_e2e_ttft_ms"] for b in (25, 50) for op in (resize, pixel)], ".0f"))


def tail_checks(p, a):
    c = p.claim
    tail = a.tail
    c(r"Combining the # high-resolution panel pages ($N>4096$) with all # additional eligible validation pages yields # pooled DocVQA scans",
      tail["panel"], tail["extra"], tail["n"])
    c(r"# groups were restored by the $F=256$ floor on every one of the # pages", tail["total_groups_restored"], tail["n"])
    c(r"retain #\% of pooled tokens versus #\% for floored resizing",
      *formatted([tail["score_and_retention"][OCR_CODES[k]]["pooled_retention"] for k in ("PF", "RF")], ".1f", 100))
    pairs = [a.one("tail.paired_tail", subset=s, contrast=OCR_CODES["PF"]+" − "+OCR_CODES["RF"]) for s in ("panel", "extra", "pooled")]
    pooled = pairs[-1]
    c(r"reduces pooled p95 from # to #\,ms ($\Delta=#$\,ms [$#,#$], Holm $p=#$",
      *formatted([tail["arms"][OCR_CODES[k]]["e2e_ttft_ms"]["p95"]["estimate"] for k in ("RF", "PF")], ".2f"),
      *interval(pooled["p95_e2e_ms"], "+.0f"), f"{pooled['p95_e2e_ms']['p_holm']:.4f}")
    c(r"mean latency differs by only $#$\,ms [$#,#$]", *interval(pooled["e2e_ttft_ms"], "+.0f"))
    mean, p95 = (a.tables["off.cf_row"]["tail_"+k] for k in ("mean", "p95"))
    c(r"Removing the #\,ms mean selector overhead widens the counterfactual win to $#$\,ms [$#,#$] mean and $#$\,ms [$#,#$] p95 (# vs.\ #\,ms)",
      f"{mean['sel']:.1f}", *formatted([x[k] for x in (mean, p95) for k in ("dc", "dc0", "dc1")], "+.0f"),
      f"{p95['cf']:.0f}", f"{tail['arms'][OCR_CODES['RF']]['e2e_no_selector_ms']['p95']['estimate']:.0f}")
    c(r"panel # ($#$\,pp [$#,#$]) and extra # ($#$\,pp [$#,#$]), pooling to $#$\,pp [$#,#$] (all Holm $p=#$)",
      pairs[0]["n"], *interval(pairs[0]["score"], "+.2f", 100), pairs[1]["n"], *interval(pairs[1]["score"], "+.2f", 100),
      *interval(pooled["score"], "+.2f", 100), f"{pooled['score']['p_holm']:g}")
    r0 = a.one("matrix.qwen3_4b_main_strata", arm="pixelprune_tau0", stratum="DocVQA_highN")
    c(r"$\tau=0$ also reaching #\,ms p95 on the panel #", f"{r0['p95_e2e_ttft_ms']:.0f}", r0["n"])
    original = a.off["original_48"]["models"]
    for part, model in zip(("p2", "p3", "p4"), MODELS):
        resize, pixel = (arm_id(model, k, b) for k, b in (("Floored scaling", 25), ("PixelPrune floored", 50)))
        records = original[part]["arms"]
        left, right = records[resize], records[pixel]
        pair = unique(original[part]["cross_budget_pairs"], left=resize, right=pixel)
        def stats(x):
            return [f"{x['mean_score']['estimate']:.3f}", *formatted([x["e2e_ttft_ms"][k]["estimate"] for k in ("mean", "p95")], ".0f")]
        ci = interval(pair["score"], "+.2f", 100)
        if part == "p2":
            c(r"resize anchor on the original # large pages", pair["n"])
            c(r"25\% floored resizing achieves # score at #\,ms mean and #\,ms p95", *stats(left))
            c(r"by $#$\,ms mean and $#$\,ms p95 with $#$\,pp [$#,#$] score difference",
              f"{pair['e2e_ttft_ms']['delta']:+.0f}", f"{pair['p95_delta_ms']['estimate']:+.0f}", *ci)
        elif part == "p4":
            c(r"over the same # pages, 25\% floored resizing scores # at #\,ms mean / #\,ms p95 versus # / #\,ms / #\,ms for 50\% PixelPrune ($#$\,pp [$#,#$])",
              pair["n"], *stats(left), *stats(right), *ci)
        else:
            c(r"on those # scans: # vs.\ # for 50\% tile PixelPrune ($#$\,pp [$#,#$])",
              pair["n"], stats(left)[0], stats(right)[0], *ci)


def controller(a):
    return [r for r in a.tables["diagnostics.controller_contrasts"] if "_resize_adapt_" in r["contrast"]]


def controller_checks(p, a):
    c = p.claim
    rows = controller(a)
    latencies = [x["e2e_ttft_ms"]["delta"] for x in rows]
    lat = rows[0]["e2e_ttft_ms"]
    c(r"fixed floored native scaling ($#$ to $#$\,ms; all #/# clear the #-comparison Holm family at $p=#$)",
      *formatted([min(latencies), max(latencies)], "+.1f"), sum(x["e2e_ttft_ms"]["p_holm"] < .05 for x in rows),
      len(rows), lat["family_size"], f"{lat['p_holm']:.4f}")
    scores = [x["score"]["delta"] for x in rows]
    counts = a.one("diagnostics.controllers", model=MODELS[1], budget=25)["branch_counts"]
    c(r"none surviving Holm; $#$\,pp on Qwen3-VL-4B 50\% to $#$\,pp on InternVL3-8B 25\%, where it routed # full / # scaling / # ClearExit",
      *formatted([max(scores), min(scores)], "+.2f", 100), *(counts.get(k, 0) for k in ("full", "resize", "clearexit")))
    repeats = a.tables["diagnostics.repeat_stability"]
    cvs = [r["median_cv_pct"] for r in repeats]
    c(r"#-repeat first-token checks on # pages per pair showed #--#\% median within-page CV and #\% identical first tokens",
      repeats[0]["observations"]//repeats[0]["n"], repeats[0]["n"], *formatted([min(cvs), max(cvs)], ".1f"),
      f"{100*sum(r['identical_first_token'] for r in repeats)/sum(r['n'] for r in repeats):.0f}")


def diagnostics_checks(p, a):
    c = p.claim
    def glyph(model, layer):
        return a.one("glyph.figure2_layers", model=model, layer=layer)
    g = glyph(MODELS[0], "block_5")
    c("foreground separability on # rendered pages", len(a.tables["glyph.reference_pages"]))
    c("yields raw AUROC # [#, #]", *interval(g["patch_r0"], ".3f", point="mean"))
    c("collapses raw AUROC to # [#, #]", *interval(g["group_r0"], ".3f", point="mean"))
    vals = []
    for kind in ("patch", "group"):
        effect = g[kind+"_r1_minus_raw"]
        vals.extend([f"{g[kind+'_r1']['mean']:.3f}", f"{effect['mean']:+.3f}", *formatted(effect["ci95"], ".3f")])
    c(r"restores both to # ($#$ [#, #]) and # ($#$ [#, #])", *vals)
    g = glyph(MODELS[0], "block_11")
    c("Patch-first rank-1 and rank-2 give # and #", *formatted([g[k]["mean"] for k in ("patch_r1", "patch_r2")], ".3f"))
    last = max((x for x in a.tables["glyph.figure2_layers"] if x["model"] == MODELS[2] and x["layer"].startswith("block_")),
               key=lambda x: int(x["layer"].split("_")[-1]))
    c("patch-first rank-1 reaches #; on Qwen3-VL-8B's final block (effective rank #), raw AUROC climbs from # to # after rank-1",
      f"{glyph(MODELS[1], 'block_5')['patch_r1']['mean']:.3f}",
      *formatted([last[k]["mean"] for k in ("effective_rank", "patch_r0", "patch_r1")], ".3f"))
    c("rank-1 AUROCs fall to # (Qwen3-VL-4B), # (InternVL3-8B) and # (Qwen3-VL-8B)",
      *formatted([glyph(m, "final_projector" if m == MODELS[1] else "final_merger")["patch_r1"]["mean"] for m in MODELS], ".3f"))
    geo = a.tables["diagnostics.geo_effect"][0]
    pre, post = (a.one("diagnostics.geo_arms", arm=f"geoprune_{pos}_merger_matched_50") for pos in ("pre", "post"))
    c(r"On # DocVQA pages at matched $K$ (mean $K=#$, Qwen3-VL-4B)", geo["n"], f"{pre['mean_kept']:.2f}")
    c(r"merger reaches # versus # post-merger ($#$\,pp [$#,#$], $p=#$)",
      *formatted([pre["score"], post["score"]], ".3f"), *interval(geo["score"], "+.2f", 100), f"{geo['score']['p_holm']:.3f}")
    c(r"by $#$\,ms [$#,#$] (selector time falls from # to #\,ms)", *interval(geo["e2e_ttft_ms"]),
      *formatted([post["mean_selector_ms"], pre["mean_selector_ms"]], ".2f"))
    attr = a.off["internvl_attribution"]
    cells = attr["arms"]
    c("across # panel pages (# DocVQA, # OCRBench). All # arms", attr["n"], attr["composition"]["DocVQA"], attr["composition"]["OCRBench"], len(cells))
    baseline = cells["residual_absent_sobel0_anchors0"]["mean_score"]["estimate"]
    cached = cells["residual_cached_L5_sobel0_anchors0"]["mean_score"]["estimate"]
    c(r"baseline (#), cached L5 residuals and Sobel edges each lift score to # ($#$\,pp)",
      f"{baseline:.3f}", f"{cached:.3f}", f"{100*(cached-baseline):+.1f}")
    marginal = a.one("diagnostics.attribution_effects", contrast="cached_L5 − absent")["score"]
    c(r"marginal cached-minus-absent effect of $#$\,pp [$#,#$] (Holm $p=#$)", *interval(marginal, "+.2f", 100), f"{marginal['p_holm']:.4f}")
    absent, cached = "residual_absent_sobel1_anchors1", "residual_cached_L5_sobel1_anchors1"
    conditional = unique(attr["pairs_manifest_order"], left=cached, right=absent, exploratory=False)
    c(r"already active (#), however, adding cached L5 changes score to #: a paired conditional contrast of $#$\,pp [$#,#$] and $#$\,ms [$#,#$] E2E ($#$\,ms selector) in frozen manifest order",
      *formatted([cells[k]["mean_score"]["estimate"] for k in (absent, cached)], ".3f"), *interval(conditional["score"], "+.2f", 100),
      *interval(conditional["e2e_ttft_ms"]), f"{cells[cached]['mean_selector_ms']['estimate']-cells[absent]['mean_selector_ms']['estimate']:+.2f}")
    old = attr["archived_summary_rounded"]
    c(r"printed [$#,#$]\,pp and [$#,#$]\,ms", *formatted(old["ci95_pp"]+old["ci95_e2e_ms"], "+.2f"))
    exploratory = unique(attr["pairs_manifest_order"], left=absent, right="previt_grad_matched_50", exploratory=True)
    c(r"panel lead over PreViT-Grad (# vs.\ # at 50\%)", *formatted([scaled_arm(a, MODELS[1], op, 50)["score"] for op in ("ClearExit", "PreViT-Grad")], ".3f"))
    c(r"same # pages gives an exploratory difference of $#$\,pp [$#,#$] at $#$\,ms [$#,#$]", attr["n"], *interval(exploratory["score"], "+.2f", 100), *interval(exploratory["e2e_ttft_ms"]))


def control_checks(p, a):
    c = p.claim
    floor, snap = [a.one("diagnostics.factorial_effects", native_N="257–512", contrast=k+" marginal main effect") for k in ("Floor", "Snap32")]
    total = sum(x["n"] for x in a.tables["diagnostics.factorial_cells"] if x["arm"] == "resize_floor0_snap0")
    c("In the #-page Qwen3-VL-4B resize factorial", total)
    c(r"stratum ($n=#$) yields a marginal floor effect of $#$\,pp [$#,#$] versus $#$\,pp [$#,#$] for snapping (both Holm $p=#$)",
      floor["n"], *interval(floor["score"], "+.2f", 100), *interval(snap["score"], "+.2f", 100), f"{floor['score']['p_holm']:g}")
    donors = a.off["pixel_k_replay"]["rows"]
    def replay(model, donor, method):
        arm = donor if method == "pixel" else "naive_resize_at_" + donor
        return a.one("diagnostics.pixel_k_replay_arms", model=model, donor=donor, arm=arm)
    zero, pos = "pixelprune_tau0", "pixelprune_tau_50"
    z, t = [replay(MODELS[0], d, "resize") for d in (zero, pos)]
    clear = unique(donors, model=MODELS[0], arm="clearexit_L5_at_"+zero)
    c("ClearExit matches #/# donors; resizing hits #/# zero-threshold and #/# calibrated donors (maximum errors # and # tokens)",
      clear["realized_matches"], clear["n"], z["exact_realized_K"], z["n"], t["exact_realized_K"], t["n"], z["max_abs_K_error"], t["max_abs_K_error"])
    px = replay(MODELS[0], pos, "pixel")
    rr, pp = (replay(MODELS[2], pos, k) for k in ("resize", "pixel"))
    c(r"resizing saves #\,ms on Qwen3-VL-4B (matching score #) and scores # vs.\ # at # vs.\ #\,ms on Qwen3-VL-8B (all replay score contrasts Holm $p=#$)",
      f"{px['mean_e2e_ttft_ms']-t['mean_e2e_ttft_ms']:.2f}", f"{t['score']:.3f}", *formatted([rr["score"], pp["score"]], ".3f"),
      *formatted([rr["mean_e2e_ttft_ms"], pp["mean_e2e_ttft_ms"]], ".1f"), f"{min(x['score']['p_holm'] for x in a.tables['diagnostics.pixel_k_replay_contrasts']):g}")


def deployment_checks(p, a):
    c = p.row("Calibrating floor").claim
    t4, l4, v100 = [roof_values(a.curve(g)) for g in ("T4", "L4", "V100")]
    c(r"Qwen3-VL-4B FP16 $B=#$: $K_\times=#$ (T4), $#$ (L4), $#$ (V100)", a.curve("T4")["B"], *(x["K_cross"] for x in (t4, l4, v100)))
    c(r"costs $#\times$ prefill on T4 vs.\ $#\times$ on V100", *formatted([t4["k256_ratio"], v100["k256_ratio"]], ".2f"))
    bypass = a.bypass["arms"]
    c = p.row("Small-page fidelity").claim
    c(r"Small-page fidelity ($N\leq#$)", max(FLOORS))
    c("# small OCRBench prompts match full identically; offline bypass-only hits #/# (PixelPrune) and #/# (resize)",
      a.bypass["small_n"], *(bypass[k][f] for k in ("pixelprune_bypass_only", "resize_bypass_only") for f in ("correct", "n")))
    resize, pix = "naive_resize_s32", "pixelprune_tau"
    knee = roof_values(a.curve("L4", model=MODELS[2], dtype="bfloat16"))
    c = p.row("quality floor (L4)").claim
    c(r"Use $F=#$--$#$ for sub-millisecond protection", knee["K_plat"], knee["K_cross"])
    # The guidance rounds the envelope of 25% paid costs (from F=128 or F=0).
    paid = [floor_pair(a, op, 256, 25, comp, base)["mean_e2e_ttft_ms"]["delta"]
            for op in (resize, pix) for comp, base in (("consecutive", 128), ("vs_F0", 0))]
    c(r"choose $F=#$ only if $+#$--$#$\,ms", max(FLOORS), *formatted([min(paid), max(paid)], ".0f"))
    floor = floor_pair(a, resize, 96, 25)
    c(r"$F=96$ adds $#$\,ms ($#$\,pp) on resize; $128{\to}256$ adds $#$\,ms",
      f"{floor['mean_e2e_ttft_ms']['delta']:+.2f}", f"{floor['score']['delta_pp']:+.2f}", f"{floor_pair(a, resize, 256, 25, 'consecutive', 128)['mean_e2e_ttft_ms']['delta']:+.2f}")
    c(r"PixelPrune peaks at $F=128$ ($#$\,ms)", f"{floor_pair(a, pix, 128, 50)['mean_e2e_ttft_ms']['delta']:+.2f}")
    arm = scaled_arm(a, MODELS[0], "Floored scaling", 25)
    c = p.row("Mixed pages").claim
    c(r"Qwen3-VL-4B 25\%: # score, #\,ms mean, #\,ms p95, #\,MiB peak (#/#)", f"{arm['score']:.3f}",
      *formatted([arm[k] for k in ("mean_e2e_ttft_ms", "p95_e2e_ttft_ms", "peak_mib")], ".0f"), arm["n"], arm["scheduled"])
    full, lossless = (a.one("ocrbench.official", arm=OCR_CODES[k]) for k in ("F", "P0"))
    c = p.row("Strict text fidelity").claim
    c(r"OCRBench: # vs.\ #/#; p95 # vs.\ #\,ms", full["correct"], lossless["correct"], lossless["n"],
      *formatted([x["p95_e2e_ttft_ms"] for x in (full, lossless)], ".0f"))
    tail = a.tail
    anchor = a.off["original_48"]["models"]["p2"]["arms"]["naive_resize_adapt_25"]
    c = p.row("Large scans constrain").claim
    c(r"At 50\% ($n=#$), PixelPrune p95 is # vs.\ #\,s (Holm $p=#$, # groups restored). On the panel #, 25\% resize hits #\,s (# score)",
      tail["n"], *formatted([tail["arms"][OCR_CODES[k]]["e2e_ttft_ms"]["p95"]["estimate"] for k in ("PF", "RF")], ".2f", .001),
      f"{tail['archived_raw_p95_Holm']:.4f}", tail["total_groups_restored"], anchor["n"], f"{anchor['e2e_ttft_ms']['p95']['estimate']/1000:.2f}", f"{anchor['mean_score']['estimate']:.3f}")
    loss = a.one("matrix.resize_budget_contrasts", model=MODELS[1], stratum="all")["score"]
    high = unique(a.off["original_48"]["models"]["p3"]["cross_budget_pairs"], right="pixelprune_tile_adapt_50", left="internvl_resize_adapt_25")
    c = p.row("Rigid multi-tile VLM").claim
    c(r"Score drops $#{\to}#$ at 25\% (Holm $p=#$; $#$\,pp vs.\ 50\% tile PixelPrune on # large scans)",
      *formatted([scaled_arm(a, MODELS[1], "Floored scaling", b)["score"] for b in (50, 25)], ".3f"), f"{loss['p_holm']:.4f}", f"{100*high['score']['delta']:+.2f}", high["n"])
    full, arm = a.one(MATRIX[MODELS[2]], arm="full"), scaled_arm(a, MODELS[2], "Floored scaling", 25)
    c = p.row("memory ceiling").claim
    c(r"Full completed #/# (# OOMs, uncond.\ score #, # p95). Every compressed arm completed #/# (25\% resize: #, #\,MiB)",
      full["n"], full["scheduled"], full["failed"], f"{full['score_sum']/full['scheduled']:.3f}", a.completion["full_unconditional_p95_if_failed_TTFT_is_infinite"],
      arm["n"], arm["scheduled"], f"{arm['score']:.3f}", f"{arm['peak_mib']:.0f}")
    ctl = controller(a)
    ms = [x["e2e_ttft_ms"]["delta"] for x in ctl]
    c = p.row("Geometry-only routing").claim
    c(r"Frozen switch added $#$ to $#$\,ms (#/# Holm $p=#$) and lowered observed score in all # pairs",
      *formatted([min(ms), max(ms)], "+.1f"), sum(x["e2e_ttft_ms"]["p_holm"] < .05 for x in ctl), len(ctl),
      f"{ctl[0]['e2e_ttft_ms']['p_holm']:.4f}", sum(x["score"]["delta"] < 0 for x in ctl))


def appendix_checks(p, a):
    c = p.claim
    full = a.one(MATRIX[MODELS[2]], arm="full")
    q = a.completion
    c(r"Full completed #/# pages (# OOMs; unconditional score assigning 0 to failures is #, unconditional empirical p95 is #)",
      full["n"], full["scheduled"], full["failed"], f"{full['score_sum']/full['scheduled']:.3f}",
      q["full_unconditional_p95_if_failed_TTFT_is_infinite"])
    c("Every compressed arm observed #/# failures. The last three columns pair every arm on the exact same # full completers",
      max(r["failed"] for r in a.tables[MATRIX[MODELS[2]]] if r["arm"] != "full"), q["n"], q["full_completers"])


def archive_checks(a, report):
    check = report.check
    runs, totals = a.runs["runs"], a.runs["totals"]
    for section, values in totals.items():
        for key, val in values.items():
            check(sum(r[section][key] for r in runs) == val, f"five-run totals disagree with runs for {section}.{key}")
    for r in runs:
        v = r["vlm_cells"]
        check(v["attempted"]+v["shared"] == v["scheduled"] == v["scored"]+v["oom"] and v["unexpected_errors"] == 0,
              f"{r['run']}: scheduled, attempted, shared, scored, OOM or unexpected errors do not reconcile")
    for c in a.curves:
        key = (c["run"], c["gpu"], c["model"], c["dtype"], c["B"])
        derived = roof_values(c)
        check(not c["failed_K"] and not c["missing_rows_K"] and
              sorted(x["K"] for x in c["rows"]) == sorted(a.reb["roofline_comparison"]["K_grid"]), f"incomplete roofline grid {key}")
        for k, stored in (("K_cross", "K_cross"), ("K_plat", "K_plat"), ("K_sustained", "K_sustained"),
                          ("k32_ms", "K32_median_ms"), ("k256_ms", "K256_median_ms"), ("k256_ratio", "K256_over_K32")):
            check(isclose(derived[k], c[stored]), f"{key}: sample-derived {k} {derived[k]} != archived {c[stored]}")
    for knee in a.tables["roofline.knees"]:
        points = [x for x in a.tables["roofline.figure1_curves"] if x["model"] == knee["model"] and x["batch_size"] == knee["B"]]
        derived = roof_values({"rows": points})
        check((derived["K_cross"], derived["K_plat"]) == (knee["K_knee"], knee["last_plateau_K"]),
              f"master roofline knee for {knee['model']} B={knee['B']}")
    check(len({(c["run"], c["gpu"], c["model"], c["dtype"], c["B"]) for c in a.curves}) == 20, "expected 20 distinct roofline curves")
    check(len(a.tables["reb.sel"]) == len(a.selectors) == 6, "expected six distinct cross-GPU selector settings")
    for s in a.selectors:
        check(s["n"] == s["exact_masks"] == s["equal_k"] == 32, f"selector mask/K parity: {s['gpu']}, tau={s['tau']}")
        if s["gpu"] != "L4":
            parity = s["mask_sha256_parity_vs_l4_p0"]
            check(all(parity[k] == s["n"] for k in ("matches", "compared", "cpu_matches", "gpu_matches")), f"mask SHA-256 parity: {s['source']}")
    for r in a.tables["ocrbench.official"]:
        arm = r["arm"]
        cats = [x for x in a.tables["ocrbench.categories"] if x["arm"] == arm]
        parts = [a.one("ocrbench.subsets", arm=arm, subset=s) for s in ("in_legacy_400", "in_fresh_600")]
        check(len({x["subset"] for x in cats}) == 10 and all(sum(x[k] for x in cats) == r[k] == sum(x[k] for x in parts)
              for k in ("correct", "n")), f"OCRBench category/subset reconciliation for {arm}")
    for r in a.tables["ocrbench.native_bypass"]:
        check(all(r[k] == r["n"] for k in ("prediction", "first_token_id", "score", "kept_tokens", "native_k", "execution_signature")),
              f"native bypass parity for {r['arm']}")
    for m in MODELS:
        for b in BUDGETS:
            matched = [scaled_arm(a, m, op, b) for op in ("Floored scaling", "ClearExit", "PreViT-Grad")]
            for k in ("mean_kept", "mean_retention", "pooled_retention"):
                check(all(isclose(r[k], matched[0][k], abs_tol=1e-10) for r in matched), f"matched K: {m} {b}% {k}")
    for part, arms in {**a.off["counterfactual"], "tail": a.tail["arms"]}.items():
        for arm, r in arms.items():
            measured, selector, cf = [r[k]["mean"]["estimate"] for k in ("e2e_ttft_ms", "subtracted_selector_ms", "e2e_no_selector_ms")]
            check(isclose(measured-selector, cf) and r["checks"]["min_e2e_no_selector_ms"] > 0,
                  f"zero-selector mean/positive timings for {part}/{arm}")
    q = a.completion
    for r in a.tables[MATRIX[MODELS[2]]]:
        arm = r["arm"]
        x = q["arms"][arm]
        check(r["n"] == x["completed"] == (q["full_completers"] if arm == "full" else q["n"]) and
              r["scheduled"] == q["n"] and isclose(x["score_zero_for_failure_160"]["estimate"], r["score_sum"]/r["scheduled"]),
              f"Qwen8 completion/unconditional score for {arm}")
    check(q["n"] - q["full_completers"] == q["full_failures"] == len(q["failure_pages"]) and q["full_failure_rate"] > .05,
          "Qwen8 failures and unconditional p95")
    pairs = a.floor["shield_p4_reconciliation"]
    for k in ("identical_predictions", "identical_scores", "identical_kept_tokens"):
        check(len(pairs["arms"]) == 8 and all(x[k] == x["n"] == a.floor["n"] for x in pairs["arms"]) and
              sum(x[k] for x in pairs["arms"]) == pairs["totals"][k] == pairs["totals"]["n"],
              f"Qwen8 floor/confirmation reconciliation: {k}")
    for op in ("naive_resize_s32", "pixelprune_tau"):
        for b in (25, 50):
            check(len({a.floor["arms"][f"{op}_f{f}_{b}"]["p95_e2e_ttft_ms"] for f in FLOORS}) == 1, f"floor p95 equality: {op} {b}%")
    for r in a.floor["contrasts"]:
        s = r["score"]
        check(all(isclose(100*x, y, abs_tol=1e-12) for x, y in zip([s["delta"], *s["ci95"]], [s["delta_pp"], *s["ci95_pp"]])),
              f"floor contrast percentage-point conversion for {r['left']} vs {r['right']}")
    stored_floor_arms = {f"{op}_f{f}_{b}" for b in (25, 50) for f in FLOORS for op in ("pixelprune_tau", "naive_resize_s32")}
    stored_floor_arms.update(f"naive_resize_raw_f0_{b}" for b in (25, 50))
    check(set(a.floor["arms"]) == stored_floor_arms, "expected exactly the 22 Qwen8 budget/operator/floor arms")
    report.check(all(r["score"]["delta"] < 0 and r["score"]["p_holm"] >= .05 and r["e2e_ttft_ms"]["delta"] > 0 and
                     r["e2e_ttft_ms"]["p_holm"] < .05 for r in controller(a)) and len(controller(a)) == 9, "nine controller penalties / Holm claim")
    for m in MODELS:
        check(interaction(a, m, "ClearExit")["score"]["p_holm"] >= .05, f"ClearExit primary Holm claim for {m}")
        for op in ("ClearExit", "PreViT"):
            score = interaction(a, m, op)["score"]
            check(score["ci95"][1] < 0 and ((score["p_holm"] < .05) == (m == MODELS[1] and op == "PreViT")), f"matched interaction Holm/CI: {m} {op}")
    # Recompute Holm from raw p-values within each actual family, preserving model/contrast identity.
    for variant in ("frozen", "leave_one_out"):
        for records, raw, adjusted in ((a.power["interactions"], "p_raw", "p_holm_6_exploratory"),
                                       (a.power["full_family"], "p_raw", "p_holm")):
            running = 0
            for i, record in enumerate(sorted(records, key=lambda v: v[variant][raw])):
                test = record[variant]
                running = min(1, max(running, (len(records)-i)*test[raw]))
                check(isclose(running, test[adjusted]), f"Holm {len(records)} {variant} {record['model']} {record['contrast']}: {test[adjusted]} vs {running}")
    for r in a.tables["diagnostics.repeat_stability"]:
        check(r["observations"] == 3*r["n"] and r["identical_first_token"] == r["all_match_live"] == r["same_route"] == r["n"],
              f"repeat stability: {r['model']} {r['budget']}%")
    check(all(r["pages_with_expected_calls"] == r["n"] for r in a.tables["diagnostics.attribution_cells"]), "attribution solve counts")
    check(all(r["score"]["p_holm"] == 1 for r in a.tables["diagnostics.pixel_k_replay_contrasts"]), "donor-K replay Holm claim")
    for replay in a.off["pixel_k_replay"]["rows"]:
        r = a.one("diagnostics.pixel_k_replay_arms", model=replay["model"], donor=replay["donor"], arm=replay["arm"])
        check(r["exact_realized_K"] == replay["realized_matches"] and r["max_abs_K_error"] == replay["max_abs_token_discrepancy"],
              f"donor-K replay counts for {r['model']} {r['arm']}")
    hashes = [{(r["seed"], r["image_sha256"]) for r in a.tables["glyph.per_page_measurements"] if r["model"] == m} for m in MODELS]
    check(len(hashes[0]) == 24 and all(h == hashes[0] for h in hashes), "glyph page hash pairing")
    for rec in a.tables["audit.legacy_replay"]:
        check(all(rec[k] == rec["n"] for k in ("prediction", "score", "original_tokens", "kept_tokens", "generated_tokens")), "discovery replay parity")
    for rec in a.tables["audit.parity"]:
        check(rec["prefill_error"] == rec["cached_error"] == 0, "prefill/cache parity")


def verify(root, report):
    folder = root / "manuscript"
    raw = (folder / "main.tex").read_text(encoding="utf-8")
    tex = active(raw)
    end = re.search(r"\\end\s*\{document\}", tex)
    if end:  # TeX ignores material after the document; never let it supply a missing citation or data row.
        raw = "\n".join(raw.splitlines()[:1 + tex.count("\n", 0, end.end())])
        tex = tex[:end.end()]
    for check, args in [(structural, (tex, raw, folder)), (highlights, (folder,))]:
        try:
            check(*args, report)
        except INPUT_ERRORS as e:
            report.errors.append(f"{check.__name__}: {e}")
    a = Archive(root / "results/overnight")
    rows, blocks = audit_annotations(raw, tex, a, report)
    semantic_rows(rows, blocks, tex, a, report)
    sections = passages(tex, report)
    for section, checks in [
        ("Abstract", [abstract_checks]), ("setup", [setup_checks]),
        ("results", [discovery_checks, roof_checks, ocr_checks, device_checks, panel_checks, completion_checks, floor_checks, tail_checks, controller_checks]),
        ("diagnostics", [diagnostics_checks, control_checks]), ("tab:deployment", [deployment_checks]), ("panels", [appendix_checks]),
    ]:
        if section not in sections:
            report.errors.append(f"missing prose section {section}")
            continue
        for check in checks:
            try:
                check(sections[section], a)
            except SOURCE_ERRORS as e:
                report.errors.append(f"{section} {check.__name__}: invalid source or claim definition: {e}")
    report.summary.append(f"{sum(report.comparisons.values())} contextual prose/deployment value comparisons: "
                          + ", ".join(f"{k} {n}" for k, n in report.comparisons.items()))
    report.summary.append("Numeric formatting uses the JSON floats and Python's format specifications. Exact ties round to even. "
                          "A '+' format flag requests an explicit positive sign.")
    archive_checks(a, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="project root or manuscript directory")
    parser.add_argument("-o", "--output", type=Path, help="also write the complete report here")
    args = parser.parse_args()
    root = args.root.resolve()
    if (root / "main.tex").is_file() and not (root / "manuscript/main.tex").is_file():
        root = root.parent
    report = Report()
    try:
        verify(root, report)
    except INPUT_ERRORS as e:
        report.errors.append(f"cannot complete verification: {e}")
    result = report.render()
    print(result, end="")
    if args.output is not None:
        try:
            args.output.write_text(result, encoding="utf-8")
        except OSError as e:
            parser.exit(2, f"Could not write report to {args.output}: {e}\n")
    return int(bool(report.errors))


if __name__ == "__main__":
    raise SystemExit(main())
