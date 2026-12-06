"""Paired floor ablations, decoder sweeps and a portable shield-p0 selector replay."""

from __future__ import annotations

import argparse
import ast
import csv
import fcntl
import gc
import gzip
import hashlib
import io
import json
import math
import os
import random
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean, median, quantiles
from types import SimpleNamespace

import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "exp_v2"

from . import litmus_suite as lit
from . import shield_methods as shield
from .adapters import require
from .checkpoints import atomic, read, write
from .datasets_eval import DATASETS, error_text, open_split, rgb_digest
from .scorers import Method
from .shield_panels import Catalog, digest
from .shield_suite import Book, Preempted, on_stop, uid

ROOT = lit.ROOT
RUN = "clearexit-v2-rebuttal-01"
ARCHIVE = ROOT / "results/overnight/clearexit-v2-shield-01"
PARTS = ("r1_qwen8_floor", "r1_l4_roofline", "r2_cross_gpu", "export_p0_images")
PACK = "p0_selector_32_images.tar.gz"
FLOORS = (0, 64, 96, 128, 256)
BATCHES = (1, 2, 4)
M4, M8 = lit.CATALOG[lit.MAIN].model, lit.CATALOG["qwen3_8b"].model
# Full precision from shield calibration/{qwen3_8b,qwen3_4b_main}/frozen.json.
TAU = {25: 0.695312503046875, 50: 0.29687500703125}
P0_TAUS = (0.0, TAU[50])
SIGNATURE_FIELDS = (
    "method_family", "tau", "effective_floor_action", "native_grid", "grid",
    "kept_tokens", "bypass_native_full", "kept_mask_sha256",
)
PINS = {M4: "ebb281ec70b05090aa6165b016eac8ec08e71b17", M8: "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"}
VENDOR_SHA = "a21c715ae82e9c1e6c8ce352cde0412ac13c8db8f9d9af06e85ae148f9af0daa"
PANELS = {
    "panel_160": (160, "ca78e1c624e09ee4d89a4f57e2b207cdaede95df1e87e75b40e077e021255d14", "p4/matrix"),
    "legacy_32": (32, "ac715b190cb46cb97e0896ae2171e83a671e3178b5d20b4d03a75347e9225e82", "p0/legacy"),
}


def file_sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_panel(rows, name):
    size, checksum, _ = PANELS[name]
    require(len(rows) == len({uid(r) for r in rows}) == size and digest(rows) == checksum,
            f"Ordered {name} rows, IDs or decoded RGB hashes differ from shield-01")


def frozen_rows(args, name):
    """Accept shield panel rows or a shield Book manifest plus its prediction shards."""
    _, pin, cohort = PANELS[name]
    panels = args.panel_cache or args.shield_root / "panels"
    path = args.manifest or panels / (name + ".json")
    supplied = read(path)
    require(not args.manifest or supplied is not None, f"Missing explicit manifest {path}")
    require(supplied is None or isinstance(supplied, (dict, list)), f"Invalid panel or Book at {path}")
    manifests = [supplied] if isinstance(supplied, dict) else []
    folders = [args.shield_root / cohort]
    rows = supplied
    if manifests:
        folders.append(path.parent)
        rows = read(panels / (name + ".json"))
    index = read(panels / "index.json")
    if index:
        require(index["digests"][name] == pin, "Frozen shield panel index differs")
    archived = {}
    for folder in dict.fromkeys(folders):
        manifest = read(folder / "manifest.json")
        if manifest is not None:
            manifests.append(manifest)
        for shard in sorted(folder.glob("predictions_*.json")):
            for key, entry in read(shard).items():
                require(uid(entry["page"]) == key, f"Incorrect page key in {shard}")
                if key in archived:
                    require(archived[key]["page"] == entry["page"], f"Conflicting archive row {key}")
                archived[key] = entry
    if rows is None:
        require(bool(manifests), f"Missing {name}. Supply --manifest or --panel-cache")
        rows = [archived[k]["page"] for k in manifests[0]["order"]]
    check_panel(rows, name)
    ordered = {uid(row): row for row in rows}
    require(all(m["order"] == list(ordered) and m["pages_sha256"] == pin for m in manifests),
            "Shield prediction manifest order or digest differs")
    require(all(ordered.get(k) == v["page"] for k, v in archived.items()), "Shield prediction page differs")
    return rows, archived


class PanelSamples(Catalog):
    """Read only the splits in the frozen panel. Catalog.sample verifies the RGB and legacy prompt."""

    def __init__(self, rows, sources):
        self.splits = {}
        for ds in dict.fromkeys(r["source"] for r in rows):
            ref = sources.get(ds)
            repo, config, split = (ref[k] for k in ("repo", "config", "split")) if ref else DATASETS[ds][0]
            self.splits[ds] = open_split(repo, config, split)


def catalog_for(args, rows):
    folder = args.panel_cache or args.shield_root / "panels"
    return PanelSamples(rows, read(folder / "sources.json", {}).get("sources", {}))


@dataclass(frozen=True)
class FloorArm:
    family: str
    budget: int
    floor: int
    snap32: bool = False

    @property
    def name(self):
        policy = ("_s32" if self.snap32 else "_raw") if self.family == "naive_resize" else ""
        return f"{self.family}{policy}_f{self.floor}_{self.budget}"


def floor_arms(include_pixelprune):
    arms = []
    for b in TAU:
        arms.append(FloorArm("naive_resize", b, 0))
        arms.extend(FloorArm("naive_resize", b, f, True) for f in FLOORS)
        if include_pixelprune:
            arms.extend(FloorArm("pixelprune_tau", b, f) for f in FLOORS)
    return arms


def mask_sha(indices):
    # Same contiguous int64 index bytes used by shield_methods._request.
    require(indices.ndim == 1 and indices.dtype == torch.int64, "Expected int64 merged keep indices")
    array = indices.detach().cpu().numpy().astype("<i8", copy=False)
    return hashlib.sha256(array.tobytes()).hexdigest()


def restored_mask(raw, n, floor):
    if floor in (0, 256):
        masks, _ = shield.restore_groups([raw], n, floor=bool(floor))
        return masks[0]
    target = min(n, floor)
    if len(raw) >= target:
        return raw
    keep = torch.zeros(n, dtype=torch.bool, device=raw.device)
    keep[raw] = True
    keep[(~keep).nonzero().flatten()[:target - len(raw)]] = True
    return keep.nonzero().flatten()


def execution_signature(plan):
    return digest([plan[k] for k in SIGNATURE_FIELDS])


def realize(arm, native, raw=None):
    """Resolve this page's actual execution, retaining each alias's own policy metadata."""
    n = math.prod(native)
    nominal = shield.budget_k(n, arm.budget)
    lower = min(n, arm.floor)
    grid, tau, mask, official = native, None, None, None
    if arm.family == "naive_resize":
        policy = replace(lit.ADAPTIVE, min_tokens=arm.floor, snap_32=arm.snap32)
        target = policy.count(n, arm.budget / 100)
        grid = lit.resize_grid(*native, target=target, minimum=max(1, lower))
        kept = math.prod(grid)
        bypass = grid == native
        action = "native_full" if bypass else "resize"
        triggered = nominal < lower or (
            lower > 1 and math.prod(lit.resize_grid(*native, target=target, minimum=1)) < lower
        )
    else:
        tau = TAU[arm.budget]
        bypass = n <= arm.floor
        if bypass:
            kept, action = n, "native_full"
        else:
            require(raw is not None and 0 < len(raw) <= n, "Missing official PixelPrune indices")
            official = len(raw)
            mask = restored_mask(raw, n, arm.floor)
            kept = len(mask)
            action = "restore" if kept > official else "official"
        triggered = bypass or action == "restore"
        target = kept
    plan = dict(method=arm.name, method_family=arm.family, budget_pct=arm.budget, floor_value=arm.floor,
                snap32=arm.snap32, tau=tau, original_tokens=n, nominal_k=nominal, requested_k=target,
                native_grid=list(native), grid=list(grid), kept_tokens=kept, official_k=official,
                kept_mask_sha256=mask_sha(mask) if mask is not None else None,
                floor_triggered=triggered, effective_floor_action=action, bypass_native_full=bypass)
    plan["execution_signature"] = execution_signature(plan)
    return plan, mask


def plan_page(adapter, image, question, arms):
    native = lit.original_grid(adapter.processor, image)
    raw = {}
    budgets = {a.budget for a in arms if a.family == "pixelprune_tau" and math.prod(native) > a.floor}
    if budgets:
        cpu = shield.prepare_cpu(adapter.processor, image, question)
        inputs = shield.selector_inputs(adapter, cpu)
        for b in sorted(budgets):
            raw[b], = shield.official_masks(*inputs, TAU[b])
    return [(arm, realize(arm, native, raw.get(arm.budget))[0]) for arm in arms]


def verify_anchors(plans, archived):
    for arm, plan in plans:
        if arm.floor or arm.snap32:
            continue
        ref = archived.get(f"{arm.family}_{arm.budget}")
        if ref and not ref["error"]:
            require(all(plan[k] == ref[k] for k in ("native_grid", "grid", "kept_tokens")), "Shield anchor grid/K drift")
            if arm.family == "pixelprune_tau":
                mask_ids = ast.literal_eval(ref["execution_signature"])[-1]
                require(plan["tau"] == ref["tau"] and mask_ids == (plan["kept_mask_sha256"],),
                        "Shield anchor tau or kept-mask digest differs")


def observe(adapter, image, sample, dataset, arm, plan):
    """Shield's outer clock starts with decoded RGB and stops in run_prepared's synchronized callback."""
    dev = adapter.device
    lit.synchronize(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    native = lit.original_grid(adapter.processor, image)
    pixel = arm.family == "pixelprune_tau"
    actual = None if pixel else realize(arm, native)[0]
    grid = native if pixel else tuple(actual["grid"])
    times = dict(input_selector_ms=0.0, selector_ms=0.0)
    if grid == native:
        with shield.native_resize_timer(adapter.processor, times):
            cpu = shield.prepare_cpu(adapter.processor, image, sample.question)
        times["resize_ms"] = times["native_resize_ms"]
    else:
        tick = time.perf_counter()
        with image.resize((32 * grid[1], 32 * grid[0]), Image.Resampling.BICUBIC) as resized:
            times["resize_ms"] = (time.perf_counter() - tick) * 1000
            cpu = shield.prepare_cpu(adapter.processor, resized, sample.question, do_resize=False)
    require(cpu["image_grid_thw"].tolist() == [[1, 2 * grid[0], 2 * grid[1]]] and
            int((cpu["input_ids"] == adapter.image_id).sum()) == math.prod(grid), "Processor grid/slots differ")
    batch = {k: v.to(dev) for k, v in cpu.items()}
    with ExitStack() as stack:
        if pixel and math.prod(native) > arm.floor:
            lit.synchronize(dev)
            tick = time.perf_counter()
            raw, = shield.official_masks(*shield.selector_inputs(adapter, cpu), TAU[arm.budget])
            actual, mask = realize(arm, native, raw)
            batch["_pixel_patches"], = lit.pixel_library().merged_indices_to_patch_indices([mask], 4, dev)
            stack.enter_context(lit.pixel_patch(adapter, adapter.shield_pixel_backend))
            lit.synchronize(dev)
            times["input_selector_ms"] = times["selector_ms"] = (time.perf_counter() - tick) * 1000
        elif pixel:
            actual, _ = realize(arm, native)
        require(actual == plan, "Live grid, floor action or official mask differs from the page plan")
        lit.synchronize(dev)
        times["preprocess_ms"] = (time.perf_counter() - start) * 1000

        def first_token(value):
            lit.synchronize(dev)
            times["e2e_ttft_ms"] = (time.perf_counter() - start) * 1000
            times["first_token_id"] = int(value.item())
            times["peak_vram_mib"] = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else None

        result = adapter.run_prepared(batch, Method("full"), shield.DECODE_LIMIT,
                                      on_first_token=first_token, reset_peak=False)
    require(result["kept_tokens"] == plan["kept_tokens"] and "e2e_ttft_ms" in times, "Realized prefill differs")
    prediction = result["prediction"]
    score = (shield.official_ocr_score(sample, prediction) if dataset == "OCRBench"
             else shield.score_answer(dataset, prediction, sample))
    return result | times | dict(
        original_tokens=math.prod(native), kept_ratio=result["kept_tokens"] / math.prod(native),
        score=score, error=None, oom=False, decode_limit=shield.DECODE_LIMIT,
        request_peak_vram_mib=result.get("peak_vram_mib"),
    )


def with_oom(call):
    start = time.perf_counter()
    try:
        return call()
    except torch.cuda.OutOfMemoryError as exc:
        failure = dict(error=error_text(exc), oom=True, elapsed_to_error_ms=(time.perf_counter() - start) * 1000)
        if torch.cuda.is_available():
            failure["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    gc.collect()  # Drop the unwound frame and its tensors before touching the CUDA allocator.
    torch.cuda.empty_cache()
    return failure


def fill_page(page_id, plans, cells, measure):
    groups = defaultdict(list)
    for arm, plan in plans:
        require(plan["execution_signature"] == execution_signature(plan), "Invalid planned execution signature")
        groups[plan["execution_signature"]].append((arm, plan))
        if arm.name in cells:
            saved = cells[arm.name]
            previous = saved | {"kept_tokens": saved.get("planned_kept_tokens", saved["kept_tokens"])}
            require(all(previous[k] == v for k, v in plan.items()), f"Resume plan changed for {page_id}/{arm.name}")
    rng = random.Random(f"{lit.SEED}/{page_id}")
    order = list(groups.values())
    rng.shuffle(order)
    for group in order:
        rng.shuffle(group)
        donor = next((cells[a.name] for a, _ in group if a.name in cells and
                      cells[a.name]["live_attempt"] and not cells[a.name]["error"]), None)
        for arm, plan in group:
            if arm.name in cells:
                continue
            if donor is not None:
                require(all(donor[k] == plan[k] for k in SIGNATURE_FIELDS), "Incompatible observation")
                cells[arm.name] = donor | plan | dict(live_attempt=False, shared_observation=True,
                        shared_from=donor["method"], score_source=donor["method"])
                continue
            observation = with_oom(lambda: measure(arm, plan))
            if observation.get("oom"):
                empty = shield.empty_measurement(shield.Arm(arm.name, arm.family, arm.budget))
                observation = empty | dict(prediction=None, input_selector_ms=None) | observation
            else:
                require(observation["kept_tokens"] == plan["kept_tokens"] and observation["score"] is not None,
                        "Unscored or incorrect live token set")
            cell = observation | plan | dict(live_attempt=True, shared_observation=False, shared_from=None,
                                             score_source=None if observation["error"] else arm.name)
            if cell["error"]:
                cell["planned_kept_tokens"] = plan["kept_tokens"]
                cell["kept_tokens"] = None
            else:
                donor = cell
            cells[arm.name] = cell


@contextmanager
def draining():
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

    def stop_once(signum, frame):
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        on_stop(signum, frame)

    handlers = {s: signal.signal(s, stop_once) for s in signals}
    try:
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def floor_pages(out, rows, identity, arms, evaluate_page):
    book = Book(out, rows, identity)
    names = {a.name for a in arms}
    try:
        for i, row in enumerate(rows, 1):
            cells = book.page(row)
            if cells:
                entry = book.shards[book.index[uid(row)]][uid(row)]
                require(entry["page"] == row, "Saved page identity changed")
            require(cells.keys() <= names, f"Unknown saved arm on {uid(row)}")
            if cells.keys() != names:
                entry = book.page(row, writable=True)
                evaluate_page(row, entry)
                require(entry["cells"].keys() == names, f"Incomplete page {uid(row)}")
            cells = book.page(row)
            for c in cells.values():
                if c["shared_observation"]:
                    source = cells[c["shared_from"]]
                    require(source["live_attempt"] and not c["live_attempt"] and not source["error"] and
                            c["score_source"] == source["method"] and
                            execution_signature(c) == c["execution_signature"] == execution_signature(source) and
                            all(c[k] == source[k] for k in ("score", "prediction", "e2e_ttft_ms")),
                            "Invalid page-local observation lineage")
            if i % 10 == 0 or i == len(rows):
                book.flush()
                print(f"Floor panel {i}/{len(rows)}", flush=True)
    finally:
        book.flush()
    return [book.page(r) for r in rows]


def floor_summary(rows, pages, arms):
    paired = [all(c["score"] is not None for c in p.values()) for p in pages]
    report = {}
    for dataset in ["panel_160", *dict.fromkeys(r["dataset"] for r in rows)]:
        indices = [i for i, r in enumerate(rows) if dataset in ("panel_160", r["dataset"])]
        by_arm = {}
        for arm in arms:
            cells = [pages[i][arm.name] for i in indices]
            common = [pages[i][arm.name] for i in indices if paired[i]]
            by_arm[arm.name] = dict(scheduled=len(cells), live_attempts=sum(c["live_attempt"] for c in cells),
                shared=sum(c["shared_observation"] for c in cells), errors=sum(bool(c["error"]) for c in cells),
                oom=sum(bool(c.get("oom")) for c in cells), paired_n=len(common),
                floor_triggered=sum(c["floor_triggered"] for c in cells),
                native_bypasses=sum(c["bypass_native_full"] for c in cells),
                **{"paired_mean_" + k: fmean(c[k] for c in common) if common else None
                   for k in ("score", "e2e_ttft_ms", "kept_tokens")})
        report[dataset] = by_arm
    return report


def knee(rows, ks=lit.KS):
    """An OOM before the first crossing censors the knee at the last consecutive measured K."""
    by_k = {r["K"]: r for r in rows}
    require(len(rows) == len(by_k) and set(by_k) <= set(ks) and ks[0] == 32, "Invalid knee grid")
    prefix = []
    for k in ks:
        row = by_k.get(k)
        if not row or row.get("error"):
            break
        require(math.isfinite(row["median_ms"]) and row["median_ms"] > 0, "Invalid roofline latency")
        prefix.append(dict(row, batch_size=1))
    if not prefix:
        return dict(K_cross=None, K_plat=None, baseline_median_ms=None, status="missing_baseline")
    frozen = lit.knee_summary(prefix)["batches"]["1"]
    cross = frozen["K_knee"]
    status = "crossed" if cross is not None else "no_crossing" if len(prefix) == len(ks) else "censored_at_gap"
    return dict(K_cross=cross, K_plat=frozen["last_plateau_K"], baseline_median_ms=frozen["baseline_median_ms"],
                status=status)


def roof_point(a, b, k):
    """lit.roofline's decoder, inputs, warmups and event loop, with dtype from the loaded weights."""
    dev, dim, length = a.device, a.model.config.text_config.hidden_size, k + 40
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    rng = torch.Generator(device=dev).manual_seed(lit.SEED + k)  # shield_diagnostics.knee
    kwargs = dict(device=dev, dtype=a.model.dtype, generator=rng)
    embeds = torch.randn((b, length, dim), **kwargs)
    mask = torch.ones((b, length), device=dev, dtype=torch.long)
    pos = torch.arange(length, device=dev).view(1, 1, -1).expand(3, b, -1)
    visual = torch.zeros_like(mask, dtype=torch.bool)
    visual[:, 20:20 + k] = True
    deep = [torch.randn((b * k, dim), **kwargs) for _ in a.taps]

    def prefill():
        out = a.text(inputs_embeds=embeds, attention_mask=mask, position_ids=pos, visual_pos_masks=visual,
                     deepstack_visual_embeds=deep, use_cache=True, return_dict=True)
        return a.model.lm_head(out.last_hidden_state[:, -1:])[:, -1].argmax(-1)

    for _ in range(3):
        prefill()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(10)]
    lit.synchronize(dev)
    start = time.perf_counter()
    for begin, end in events:
        begin.record()
        prefill()
        end.record()
    events[-1][1].synchronize()
    wall = (time.perf_counter() - start) * 1000
    times = [s.elapsed_time(e) for s, e in events]
    q1, _, q3 = quantiles(times, method="inclusive")
    return dict(times_ms=times, median_ms=median(times), mean_ms=fmean(times), q1_ms=q1, q3_ms=q3,
                iqr_ms=q3 - q1, wall_total_ms=wall, wall_mean_ms=wall / 10, error=None, oom=False)


def load_adapter(repo, dtype):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    revision = PINS[repo]
    processor = AutoProcessor.from_pretrained(repo, revision=revision)
    model = Qwen3VLForConditionalGeneration.from_pretrained(repo, revision=revision, dtype=getattr(torch, dtype),
                device_map={"": "cuda:0"}, attn_implementation="sdpa").eval()
    adapter = lit.LitmusAdapter(model, processor)
    spec = lit.CATALOG[lit.MAIN if repo == M4 else "qwen3_8b"]
    require(model.dtype == getattr(torch, dtype) and len(adapter.blocks) == spec.depth and
            tuple(adapter.taps) == spec.taps, "Model dtype, depth or DeepStack taps differ")
    return adapter


def roofline(path, specs):
    report = read(path, dict(rows=[]))
    rows = report["rows"]
    points = {(repo, dt, b, k) for repo, dt in specs for b in BATCHES for k in lit.KS}
    done = {(r["model"], r["dtype"], r["batch_size"], r["K"]) for r in rows}
    require(len(done) == len(rows) and done <= points, "Incompatible roofline checkpoint")
    for r in rows:
        require(r["L_text"] == 40 and r["iterations"] == 10 and r["warmup"] == 3 and
                (r.get("oom") or len(r["times_ms"]) == 10), "Incomplete roofline checkpoint row")
    for repo, dt in specs:
        todo = [(b, k) for b in BATCHES for k in lit.KS if (repo, dt, b, k) not in done]
        if todo:
            a = load_adapter(repo, dt)
            for b, k in todo:
                observed = with_oom(lambda: roof_point(a, b, k))
                missing = dict.fromkeys(("median_ms", "mean_ms", "q1_ms", "q3_ms", "iqr_ms", "wall_total_ms", "wall_mean_ms"))
                rows.append(dict(model=repo, dtype=dt, batch_size=b, K=k, L_text=40, total_tokens=b*(k+40),
                                 warmup=3, iterations=10, input_seed=lit.SEED + k, times_ms=[]) | missing | observed)
                write(path, report)
            del a
            gc.collect()
            torch.cuda.empty_cache()
    report["knees"] = [dict(model=repo, dtype=dt, batch_size=b) | knee(
        [r for r in rows if (r["model"], r["dtype"], r["batch_size"]) == (repo, dt, b)])
        for repo, dt in specs for b in BATCHES]
    write(path, report)
    return report


def selector_page(adapter, image):
    # Match p0: H2D and normalization precede timing. CPU then GPU, tau0 then calibrated.
    cpu = shield.prepare_cpu(adapter.processor, image, "Read the text.")
    inputs = shield.selector_inputs(adapter, cpu)
    devices = (("cpu", torch.device("cpu"), inputs),
               ("gpu", adapter.device, tuple(x.to(adapter.device) for x in inputs)))
    result = {}
    for tau in P0_TAUS:
        row, masks = {}, {}
        for label, device, tensors in devices:
            lit.synchronize(device)
            tick = time.perf_counter()
            indices, = shield.official_masks(*tensors, tau)
            lit.synchronize(device)
            row[label + "_ms"] = (time.perf_counter() - tick) * 1000
            masks[label] = indices.cpu()
            row[label + "_k"] = len(indices)
            row[label + "_mask_sha256"] = mask_sha(masks[label])
        row["exact_mask"] = torch.equal(masks["cpu"], masks["gpu"])
        result[str(tau)] = row
    return result


def tar_member(tar, name, data):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    tar.addfile(member, io.BytesIO(data))


def write_pack(path, rows, image_for, reference_for, *, p0_timing_sha256=None):
    check_panel(rows, "legacy_32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + PACK, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        manifest = dict(panel="legacy_32", pages_sha256=PANELS["legacy_32"][1], processor_revision=PINS[M4],
                        vendor_code_sha256=VENDOR_SHA, mask_reference="fresh L4 replay of shield p0",
                        p0_timing_sha256=p0_timing_sha256,
                        mask_encoding="SHA-256 of contiguous little-endian int64 merged keep indices", images=[])
        with tmp.open("wb") as f:
            with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w|") as tar:
                for i, row in enumerate(rows):
                    with image_for(row) as im:
                        require(im.mode == "RGB" and rgb_digest(im) == row["image_sha256"], f"RGB drift at {uid(row)}")
                        ref = reference_for(row, im)
                        buf = io.BytesIO()
                        im.save(buf, format="PNG")
                    png = buf.getvalue()
                    member = f"images/{i:02d}.png"
                    tar_member(tar, member, png)
                    manifest["images"].append(dict(page=row, member=member, png_sha256=hashlib.sha256(png).hexdigest(),
                                                   l4_masks=ref))
                tar_member(tar, "manifest.json", json.dumps(manifest, ensure_ascii=False).encode())
            f.flush()
            os.fsync(f.fileno())
        read_pack(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_pack(path):
    """Read only the 33 expected regular members, in memory, and verify *all* RGB before benchmarking."""
    files = {}
    members = {f"images/{i:02d}.png" for i in range(32)} | {"manifest.json"}
    with tarfile.open(path, "r|gz") as tar:
        for m in tar:
            require(m.isfile() and m.name in members and m.name not in files, f"Unexpected tar member {m.name}")
            files[m.name] = tar.extractfile(m).read()
    require(files.keys() == members, "Incomplete p0 image pack")
    manifest = json.loads(files.pop("manifest.json"))
    require(manifest["pages_sha256"] == PANELS["legacy_32"][1] and manifest["processor_revision"] == PINS[M4]
            and manifest["vendor_code_sha256"] == VENDOR_SHA, "Incompatible p0 image pack")
    items = manifest["images"]
    check_panel([m["page"] for m in items], "legacy_32")
    for i, item in enumerate(items):
        row = item["page"]
        require(item["member"] == f"images/{i:02d}.png", "Unexpected p0 image order")
        data = files[item["member"]]
        require(hashlib.sha256(data).hexdigest() == item["png_sha256"], f"PNG checksum differs at {uid(row)}")
        with Image.open(io.BytesIO(data)) as im:
            require(im.format == "PNG" and im.mode == "RGB" and rgb_digest(im) == row["image_sha256"],
                    f"Decoded RGB checksum differs at {uid(row)}")
        for t in P0_TAUS:
            ref = item["l4_masks"][str(t)]
            sha = ref["cpu_mask_sha256"]
            require(len(bytes.fromhex(sha)) == 32 and sha == ref["gpu_mask_sha256"] and
                    ref["cpu_k"] == ref["gpu_k"] > 0, f"Invalid L4 mask reference at {uid(row)}")
    return manifest, files


def export_pack(args, rows):
    path = args.out_dir / PACK
    if path.exists():
        require(args.resume, f"{path} exists. Use --resume")
        read_pack(path)
        return
    adapter = selector_adapter()
    catalog = catalog_for(args, rows)
    timing = read(args.shield_root / "p0/selector_timing.json")
    if timing is not None:
        require(list(timing) == [uid(r) for r in rows], "Archived selector timing order differs")

    def reference(row, image):
        observed = selector_page(adapter, image)
        for t, result in observed.items():
            require(result["exact_mask"], f"L4 replay disagrees between CPU/CUDA at {uid(row)}/{t}")
            if timing is not None:
                old = timing[uid(row)][t]
                require(old["exact_mask"] and all(result[k] == old[k] for k in ("cpu_k", "gpu_k")),
                        f"L4 replay differs from p0 counts at {uid(row)}/{t}")
        return {t: {k: v for k, v in result.items() if k.endswith(("_k", "_sha256"))}
                for t, result in observed.items()}

    write_pack(path, rows, lambda r: catalog.sample(r).image(), reference,
               p0_timing_sha256=digest(timing) if timing is not None else None)


def timing_stats(times):
    require(len(times) == 32 and all(math.isfinite(t) and t >= 0 for t in times), "Expected 32 selector timings")

    def stats(values):
        return dict(n=len(values), mean_ms=fmean(values), median_ms=median(values),
                    p95_ms=quantiles(values, n=100, method="inclusive")[94])

    return dict(first_call_ms=times[0], warm_2_to_32=stats(times[1:]), all_32=stats(times))


def selector_replay(path, pack, adapter):
    manifest, images = read_pack(pack)
    rows = []
    # Commit a whole uninterrupted series. A restart begins again at cold call 1.
    for i, item in enumerate(manifest["images"], 1):
        with Image.open(io.BytesIO(images[item["member"]])) as im:
            measured = selector_page(adapter, im)
        for t, result in measured.items():
            ref = item["l4_masks"][t]
            result["l4_mask_match"] = all(result[k] == v for k, v in ref.items())
            result["l4_mask_sha256"] = ref["cpu_mask_sha256"]
        rows.append(dict(call=i, page=uid(item["page"]), image_sha256=item["page"]["image_sha256"], taus=measured))
    report = dict(rows=rows, thresholds={}, reference=manifest["mask_reference"])
    for tau in P0_TAUS:
        t = str(tau)
        cells = [r["taus"][t] for r in rows]
        report["thresholds"][t] = dict(n=len(cells), exact_mask_matches=sum(c["exact_mask"] for c in cells),
            l4_mask_matches=sum(c["l4_mask_match"] for c in cells),
            **{dev: timing_stats([c[dev + "_ms"] for c in cells]) for dev in ("cpu", "gpu")})
    write(path, report)  # Preserve all raw masks' digests and mismatches even if the parity check fails.
    return report


def gpu_meta(tag):
    import transformers

    require(torch.cuda.is_available(), "Live measurements require CUDA")
    props = torch.cuda.get_device_properties(0)
    require(tag in props.name.lower().replace("-", " ").split(), f"--gpu-tag {tag} differs from {props.name}")
    if tag in ("v100", "t4"):
        require(14 * 2**30 <= props.total_memory <= 17 * 2**30, "Cross-GPU protocol requires the 16 GB card")
    query = "name,driver_version,pstate,clocks.current.sm,clocks.current.memory,clocks.max.sm,clocks.max.memory"
    smi = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=" + query, "--format=csv,noheader"],
                         text=True, capture_output=True, check=True)
    fields = dict(zip(query.split(","), (s.strip() for s in smi.stdout.strip().split(",")), strict=True))
    flags = {k: getattr(torch.backends.cuda, k + "_sdp_enabled")() for k in ("flash", "mem_efficient", "math", "cudnn")}
    return dict(
        name=props.name, capability=[props.major, props.minor], total_memory_bytes=props.total_memory,
        driver_version=fields.pop("driver_version"), torch=str(torch.__version__), cuda=torch.version.cuda,
        transformers=transformers.__version__, arch_list=torch.cuda.get_arch_list(), cpu_threads=torch.get_num_threads(),
        cpu_interop_threads=torch.get_num_interop_threads(), clocks=fields, sdpa_flags=flags,
    )


def source_pins(args):
    files = sorted((lit.VENDOR / "pixelprune").rglob("*.py"))
    require(digest({str(p.relative_to(lit.VENDOR)): file_sha(p) for p in files}) == VENDOR_SHA,
            "PixelPrune source differs from shield-01")
    env = read(args.shield_root / "environment.json")
    if env:
        require(all(env["model_revisions"][k] == env["processor_revisions"][k] == v for k, v in PINS.items()),
                "Shield checkpoint pins differ")
    for name in (lit.MAIN, "qwen3_8b"):
        frozen = read(args.shield_root / "calibration" / name / "frozen.json")
        if frozen:
            require(all(frozen["budgets"][str(b)]["tau"] == t for b, t in TAU.items()), "Shield tau differs")
    modules = (Path(__file__).stem, "adapters", "benchmark_plan", "checkpoints", "datasets_eval", "litmus_suite",
               "scorers", "shield_diagnostics", "shield_methods", "shield_panels", "shield_suite", "spectral_audit")
    return {m: file_sha(ROOT / "exp_v2" / (m + ".py")) for m in modules}


def start_output(args, meta):
    out = args.out_dir
    old = read(out / "meta.json")
    if old is not None:
        require(args.resume and old["identity"] == meta["identity"],
                f"Output exists with different settings or --resume is missing at {out}")
    else:
        require(not out.exists() or not any(p for p in out.iterdir() if not p.name.startswith(".")),
                f"Unidentified prior output at {out}")
        write(out / "meta.json", meta)
    committed = out / "checksums.sha256"
    if committed.exists():
        require(committed.read_text() == checksum_text(out), "Completed part checksum mismatch")
        return True
    return False


def checksum_text(out):
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "checksums.sha256" and
                   not p.name.startswith(".") and p.name not in ("status.json", "run.log"))
    return "".join(f"{file_sha(p)}  {p.name}\n" for p in files)


@contextmanager
def output_lock(out):
    """The directory inode serializes direct CLI writers without adding a checkpoint file."""
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An experiment already owns {out}") from exc
        yield
    finally:
        os.close(fd)


def historical_estimate(archived, arms):
    """Count exact resize grids and nested pixel restorations using the archived page's official K."""
    if len(archived) != 160:
        return {"available": False, "reason": "Requires all 16 p4/matrix prediction shards"}
    decode_steps = []
    for page in archived.values():
        for c in page["cells"].values():
            if c.get("decode_limit") == 32 and not c["error"] and 2 <= c["generated_tokens"] < 32:
                decode_steps.append((c["generation_wall_ms"] - c["prefill_wall_ms"]) / c["generated_tokens"])
    step = median(decode_steps)
    live, ms = defaultdict(int), defaultdict(float)
    planning = 0.0
    for page in archived.values():
        cells = page["cells"]
        native = tuple(cells["naive_resize_50"]["native_grid"])
        n, seen = math.prod(native), set()
        for arm in arms:
            b = arm.budget
            if arm.family == "naive_resize":
                plan, _ = realize(arm, native)
                sig, k = plan["execution_signature"], plan["kept_tokens"]
                candidates = [cells[f"naive_resize_{b}"], cells[f"naive_resize_adapt_{b}"]]
            else:
                raw = cells[f"pixelprune_tau_{b}"]["official_k"]
                k = max(raw, min(n, arm.floor))
                # For a fixed tau/page, ascending restoration gives one unique mask at each K.
                sig = (b, k, n <= arm.floor)
                candidates = [cells[f"pixelprune_tau_{b}"], cells[f"pixelprune_adapt_{b}"]]
            if sig in seen:
                continue
            seen.add(sig)
            c = min((c for c in candidates if not c["error"]), key=lambda c: abs(c["kept_tokens"] - k))
            duration = c["preprocess_ms"] + c["generation_wall_ms"]
            if c.get("decode_limit") == 1:
                duration += min(c["scored_generated_tokens"], 31) * step
            ms[arm.family] += duration
            live[arm.family] += 1
        if any(a.family == "pixelprune_tau" for a in arms):
            planning += sum(cells[f"pixelprune_tau_{b}"]["input_selector_ms"] for b in TAU)
            c = cells["pixelprune_tau_50"]
            planning += c["preprocess_ms"] - c["input_selector_ms"]
    return dict(live_calls=dict(live), estimated_live_minutes={k: round(v/60000, 2) for k, v in ms.items()},
                estimated_planning_minutes=round(planning/60000, 2),
                basis="p4 realized grids and official K; nearest same-budget endpoint wall time plus full decode")


def historical_roof_minutes(root):
    four = root.parent / "clearexit-v2-litmus-01/roofline/roofline_batch_sweep.csv"
    eight = root / "p4/roofline_qwen3_8b.json"
    if not four.is_file() or not eight.is_file():
        return None
    with four.open(newline="") as stream:
        latency = {(int(r["batch_size"]), int(r["K"])): float(r["median_ms"]) for r in csv.DictReader(stream)}
    batch_one = {r["K"]: r["median_ms"] for r in read(eight)["rows"]}
    four_ms = sum(latency[b, k] for b in BATCHES for k in lit.KS)
    eight_ms = sum(batch_one[k] * latency[b, k] / latency[1, k] for b in BATCHES for k in lit.KS)
    return dict(minutes=round(13 * (2 * four_ms + eight_ms) / 60000, 2),
                assumptions="FP16 uses the 4B BF16 proxy. 8B batch scaling follows the measured 4B ratio at each K.",
                scope="Three warmups and ten forwards per point, excluding model loads and file I/O.")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=PARTS, required=True)
    p.add_argument("--out-dir", type=Path, help="Dedicated output directory for the selected part")
    p.add_argument("--shield-root", type=Path, default=ARCHIVE, help="Read-only shield-01 archive")
    p.add_argument("--manifest", type=Path, help="Shield panel rows JSON or its Book manifest with adjacent shards")
    p.add_argument("--panel-cache", type=Path, help="Frozen shield panels/ directory (rows, index and sources)")
    p.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("HF_HOME", "~/hf_cache")))
    # On the frozen panel the three interior floors add 178 calls (~1.9 min) over the two pixel endpoints.
    p.add_argument("--include-pixelprune", action=argparse.BooleanOptionalAction, default=True,
                   help="Include both calibrated PixelPrune curves (default on)")
    p.add_argument("--gpu-tag", choices=("v100", "t4"))
    p.add_argument("--dtypes", nargs="+", choices=("float16", "bfloat16"), default=["float16"],
                   help="Cross-GPU weight dtypes; BF16 requires compute capability >= 8.0")
    p.add_argument("--image-tar", type=Path, help="Input to r2_cross_gpu, as written by export_p0_images")
    p.add_argument("--resume", action="store_true", help="Reuse committed observations with matching identity")
    p.add_argument("--dry-run", action="store_true", help="Read-only offline workload estimate")
    args = p.parse_args(argv)
    cross = args.part == "r2_cross_gpu"
    if cross != bool(args.gpu_tag) or (not cross and args.image_tar):
        p.error("--gpu-tag is required for r2_cross_gpu; --gpu-tag and --image-tar apply only to that part")
    if len(args.dtypes) != len(set(args.dtypes)) or "float16" not in args.dtypes:
        p.error("--dtypes requires float16 and accepts each dtype once")
    base = ROOT / "results/overnight" / RUN
    args.out_dir = (args.out_dir or (base if args.part == "export_p0_images" else base / (args.gpu_tag or args.part))).expanduser()
    args.image_tar = (args.image_tar or base / PACK).expanduser()
    return args


def roof_specs(args):
    if args.part == "r2_cross_gpu":
        return [(M4, dt) for dt in args.dtypes]
    return [(M4, "bfloat16"), (M4, "float16"), (M8, "bfloat16")]


def dry_run(args):
    info = dict(run_id=RUN, part=args.part, out_dir=str(args.out_dir))
    if args.part in ("r1_qwen8_floor", "export_p0_images"):
        name = "panel_160" if args.part == "r1_qwen8_floor" else "legacy_32"
        rows, archived = frozen_rows(args, name)
        info.update(pages=len(rows), pages_sha256=digest(rows))
        if name == "panel_160":
            arms = floor_arms(args.include_pixelprune)
            info.update(arms=[a.name for a in arms], scheduled_cells=len(rows)*len(arms),
                        estimate=historical_estimate(archived, arms))
        else:
            info.update(output=str(args.out_dir / PACK), thresholds=P0_TAUS)
    else:
        specs = roof_specs(args)
        info.update(model_dtypes=specs, K=lit.KS, B=BATCHES, L_text=40, warmup=3, timed=10,
                    roofline_points=len(specs)*len(BATCHES)*len(lit.KS))
        if args.part == "r2_cross_gpu":
            info.update(gpu=args.gpu_tag, selector_calls=32*2*2, image_tar=str(args.image_tar))
        else:
            info["historical_estimate"] = historical_roof_minutes(args.shield_root)
    print(json.dumps(info, indent=2))


def format_floor(report):
    lines = ["# Qwen3-VL-8B floor ablation", "", "Unweighted page means over common successful pages, in frozen panel order.",
             "", "| Arm | Paired n | Mean score | Mean E2E TTFT (ms) | Live | Shared | OOM |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in report["panel_160"].items():
        score, latency = (format(r[k], ".3f") if r[k] is not None else "—"
                          for k in ("paired_mean_score", "paired_mean_e2e_ttft_ms"))
        lines.append(f"| {name} | {r['paired_n']} | {score} | {latency} | {r['live_attempts']} | {r['shared']} | {r['oom']} |")
    return lines


def selector_adapter():
    from transformers import AutoProcessor

    return SimpleNamespace(processor=AutoProcessor.from_pretrained(M4, revision=PINS[M4]),
                           device=torch.device("cuda:0"))


def finish_report(out, lines):
    atomic(out / "summary.md", "\n".join(lines) + "\n")
    atomic(out / "checksums.sha256", checksum_text(out))


def run_floor(args, meta):
    rows, archived = frozen_rows(args, "panel_160")
    arms = floor_arms(args.include_pixelprune)
    identity = meta["identity"]
    identity.update(model=M8, dtype="bfloat16", pages_sha256=digest(rows), arms=[a.name for a in arms],
                    tau={str(b): t for b, t in TAU.items()}, decode_limit=shield.DECODE_LIMIT)
    meta.update(
        timing="Synchronized decoded RGB to first token, including fresh preparation, H2D and selector",
        sharing="Within-page equality of " + ", ".join(SIGNATURE_FIELDS),
        floor_triggered="Resize target raised or grid minimum binds. PixelPrune restores or bypasses.",
        restore_order="Retain all official IDs and restore omissions in row-major order.",
        score_source="Page-local name of a successful 32-token-limit live observation",
    )
    if start_output(args, meta):
        return
    catalog = catalog_for(args, rows)
    adapter = load_adapter(M8, "bfloat16")
    if args.include_pixelprune:
        adapter.shield_pixel_backend = lit.pixel_backend(adapter)["mode"]

    def page(row, entry):
        sample = catalog.sample(row)
        fields = dict(question=sample.question, answers=sample.answers, category=sample.category,
                      dataset_name=sample.source)
        old = archived.get(uid(row))
        require(not old or all(old[k] == v for k, v in fields.items()), f"Archived prompt drift at {uid(row)}")
        entry.update(fields)
        with sample.image() as image:
            plans = plan_page(adapter, image, sample.question, arms)
            if old:
                verify_anchors(plans, old["cells"])
            fill_page(uid(row), plans, entry["cells"],
                      lambda arm, plan: observe(adapter, image, sample, row["dataset"], arm, plan))

    pages = floor_pages(args.out_dir, rows, identity, arms, page)
    report = floor_summary(rows, pages, arms)
    write(args.out_dir / "summary.json", report)
    finish_report(args.out_dir, format_floor(report))


def format_selector(report):
    lines = ["| τ | Device | Call 1 (ms) | Warm mean | Warm median | Warm p95 | All mean | All median | All p95 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tau in P0_TAUS:
        result = report["thresholds"][str(tau)]
        for device in ("cpu", "gpu"):
            stats = result[device]
            values = [stats["first_call_ms"]]
            for cohort in ("warm_2_to_32", "all_32"):
                values.extend(stats[cohort][k] for k in ("mean_ms", "median_ms", "p95_ms"))
            lines.append(f"| {tau:.4f} | {device} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    lines.append("")
    for tau in P0_TAUS:
        s = report["thresholds"][str(tau)]
        lines.append(f"τ={tau:.4f} CPU/GPU masks {s['exact_mask_matches']}/32, L4 masks {s['l4_mask_matches']}/32.")
    return lines


def check_parity(report):
    for tau in P0_TAUS:
        s = report["thresholds"][str(tau)]
        require(s["exact_mask_matches"] == s["l4_mask_matches"] == s["n"] == 32,
                f"Selector parity failed at tau={tau}. See the saved per-image digests.")


def run_decoder(args, meta):
    tag, out = args.gpu_tag or "l4", args.out_dir
    specs = roof_specs(args)
    identity = meta["identity"]
    identity.update(model_dtypes=[list(x) for x in specs], K=list(lit.KS), B=list(BATCHES),
                    L_text=40, warmup=3, iterations=10)
    meta.update(timing="CUDA events per iteration and synchronized wall time for the ten timed iterations",
                criterion="First sampled K with median strictly above 1.05 times the K=32 median. Gaps censor the knee.")
    cross = args.part == "r2_cross_gpu"
    selector_path = out / f"selector_32_{tag}.json"
    if cross:
        identity.update(image_tar_sha256=file_sha(args.image_tar), thresholds=list(P0_TAUS))
        meta["selector_protocol"] = "Frozen p0 order, CPU then GPU at each tau. First call per device/tau, then calls 2–32."
    if start_output(args, meta):
        if cross:
            check_parity(read(selector_path))
        return
    lines = [f"# Decoder prefill on {meta['gpu']['name']}", ""]
    selector = None
    if cross:
        selector = read(selector_path)
        if selector is None:
            selector = selector_replay(selector_path, args.image_tar, selector_adapter())
        lines.extend(format_selector(selector))
    roof = roofline(out / f"roofline_{tag}.json", specs)
    lines += ["", "| Model | dtype | B | K_cross | K_plat | Status |", "|---|---|---:|---:|---:|---|"]
    for row in roof["knees"]:
        fields = [row[k] for k in ("model", "dtype", "batch_size", "K_cross", "K_plat", "status")]
        lines.append("| " + " | ".join("—" if x is None else str(x) for x in fields) + " |")
    errors = sum(bool(row.get("oom")) for row in roof["rows"])
    lines += ["", f"{errors} of {len(roof['rows'])} points ran out of GPU memory."]
    finish_report(out, lines)
    if cross:
        check_parity(selector)


def run_live(args):
    tag = args.gpu_tag or "l4"
    code = source_pins(args)
    torch.manual_seed(lit.SEED)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)  # shield-01 environment.json
    if torch.get_num_interop_threads() != 4:
        torch.set_num_interop_threads(4)
    require(torch.cuda.is_available(), "Live measurements require CUDA")
    if tag == "l4" or "bfloat16" in args.dtypes:
        require(torch.cuda.get_device_capability() >= (8, 0) and torch.cuda.is_bf16_supported(),
                "Native BF16 requires SM80 or newer")
    attention = torch.nn.attention
    # Match the frozen L4 flash-only policy. Volta and Turing use their supported SDPA backends.
    backend = ([attention.SDPBackend.FLASH_ATTENTION] if tag == "l4" else
               [attention.SDPBackend.EFFICIENT_ATTENTION, attention.SDPBackend.MATH])
    with torch.inference_mode(), attention.sdpa_kernel(backend):
        gpu = gpu_meta(tag)
        identity = dict(
            run_id=RUN, part=args.part, gpu_tag=tag, hardware={k: v for k, v in gpu.items() if k != "clocks"},
            seed=lit.SEED, model_revisions=PINS, processor_revisions=PINS, vendor_code_sha256=VENDOR_SHA,
            source_sha256=code, backend_policy=[b.name for b in backend],
        )
        meta = dict(identity=identity, gpu=gpu)
        if args.part == "export_p0_images":
            rows, _ = frozen_rows(args, "legacy_32")
            export_pack(args, rows)
        elif args.part == "r1_qwen8_floor":
            run_floor(args, meta)
        else:
            run_decoder(args, meta)


def main(argv=None):
    args = arguments(argv)
    if args.dry_run:
        dry_run(args)
        return 0
    cache = args.cache_dir.expanduser().resolve()
    os.environ.update(HF_HOME=str(cache), HF_HUB_CACHE=str(cache / "hub"), HF_DATASETS_CACHE=str(cache / "datasets"))
    try:
        with draining(), output_lock(args.out_dir):
            run_live(args)
    except Preempted:
        return 143
    return 0


if __name__ == "__main__":
    sys.exit(main())
