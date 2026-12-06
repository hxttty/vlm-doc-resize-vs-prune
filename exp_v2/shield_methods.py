"""Live shield request path, including processor geometry, selection and first-token timing."""

from __future__ import annotations

import gc
import hashlib
import math
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

import torch
from PIL import Image

from . import litmus_suite as lit
from .adapters import InternVL3Adapter, require
from .datasets_eval import error_text, score_answer
from .scorers import Method, selection_observer

BUDGETS = (50, 35, 25)
DECODE_LIMIT = 32


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    budget: int = 50
    floor: bool = False
    snap: bool = False
    residual: str = "cached_L5"
    sobel: bool = True
    anchors: bool = True


def budget_k(n, percent, floor=False, snap=False):
    k = max((n * percent + 99) // 100, 256 if floor else 1)
    return min(n, 32 * ((k + 31) // 32) if snap else k)


def controller_branch(n, tiles, budget):
    if n <= 256:
        return "full"
    if tiles > 1 or (budget <= 35 and budget * n >= 25600) or n > 4096:
        return "clearexit"
    return "resize"


def official_ocr_score(sample, prediction):
    """OCRBench v1 example.py, including its case-sensitive HME100k substring test."""

    def normalize(s):
        s = s.strip().replace("\n", " ")
        return s.replace(" ", "") if sample.source == "HME100k" else s.lower()

    predicted = normalize(prediction)
    return float(any(normalize(answer) in predicted for answer in sample.answers))


def tile_count(canvas):
    blocks = math.prod(canvas)
    return blocks + int(blocks > 1)


def intern_canvas(processor, image, cap=None):
    from transformers.models.got_ocr2.image_processing_got_ocr2 import get_optimal_tiled_canvas

    ip = processor.image_processor
    size = ip.size["height"], ip.size["width"]
    require(size == (448, 448) and processor.image_seq_length == 256, "Unexpected InternVL3 tile geometry")
    return get_optimal_tiled_canvas(
        (image.height, image.width), size, ip.min_patches, ip.max_patches if cap is None else cap
    )


def tile_plan(processor, image, target, native):
    ip = processor.image_processor
    grids = {}
    for cap in range(ip.min_patches, ip.max_patches + 1):
        grid = intern_canvas(processor, image, cap)
        if tile_count(grid) <= tile_count(native):
            grids.setdefault(grid, cap)
    smaller = [g for g in grids if tile_count(g) < tile_count(native)]
    options = smaller if smaller and target < tile_count(native) * 256 else [native]

    def cost(g):
        return (
            abs(256 * tile_count(g) - target),
            abs(math.log((g[0] / g[1]) / (image.width / image.height))),
            tile_count(g),
        )

    chosen = min(options, key=cost)
    return chosen, grids[chosen], all(tile_count(g) * 256 != target for g in grids)


def prepare_cpu(processor, image, question, **image_kwargs):
    if not image_kwargs:
        return lit.prepare_cpu(processor, image, question)
    message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=[image], images_kwargs=image_kwargs, return_tensors="pt")


@contextmanager
def native_resize_timer(processor, timings):
    """Measure processor resize calls, including thumbnail resampling inside native tiling."""
    ip = processor.image_processor
    resize = ip.resize
    timings["native_resize_ms"] = 0.0

    def measured_resize(*args, **kwargs):
        start = time.perf_counter()
        value = resize(*args, **kwargs)
        timings["native_resize_ms"] += (time.perf_counter() - start) * 1000
        return value

    with lit.instance_attributes(ip, resize=measured_resize):
        yield


def prepare_intern(processor, image, question, native, target=None):
    ip = processor.image_processor
    grid, cap, unavailable = (
        (native, ip.max_patches, False) if target is None else tile_plan(processor, image, target, native)
    )
    timings = dict(tile_build_ms=0.0)
    crop = ip.crop_image_to_patches

    def measured_crop(*args, **kwargs):
        start = time.perf_counter()
        tiles = crop(*args, **kwargs)
        timings["tile_build_ms"] += (time.perf_counter() - start) * 1000
        return tiles

    with (
        lit.instance_attributes(ip, crop_image_to_patches=measured_crop),
        native_resize_timer(processor, timings),
    ):
        cpu = prepare_cpu(processor, image, question, crop_to_patches=True, max_patches=cap)
    count = tile_count(grid)
    slots = int((cpu["input_ids"] == processor.image_token_id).sum())
    require(
        tuple(cpu["pixel_values"].shape) == (count, 3, 448, 448) and slots == count * 256,
        "Native tile or visual placeholder count differs from planned canvas",
    )
    if count < tile_count(native):
        require(slots < tile_count(native) * 256, "Tile reduction failed to compact the prompt")
    return cpu, dict(
        tile_grid=list(grid),
        tiles=count,
        native_tile_grid=list(native),
        thumbnail=count > 1,
        visual_placeholders=slots,
        unattainable_target=unavailable,
        below_minimum_tile_grid=target is not None
        and target < 256 * tile_count(intern_canvas(processor, image, ip.min_patches)),
        resize_ms=timings["native_resize_ms"],
        **timings,
    )


def selector_inputs(adapter, batch):
    """Official normalized raster of 2×2 groups; each InternVL tile is a separate image."""
    pixels = batch["pixel_values"]
    if not isinstance(adapter, InternVL3Adapter):
        ip = adapter.processor.image_processor
        require(
            (ip.patch_size, ip.merge_size, ip.temporal_patch_size) == (16, 2, 2)
            and list(ip.image_mean) == list(ip.image_std) == [0.5] * 3,
            "Unexpected Qwen selector normalization",
        )
        return lit.pixel_library().normalize_pixel_values_for_selector(pixels), batch["image_grid_thw"]
    grid = adapter.grid(batch)
    ip = adapter.processor.image_processor
    mean = pixels.new_tensor(ip.image_mean).reshape(1, 3, 1, 1)
    std = pixels.new_tensor(ip.image_std).reshape(1, 3, 1, 1)
    rgb = pixels * std + mean
    g, w, p = grid.height, grid.width, grid.patch
    packed = rgb.reshape(grid.tiles, 3, g, 2, p, w, 2, p).permute(0, 2, 5, 3, 6, 1, 4, 7)
    thw = pixels.new_tensor([[1, 2 * g, 2 * w]] * grid.tiles, dtype=torch.long)
    return packed.reshape(-1, 3 * p * p), thw


def official_masks(pixels, thw, tau):
    return lit.pixel_library().compute_merged_keep_indices(
        pixels, thw, spatial_merge_size=2, method="pred_2d", metric="max", threshold=tau, anchored=True
    )


def restore_groups(masks, per_tile, *, floor, snap=False):
    """Keep all official IDs and restore omissions in tile-major, row-major order."""
    n = per_tile * len(masks)
    raw = sum(map(len, masks))
    base = max(raw, min(256, n)) if floor else raw
    target = min(n, 32 * math.ceil(base / 32)) if snap else base
    if target > raw:
        keep = torch.zeros(len(masks), per_tile, device=masks[0].device, dtype=torch.bool)
        for row, indices in zip(keep, masks, strict=True):
            row[indices] = True
        flat = keep.flatten()
        flat[(~flat).nonzero().flatten()[: target - raw]] = True
        masks = [row.nonzero().flatten() for row in keep]
    return masks, dict(
        official_k=raw,
        floor_added=base - raw,
        snap32_added=target - base,
        upward_floor_snap=base > raw,
        restore_order="tile-major row-major",
    )


class SelectionTimer:
    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.events = []
        self.cpu_ms = 0.0
        self.eigensolve_calls = 0
        self.exit_quotas = {}

    @contextmanager
    def interval(self):
        if self.cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            yield
            end.record()
            self.events.append((start, end))
        else:
            start = time.perf_counter()
            yield
            self.cpu_ms += (time.perf_counter() - start) * 1000

    def milliseconds(self):
        return self.cpu_ms + sum(start.elapsed_time(end) for start, end in self.events)


def matched_method(adapter, arm, k):
    b = arm.budget / 100
    if arm.kind == "geo_pre":
        return replace(lit.PRE, name=arm.name, target_k=k)
    if arm.kind in ("geo_post", "legacy"):
        return replace(lit.POST, name=arm.name, target_k=k)
    if arm.kind in ("previt", "tile_mask"):
        stages, scorer = ((-1, b),), "previt_grad"
    else:
        require(arm.kind == "clearexit", f"Unknown shield selector {arm.kind}")
        stages = ((5, 0.8), (11, b)) if isinstance(adapter, InternVL3Adapter) else ((adapter.lucid, b),)
        scorer = "clearexit_v2"
    return Method(
        arm.name,
        scorer,
        stages,
        min_tokens=0,
        snap_32=False,
        target_k=k,
        residual_mode=arm.residual,
        use_grad=arm.sobel,
        use_anchors=arm.anchors,
    )


def empty_measurement(arm):
    fields = (
        "e2e_ttft_ms",
        "preprocess_ms",
        "resize_ms",
        "selector_ms",
        "model_ttft_ms",
        "vit_ms",
        "llm_prefill_ms",
        "peak_vram_mib",
        "requested_k",
        "original_tokens",
        "kept_tokens",
        "kept_ratio",
        "score",
        "error",
    )
    return dict.fromkeys(fields) | dict(method=arm.name, budget_pct=arm.budget)


@torch.inference_mode()
def evaluate(
    adapter,
    image,
    question,
    sample,
    ds,
    arm,
    taus,
    *,
    target_k=None,
    replay=None,
    continuations=None,
    dispatch=False,
):
    """One decoded-PIL-to-first-token observation. Never charge a previous request's preparation."""
    record = empty_measurement(arm)
    device = adapter.device
    lit.synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        _request(
            adapter,
            image,
            question,
            sample,
            ds,
            arm,
            taus,
            target_k,
            replay,
            record,
            start,
            continuations,
            dispatch,
        )
    except Exception as exc:
        oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
        record.update(
            error=error_text(exc),
            score=None,
            oom=oom,
            elapsed_to_error_ms=(time.perf_counter() - start) * 1000,
            peak_vram_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        )
    if record.get("oom"):
        # The exception traceback and its live tensors have left scope.
        gc.collect()
        torch.cuda.empty_cache()
    return record


def _request(a, image, question, sample, ds, arm, taus, target, replay, row, start, continuations, dispatch):
    intern = isinstance(a, InternVL3Adapter)
    native = intern_canvas(a.processor, image) if intern else lit.original_grid(a.processor, image)
    tiles = tile_count(native) if intern else 1
    n = 256 * tiles if intern else math.prod(native)
    b = arm.budget
    policy = budget_k(n, b, arm.floor, arm.snap)
    k = target if target is not None else policy
    require(0 < k <= n, "Requested K outside the native image")
    row.update(
        original_tokens=n,
        native_tiles=tiles,
        nominal_k=budget_k(n, b),
        requested_k=k,
        resize_ms=0.0,
        selector_ms=0.0,
        grid_mismatch=False,
    )
    if dispatch:
        candidate = controller_branch(n, tiles, b)
        # The winning matrix arm doubles as the live request only when this actual
        # dispatch enters that branch inside the outer clock. Full is measured once.
        if candidate == arm.kind and (candidate != "resize" or arm.floor):
            row["dispatch_budget"] = b
            arm = replace(arm, kind="controller", floor=True, snap=True)
            policy = budget_k(n, b, True, True)
    if arm.kind == "controller":
        branch = controller_branch(n, tiles, b)
        row["chosen_branch"] = branch
        replay = replay.get(branch) if replay else None
        if replay and replay["error"]:
            replay = None
        arm = replace(arm, kind=branch)
        if branch == "clearexit":
            if intern:
                grid, _, _ = tile_plan(a.processor, image, policy, native)
                k = tile_count(grid) * 256
            else:
                k = math.prod(lit.resize_grid(*native, target=policy, minimum=min(256, n)))
            require(target is None or k == target, "Live planner disagrees with the realized resize K")
            row["requested_k"] = k
    if arm.kind == "pixel" and arm.floor and n <= 256:
        row.update(
            bypass_native_full=True, official_k=None, floor_added=0, snap32_added=0, upward_floor_snap=False
        )
        arm = replace(arm, kind="full")
    if arm.kind == "full":
        row["requested_k"] = n
    method = Method("full")
    chosen = native
    if intern:
        cpu, geometry = prepare_intern(
            a.processor, image, question, native, k if arm.kind == "resize" else None
        )
        row.update(geometry)
        planned = row["visual_placeholders"]
    else:
        if arm.kind == "resize":
            chosen = lit.resize_grid(*native, target=k, minimum=min(n, 256) if arm.floor else 1)
        if chosen == native:
            with native_resize_timer(a.processor, row):
                cpu = prepare_cpu(a.processor, image, question)
            row["resize_ms"] = row["native_resize_ms"]
            row["pil_resize_ms"] = 0.0
        else:
            tic = time.perf_counter()
            rh, rw = chosen
            with image.resize((32 * rw, 32 * rh), Image.Resampling.BICUBIC) as im:
                row["resize_ms"] = (time.perf_counter() - tic) * 1000
                row.update(pil_resize_ms=row["resize_ms"], native_resize_ms=0.0)
                cpu = prepare_cpu(a.processor, im, question, do_resize=False)
        planned = math.prod(chosen)
        require(
            cpu["image_grid_thw"].tolist() == [[1, 2 * chosen[0], 2 * chosen[1]]]
            and int((cpu["input_ids"] == a.image_id).sum()) == planned,
            "Qwen resize grid or slots differ",
        )
        row.update(native_grid=list(native), grid=list(chosen), tiles=1, visual_placeholders=planned)
    batch = {key: value.to(a.device) for key, value in cpu.items()}
    ext_ms = 0.0
    mask_identity = None
    observer = SelectionTimer(a.device)
    with ExitStack() as stack:
        if arm.kind == "pixel":
            tau = 0.0 if arm.name.endswith("tau0") else taus[str(b)]["tau"]
            lit.synchronize(a.device)
            tic = time.perf_counter()
            masks = official_masks(*selector_inputs(a, cpu), tau)
            masks, stats = restore_groups(masks, n // tiles, floor=arm.floor, snap=arm.snap)
            k = sum(map(len, masks))
            mask_identity = tuple(hashlib.sha256(m.numpy().tobytes()).hexdigest() for m in masks)
            row.update(
                stats,
                tau=tau,
                selector_device="cpu",
                bypass_native_full=False,
                per_tile_kept=list(map(len, masks)),
            )
            if intern:
                batch["_tile_keep"] = [m.to(a.device) for m in masks]
                method = matched_method(a, replace(arm, kind="tile_mask"), k)
            else:
                (patches,) = lit.pixel_library().merged_indices_to_patch_indices(masks, 4, a.device)
                batch["_pixel_patches"] = patches
                stack.enter_context(lit.pixel_patch(a, a.shield_pixel_backend))
            lit.synchronize(a.device)
            ext_ms = (time.perf_counter() - tic) * 1000
            if arm.name.endswith("tau0"):
                row["requested_k"] = None  # Threshold zero has no nominal retention target.
        elif arm.kind not in ("full", "resize"):
            method = matched_method(a, arm, k)
        # Only exactly identical model inputs and selection schedules may share the
        # continuation. Routing, preparation, selection and prefill still run live.
        layout = row.get("tile_grid", chosen)
        schedule = [(layer, method.count(n // tiles, ratio, tiles)) for layer, ratio in method.stages]
        signature = repr(
            (
                tuple(layout),
                method.scorer,
                method.target_k,
                schedule,
                method.residual_mode,
                method.use_grad,
                method.use_anchors,
                mask_identity,
            )
        )
        row["execution_signature"] = signature
        if replay is None and continuations is not None:
            replay = continuations.get(signature)
        token = selection_observer.set(observer)
        stack.callback(selection_observer.reset, token)
        lit.synchronize(a.device)
        prepared = time.perf_counter()
        row["preprocess_ms"] = (prepared - start) * 1000

        def first_token(value):
            lit.synchronize(a.device)
            first = time.perf_counter()
            row.update(
                e2e_ttft_ms=(first - start) * 1000,
                model_wall_to_first_ms=(first - prepared) * 1000,
                first_token_id=int(value.item()),
                first_token_peak_mib=torch.cuda.max_memory_allocated(a.device) / 2**20
                if a.device.type == "cuda"
                else None,
            )

        result = a.run_prepared(
            batch, method, 1 if replay else DECODE_LIMIT, on_first_token=first_token, reset_peak=False
        )
    achieved = result["kept_tokens"]
    expected = n if arm.kind == "full" else planned if arm.kind == "resize" else k
    require(achieved == expected, f"{arm.name} achieved {achieved} groups, expected {expected}")
    row.update(
        result,
        original_tokens=n,
        target_k=row["requested_k"] if arm.kind != "pixel" else None,
        kept_ratio=achieved / n,
        grid_mismatch=arm.kind == "resize" and k != achieved,
        selector_ms=ext_ms + observer.milliseconds(),
        input_selector_ms=ext_ms,
        eigensolve_calls=observer.eigensolve_calls,
        actual_exit_quotas=observer.exit_quotas,
    )
    row.update(request_peak_vram_mib=result["peak_vram_mib"], peak_vram_mib=row.pop("first_token_peak_mib"))
    if arm.kind == "clearexit" and intern:
        per_tile, extra = divmod(k, tiles)
        first_quota = max(math.ceil(n / tiles * 0.8), math.ceil(k / tiles))
        final_quotas = [per_tile + int(i < extra) for i in range(tiles)]
        require(
            observer.exit_quotas == {5: [first_quota] * tiles, 11: final_quotas},
            "Observed InternVL exit schedule or tile quotas differ from the matched intervention",
        )
        row.update(
            residual_mode=arm.residual,
            residual_source="recomputed_current" if arm.residual == "recomputed" else arm.residual,
            sobel=arm.sobel,
            anchors=arm.anchors,
            anchor_ratio=method.anchor_ratio,
            exit_layers=[5, 11],
            l5_per_tile=observer.exit_quotas[5][0],
            l11_per_tile=observer.exit_quotas[11],
        )
        require(
            arm.residual != "absent" or observer.eigensolve_calls == 0,
            "Absent residual invoked an eigensolve",
        )
    if replay:
        require(
            row["execution_signature"] == replay["execution_signature"]
            and row["first_token_id"] == replay["first_token_id"]
            and achieved == replay["kept_tokens"],
            "Execution path, mask, K or first token differs from the scored branch",
        )
        row.update(
            prediction=replay["prediction"],
            score=replay["score"],
            score_source=replay["method"],
            decode_limit=1,
            scored_generated_tokens=replay.get("scored_generated_tokens", replay["generated_tokens"]),
        )
    else:
        score = (
            official_ocr_score(sample, row["prediction"])
            if ds == "OCRBench"
            else score_answer(ds, row["prediction"], sample)
        )
        row.update(score=score, decode_limit=DECODE_LIMIT)
