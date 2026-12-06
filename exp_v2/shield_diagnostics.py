"""Frozen calibration, device parity, independent glyph probes and batch-one knees."""

from __future__ import annotations

import hashlib
import time
import zipfile
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from . import litmus_suite as lit
from .adapters import InternVL3Adapter, require
from .checkpoints import freeze, read, write
from .scorers import Method
from .shield_methods import Arm, BUDGETS, matched_method, official_masks, prepare_cpu, selector_inputs
from .shield_panels import digest
from .spectral_audit import auc, audit_page

GLYPH_DIGEST = "f7893256818625e8a0986f18b49db9824cc92cd3dc6294af0cb1fc6a00d8487a"


def calibrate(folder, adapter, catalog, rows):
    require(
        len(rows) == len({r["image_sha256"] for r in rows}) == 64, "Expected 64 distinct calibration images"
    )
    identity = dict(
        pages_sha256=digest(rows),
        rule="unweighted mean per-image retention",
        method="pred_2d",
        metric="max",
        anchored=True,
        device="cpu",
    )
    freeze(folder / "identity.json", identity)
    path = folder / "frozen.json"
    saved = read(path)
    if saved is not None:
        require(
            saved["identity"] == identity and set(saved["budgets"]) == set(map(str, BUDGETS)),
            "Incompatible frozen calibration",
        )
        return saved["budgets"]
    pages = []
    for row in rows:
        with catalog.image(row) as image:
            batch = prepare_cpu(adapter.processor, image, "Read the text.")
        pages.append(selector_inputs(adapter, batch))
    sizes = [int(thw.prod(1).sum()) // 4 for _, thw in pages]
    trials_path = folder / "trials.json"
    trials = read(trials_path, {})

    def measure(tau):
        counts = trials.setdefault(str(tau), [])
        for i in range(len(counts), len(pages)):
            counts.append(sum(map(len, official_masks(*pages[i], tau))))
            if len(counts) % 10 == 0 or len(counts) == len(pages):
                write(trials_path, trials)
        return fmean(k / n for k, n in zip(counts, sizes, strict=True))

    budgets = {}
    for percent in BUDGETS:
        goal = percent / 100
        lo, hi = 1e-8, 1.0
        tried = {lo: measure(lo), hi: measure(hi)}
        if tried[lo] > goal > tried[hi]:
            for _ in range(9):
                mid = (lo + hi) / 2
                ratio = tried[mid] = measure(mid)
                if abs(goal - ratio) <= 0.005:
                    break
                if ratio > goal:
                    lo = mid
                else:
                    hi = mid
        tau = min(tried, key=lambda t: (abs(tried[t] - goal), -tried[t], t))
        counts = trials[str(tau)]
        budgets[str(percent)] = dict(
            tau=tau,
            target=goal,
            mean_retention=tried[tau],
            pooled_retention=sum(counts) / sum(sizes),
            kept=counts,
            original=sizes,
        )
    freeze(path, dict(identity=identity, budgets=budgets))
    return budgets


def selector_timing(path, adapter, catalog, rows, tau):
    require(adapter.device.type == "cuda" and tau > 0, "Selector timing requires CPU and CUDA")
    data = read(path, {})
    for row in rows:
        key = row["dataset"] + "/" + row["id"]
        if key in data:
            continue
        with catalog.image(row) as image:
            batch = prepare_cpu(adapter.processor, image, "Read the text.")
        normalized = selector_inputs(adapter, batch)
        inputs = dict(cpu=normalized, cuda=tuple(x.to(adapter.device) for x in normalized))
        result = {}
        for value in (0.0, tau):
            masks, ms = {}, {}
            for label, dev in (("cpu", torch.device("cpu")), ("cuda", adapter.device)):
                lit.synchronize(dev)
                start = time.perf_counter()
                (masks[label],) = official_masks(*inputs[label], value)
                lit.synchronize(dev)
                ms[label] = (time.perf_counter() - start) * 1000
            same = torch.equal(masks["cpu"], masks["cuda"].cpu())
            result[str(value)] = dict(
                cpu_ms=ms["cpu"],
                gpu_ms=ms["cuda"],
                exact_mask=same,
                cpu_k=len(masks["cpu"]),
                gpu_k=len(masks["cuda"]),
            )
        data[key] = result
        write(path, data)
    require(
        len(data) == 32 and all(c["exact_mask"] for page in data.values() for c in page.values()),
        "CPU/GPU official PixelPrune masks differ; see selector_timing.json",
    )
    return {
        str(t): {dev: fmean(r[str(t)][dev] for r in data.values()) for dev in ("cpu_ms", "gpu_ms")}
        for t in (0.0, tau)
    }


def rank_curve(grouped, foreground, background):
    """Uncentered rank deflation; average patch norms only after patch-level deflation."""
    groups, patches, width = grouped.shape
    x = grouped.float().reshape(-1, width)
    if len(x) < width:
        _, left = torch.linalg.eigh(x @ x.T)
        basis = F.normalize(x.T @ left[:, -4:].flip((1,)), dim=0)
    else:
        _, right = torch.linalg.eigh(x.T @ x)
        basis = right[:, -4:].flip((1,))
    out = {}
    for rank in (0, 1, 2, 4):
        v = basis[:, :rank]
        y = x if not rank else x - (x @ v) @ v.T
        out[str(rank)] = auc(y.norm(dim=1).reshape(groups, patches).mean(1), foreground, background)
    return out


def paired_curves(pages, draws=10000):
    """Shared resampled page IDs preserve pairing across every layer, order and rank."""
    rows = list(pages.values())
    indices = np.random.default_rng(42).integers(0, len(rows), (draws, len(rows)))

    def estimate(values):
        values = np.asarray(values, dtype=float)
        require(np.isfinite(values).all(), "Glyph curve has unlabeled pages")
        lo, hi = np.quantile(values[indices].mean(1), [0.025, 0.975])
        return dict(mean=float(values.mean()), ci95=[float(lo), float(hi)], pages=len(rows))

    curves = {}
    for layer in rows[0]["layers"]:
        result = curves[layer] = {}
        for order in ("patch_first", "group_first"):
            result[order] = {}
            for rank in ("0", "1", "2", "4"):
                vals = np.array([r["layers"][layer][order][rank] for r in rows])
                raw = np.array([r["layers"][layer][order]["0"] for r in rows])
                result[order][rank] = dict(**estimate(vals), paired_delta_from_raw=estimate(vals - raw))
        result["group_minus_patch"] = {
            rank: estimate(
                [
                    r["layers"][layer]["group_first"][rank] - r["layers"][layer]["patch_first"][rank]
                    for r in rows
                ]
            )
            for rank in ("0", "1", "2", "4")
        }
    return curves


def reference_page(seed):
    """Prefer the original generator. Its recorded raster also pins font shaping across OSes."""
    with zipfile.ZipFile(Path(__file__).with_name("shield_glyph_masks.zip")) as z:
        with z.open(f"{seed}.png") as blob, Image.open(blob) as mono:
            canonical_mask = mono.convert("RGB")
    canonical_page = ImageOps.invert(canonical_mask)
    image, mask = audit_page(seed)
    if (
        image.size == canonical_page.size
        and image.tobytes() == canonical_page.tobytes()
        and mask.tobytes() == canonical_mask.tobytes()
    ):
        return image, mask, "native generator"
    return canonical_page, canonical_mask, "frozen generator raster"


def glyph_page(adapter, seed):
    image, mask, renderer = reference_page(seed)
    with image, mask:
        sha = hashlib.sha256(image.tobytes()).hexdigest()
        batch = adapter.prepare(image, "Read the text.")
        labels = adapter.prepare(mask, "Read the text.")
    grid = adapter.grid(batch)
    require(adapter.grid(labels) == grid, "Glyph annotation grid changed")
    plane = grid.luminance(labels["pixel_values"])
    ink = (plane - plane.amin()) / (plane.amax() - plane.amin()).clamp_min(1e-8)
    ink = F.max_pool2d(ink, 2 * grid.patch).flatten()
    fg, bg = ink >= 0.50, ink <= 0.02
    layers = {}

    def hook(name, patches):
        def record(module, args, out):
            grouped = out.reshape(grid.groups, patches, -1)
            patch = rank_curve(grouped, fg, bg)
            group = (
                rank_curve(grouped.mean(1, keepdim=True, dtype=torch.float32), fg, bg)
                if patches > 1
                else patch
            )
            layers[name] = dict(patch_first=patch, group_first=group)

        return record

    with ExitStack() as hooks:
        for i, block in enumerate(adapter.blocks):
            hooks.callback(block.register_forward_hook(hook(f"block_{i}", 4)).remove)
        merger = adapter.visual.merger
        hooks.callback(merger.norm.register_forward_hook(hook("pre_merger_norm", 4)).remove)
        hooks.callback(merger.register_forward_hook(hook("final_merger", 1)).remove)
        adapter.native_features(batch)
    layers["pre_merger_raw"] = layers[f"block_{len(adapter.blocks) - 1}"]
    require(len(layers) == len(adapter.blocks) + 3, "Incomplete glyph layer trajectory")
    return dict(
        image_sha256=sha,
        renderer=renderer,
        groups=grid.groups,
        foreground=int(fg.sum()),
        background=int(bg.sum()),
        layers=layers,
    )


def glyph_probe(path, adapter):
    report = read(path, dict(pages={}, seeds=list(range(42, 66)), bootstrap_draws=10000, bootstrap_seed=42))
    # Validate the renderer before an expensive spectral sweep. Different fonts,
    # shaping libraries or FreeType versions can rasterize the same text differently.
    expected = {}
    for seed in report["seeds"]:
        page, mask, _ = reference_page(seed)
        with page, mask:
            expected[str(seed)] = hashlib.sha256(page.tobytes()).hexdigest()
    require(
        hashlib.sha256("".join(expected.values()).encode()).hexdigest() == GLYPH_DIGEST,
        "Frozen glyph rasters differ from the 24 images used by both night-01 probes",
    )
    for seed in report["seeds"]:
        if str(seed) not in report["pages"]:
            report["pages"][str(seed)] = glyph_page(adapter, seed)
            write(path, report)
        require(report["pages"][str(seed)]["image_sha256"] == expected[str(seed)], "Glyph checkpoint drift")
    report["reference_pages_sha256"] = GLYPH_DIGEST
    report["curves"] = paired_curves(report["pages"])
    write(path, report)


@torch.inference_mode()
def tile_parity(adapter, batch):
    grid = adapter.grid(batch)
    require(grid.tiles > 1, "Tile parity check needs a multi-tile image")
    full = adapter.prefill(batch, Method("full"), all_logits=True)
    keep = torch.arange(grid.groups, device=adapter.device)
    method = matched_method(adapter, Arm("pixelprune_tile_keep_all", "tile_mask"), full.groups)
    state = adapter.prefill(dict(batch, _tile_keep=[keep] * grid.tiles), method, all_logits=True)
    require(
        torch.equal(full.mask, state.mask) and torch.equal(full.next_position, state.next_position),
        "Tile port changed identity cache geometry",
    )
    token = full.logits[:, -1].argmax(-1)
    mask = F.pad(full.mask, (0, 1), value=1)
    ref = adapter.model(
        input_ids=token.reshape(1, 1),
        attention_mask=mask,
        position_ids=adapter.decode_position(full.next_position),
        use_cache=True,
        return_dict=True,
        **{adapter.cache_name: full.cache},
    ).logits
    step, _ = adapter.decode_step(token, state.cache, mask, state.next_position)
    err = float((full.logits - state.logits).abs().max())
    next_err = float((ref - step).abs().max())
    require(err == next_err == 0, f"Tile keep-all failed exact prefill/cached parity ({err}, {next_err})")
    return dict(
        tiles=grid.tiles, groups=full.groups, max_abs_logit_error=err, cached_step_max_abs_error=next_err
    )


def knee(path, adapter):
    cuda = adapter.device.type == "cuda"
    timing_backend = "cuda_events" if cuda else "perf_counter_cpu_fixture"
    report = read(path, dict(rows=[], timing_backend=timing_backend))
    require(report["timing_backend"] == timing_backend, "Knee timing device changed on resume")
    done = {r["K"] for r in report["rows"]}
    device, dim = adapter.device, adapter.model.config.text_config.hidden_size
    for k in lit.KS:
        if k in done:
            continue
        length = k + 40
        rng = torch.Generator(device=device).manual_seed(42 + k)
        embeds = torch.randn(1, length, dim, device=device, dtype=adapter.model.dtype, generator=rng)
        mask = torch.ones(1, length, dtype=torch.long, device=device)
        pos = torch.arange(length, device=device).view(1, -1)
        extra = {}
        if not isinstance(adapter, InternVL3Adapter):
            pos = pos.expand(3, 1, -1)
            visual = torch.zeros_like(mask, dtype=torch.bool)
            visual[:, 20 : 20 + k] = True
            extra = dict(
                visual_pos_masks=visual,
                deepstack_visual_embeds=[
                    torch.randn(k, dim, dtype=embeds.dtype, device=device, generator=rng)
                    for _ in adapter.taps
                ],
            )

        def forward():
            out = adapter.text(
                inputs_embeds=embeds,
                attention_mask=mask,
                position_ids=pos,
                use_cache=True,
                return_dict=True,
                **extra,
            )
            return adapter.model.lm_head(out.last_hidden_state[:, -1:]).argmax(-1)

        for _ in range(3):
            forward()
        if cuda:
            events = []
            for _ in range(10):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                forward()
                end.record()
                events.append((start, end))
            events[-1][1].synchronize()
            times = [s.elapsed_time(e) for s, e in events]
        else:
            times = []
            for _ in range(10):
                start = time.perf_counter()
                forward()
                times.append((time.perf_counter() - start) * 1000)
        report["rows"].append(
            dict(
                K=k, batch_size=1, L_text=40, warmup=3, iterations=10, median_ms=median(times), times_ms=times
            )
        )
        write(path, report)
    require(len(report["rows"]) == len(lit.KS), "Incomplete knee sweep")
    report.update(lit.knee_summary(report["rows"]))
    write(path, report)
