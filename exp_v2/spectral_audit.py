"""Exact block spectra and group-level foreground/background discrimination."""

from __future__ import annotations

import random
from contextlib import ExitStack

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .adapters import InternVL3Adapter, patch_indices
from .scorers import residual_norm, spectrum


def audit_page(seed):
    """Controlled text document and pixel-aligned white-ink-on-black annotation."""
    rng = random.Random(seed)
    w, h = rng.choice([(448, 448), (672, 336), (384, 576)])
    mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask)
    for y in range(18, h - 24, rng.randint(35, 63)):
        size = rng.randrange(14, 27)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()
        text = f"{rng.choice(['Invoice', 'Quantity', 'Reference', 'Date', 'Total'])}    {rng.randint(100, 99999)}"
        draw.text((rng.randrange(8, w // 3), y), text, fill=255, font=font)
    return mask.point(lambda x: 255 - x).convert("RGB"), mask.convert("RGB")


def auc(scores, foreground, background):
    neg, pos = scores[background].sort().values, scores[foreground]
    if not len(neg) or not len(pos):
        return None
    ranks = torch.searchsorted(neg, pos) + torch.searchsorted(neg, pos, right=True)
    return (ranks.float().mean() / (2 * len(neg))).item()


def layer_metrics(grouped, foreground, background):
    """[groups, patches per group, width]. Spectra use every patch, excluding CLS."""
    x = grouped.float().flatten(0, 1)
    eigen, direction = spectrum(x)
    p = eigen / eigen.sum().clamp_min(1e-30)
    unit = F.normalize(x, dim=1)
    n = len(x)
    result = dict(
        top1_energy=p[-1].item() if eigen[-1] > 0 else None,
        effective_rank=(-torch.special.xlogy(p, p).sum()).exp().item() if eigen[-1] > 0 else None,
        mean_pairwise_cosine=((unit.sum(0).square().sum() - unit.square().sum()) / (n * (n - 1))).item()
        if n > 1
        else None,
    )
    for name, norms in (
        ("raw", x.norm(dim=1)),
        ("centered", (x - x.mean(0)).norm(dim=1)),
        ("residual", residual_norm(x, direction)),
    ):
        result[name + "_auc"] = auc(norms.reshape(grouped.shape[:2]).mean(1), foreground, background)
    return result


@torch.inference_mode()
def audit_image(adapter, image):
    """Accept PIL image, (image, aligned binary text mask), or prepared fixture batch."""
    mask = None
    if isinstance(image, tuple):
        image, mask = image
    batch = image if isinstance(image, dict) else adapter.prepare(image, "Read the text.")
    grid = adapter.grid(batch)
    groups = grid.groups * grid.tiles
    if mask is not None:
        if mask.size != image.size:
            raise ValueError("Text annotation must match original image dimensions")
        labels = adapter.prepare(mask, "Read the text.")
        if adapter.grid(labels) != grid:
            raise ValueError("Processor produced a different mask grid")
        plane = grid.luminance(labels["pixel_values"])
        lo, hi = plane.amin(), plane.amax()
        # Ignore ambiguous groups containing only faint resampling fringes.
        strength = F.max_pool2d((plane - lo) / (hi - lo).clamp_min(1e-8), 2 * grid.patch).flatten()
        foreground, background = strength >= 0.50, strength <= 0.02
        definition = "Aligned text mask; group maximum >=0.50 ink or <=0.02 background"
    else:
        energy = grid.gradient(batch["pixel_values"]).flatten()
        order = energy.argsort(stable=True)
        k = min(groups // 2, max(1, int(0.3 * groups)))
        background, foreground = order[:k], order[groups - k :]
        if k:
            foreground = foreground[energy[foreground] > energy[background].max()]
        definition = "Unannotated image; top/bottom 30% Sobel proxy, boundary ties excluded"

    intern = isinstance(adapter, InternVL3Adapter)
    layout = patch_indices(grid, adapter.device) if intern else None
    modules = [(f"block_{i}", block, True) for i, block in enumerate(adapter.blocks)]
    if intern:
        modules.append(("final_projector", adapter.projector, False))
    else:
        modules.extend((f"deepstack_{i}", tap, False) for i, tap in adapter.taps.items())
        modules.append(("final_merger", adapter.visual.merger, False))
    layers = {}

    def hook(name, block):
        def record(module, args, out):
            if block and intern:
                out = out[:, layout]
            x = out.reshape(groups, 4 if block else 1, out.shape[-1])
            layers[name] = layer_metrics(x, foreground, background)

        return record

    with ExitStack() as stack:
        for name, module, block in modules:
            stack.callback(module.register_forward_hook(hook(name, block)).remove)
        adapter.native_features(batch)
    if len(layers) != len(modules):
        raise RuntimeError("Incomplete layer audit")

    def size(selector):
        return selector.sum().item() if selector.dtype == torch.bool else selector.numel()

    return dict(
        groups=groups,
        labeling=definition,
        foreground=size(foreground),
        background=size(background),
        layers=layers,
    )
