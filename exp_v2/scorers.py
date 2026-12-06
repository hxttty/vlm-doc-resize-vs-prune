"""Group scoring in FP32. All spatial IDs refer to original 2×2 merge groups."""

from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps

import torch
import torch.nn.functional as F

POST = frozenset(("divprune", "dart", "geoprune"))
EARLY = frozenset(("vit_uniform", "v1_local_grad", "clearexit_v2"))

# An optional per-request observer. Historical runs never install one.
selection_observer = ContextVar("selection_observer", default=None)


def timed_selection(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        observer = selection_observer.get()
        if observer is None:
            return fn(*args, **kwargs)
        with observer.interval():
            return fn(*args, **kwargs)
    return call


@dataclass(frozen=True)
class Method:
    name: str
    scorer: str = "full"
    # Zero-based block outputs. -1 denotes before block 0. POST uses final block.
    stages: tuple[tuple[int, float], ...] = ()
    use_early_window: bool = True
    use_grad: bool = True
    use_anchors: bool = True
    min_tokens: int = 192
    snap_32: bool = True
    deepstack_mode: str = "sync"
    rank_gated: bool = False
    anchor_ratio: float = 0.1
    grad_weight: float = 1.0
    residual_mode: str | None = None
    target_k: int | None = None  # Final total across the image, including the thumbnail.

    @property
    def cached_residual(self):
        return self.use_early_window if self.residual_mode is None else self.residual_mode == "cached_L5"

    def configuration(self):
        return {key: value for key, value in asdict(self).items() if value is not None}

    def validate(self, depth, lucid):
        if self.scorer not in POST | EARLY | {"full", "previt_grad"}:
            raise ValueError(f"Unknown scorer {self.scorer}")
        layers = [i for i, _ in self.stages]
        ratios = [r for _, r in self.stages]
        if (
            layers != sorted(set(layers))
            or ratios != sorted(ratios, reverse=True)
            or any(not 0 < r <= 1 for r in ratios)
            or self.min_tokens < 0
            or not 0.0 <= self.anchor_ratio <= 1.0
            or not self.grad_weight >= 0.0
            or self.deepstack_mode not in ("sync", "zero")
            or self.residual_mode not in (None, "cached_L5", "recomputed", "absent")
            or (self.target_k is not None and (type(self.target_k) is not int or self.target_k < 1))
        ):
            raise ValueError(f"Invalid method {self}")
        if self.scorer == "full":
            valid = not layers
        elif self.scorer == "previt_grad":
            valid = layers == [-1]
        elif self.scorer in POST:
            valid = layers == [depth - 1]
        else:
            valid = bool(layers) and 0 <= layers[0] <= layers[-1] < depth
            if self.scorer == "clearexit_v2" and self.cached_residual:
                valid = valid and lucid <= layers[0]
        if not valid:
            raise ValueError(f"Unsupported schedule {self} for depth={depth}, lucid={lucid}")

    def count(self, groups, ratio, tiles=1):
        """Uniform per-tile budget. The safety floor applies once per image."""
        if self.target_k is not None and self.stages and ratio == self.stages[-1][1]:
            if self.target_k > groups * tiles:
                raise ValueError("Matched budget exceeds the native image")
            return math.ceil(self.target_k / tiles)
        k = max(1, math.ceil(groups * ratio))
        if self.scorer in POST or self.scorer in {"clearexit_v2", "previt_grad", "vit_uniform"}:
            k = max(k, math.ceil(self.min_tokens / tiles))
            if self.snap_32:
                k = 32 * math.ceil(k / 32)
        if self.target_k is not None:
            k = max(k, math.ceil(self.target_k / tiles))
        return min(groups, k)


@dataclass(frozen=True)
class Grid:
    height: int
    width: int
    patch: int
    temporal: int = 1
    tiles: int = 1

    @property
    def groups(self):
        return self.width * self.height

    def luminance(self, pixels):
        weights = torch.tensor([0.299, 0.587, 0.114], device=pixels.device)
        if pixels.ndim == 4:
            expected = (self.tiles, 3, self.height * 2 * self.patch, self.width * 2 * self.patch)
            if tuple(pixels.shape) != expected:
                raise ValueError(f"Tile layout {pixels.shape}, expected {expected}")
            return (pixels.float() * weights.view(1, 3, 1, 1)).sum(1, keepdim=True)
        if pixels.ndim != 2 or self.tiles != 1:
            raise ValueError("Expected packed Qwen patches or rectangular RGB tiles")
        p = self.patch
        rgb = pixels.reshape(self.height, self.width, 2, 2, 3, self.temporal, p, p)[..., 0, :, :]
        gray = (rgb.float() * weights.view(1, 1, 1, 1, 3, 1, 1)).sum(4)
        return gray.permute(0, 2, 4, 1, 3, 5).reshape(1, 1, self.height * 2 * p, self.width * 2 * p)

    def gradient(self, pixels):
        plane = self.luminance(pixels)
        kernel = plane.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        deriv = F.conv2d(
            F.pad(plane, (1, 1, 1, 1), mode="replicate"), torch.stack((kernel, kernel.T))[:, None]
        )
        return F.avg_pool2d(deriv.square().sum(1, keepdim=True), 2 * self.patch).reshape(self.tiles, -1)


def spectrum(x):
    """Ascending squared singular values and leading right singular vector."""
    observer = selection_observer.get()
    if observer is not None:
        observer.eigensolve_calls += 1
    x = x.float()
    if x.shape[0] < x.shape[1]:
        values, left = torch.linalg.eigh(x @ x.T)
        direction = F.normalize(x.T @ left[:, -1], dim=0)
    else:
        values, right = torch.linalg.eigh(x.T @ x)
        direction = right[:, -1]
    return values.clamp_min(0), direction


def residual_norm(x, direction):
    x = x.float()
    return (x - (x @ direction).unsqueeze(-1) * direction).norm(dim=-1)


def standardize(x):
    return (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-8)


def spatial_order(grid, active):
    """Return local indices, visiting coarser dyadic residue classes first."""
    y, x = active // grid.width, active % grid.width
    priority = torch.zeros_like(active)
    for bit in range((max(grid.height, grid.width) - 1).bit_length()):
        yb, xb = (y >> bit) & 1, (x >> bit) & 1
        priority = (priority << 2) | ((yb ^ xb) << 1) | yb
    return priority.argsort(dim=-1, stable=True)


def divprune(x, k):
    """Exact max-min cosine FPS. Initialize at the most isolated token.

    Cache up to 64 MiB of embedding similarities (never attention weights).
    Above 4096 tokens stream the initialization and each pivot update.
    All greedy indices stay on-device, including for duplicate embeddings.
    """
    z = F.normalize(x.float(), dim=-1)
    n = len(z)
    cache = z @ z.T if n <= 4096 else None
    nearest = z.new_empty(n)
    for start in range(0, n, 512):
        end = min(n, start + 512)
        sims = cache[start:end] if cache is not None else z[start:end] @ z.T
        sims[:, start:end].diagonal().fill_(-torch.inf)
        nearest[start:end] = sims.amax(1)
    pivot = nearest.argmin().reshape(1)
    redundancy = z.new_full((n,), -torch.inf)
    chosen = torch.empty(k, device=z.device, dtype=torch.long)
    for i in range(k):
        chosen[i : i + 1] = pivot
        if i + 1 < k:
            sim = (
                cache.index_select(0, pivot).flatten()
                if cache is not None
                else (z @ z.index_select(0, pivot).T).flatten()
            )
            redundancy = torch.maximum(redundancy, sim)
            redundancy.scatter_(0, pivot, torch.inf)
            pivot = redundancy.argmin().reshape(1)
    return chosen.sort().values


@timed_selection
def post_indices(scorer, x, count):
    """Pre-LLM selection ranks all projected groups of an image together."""
    if not 0 < count <= len(x) or scorer not in POST:
        raise ValueError("Invalid Pre-LLM selection")
    if count == len(x):
        return torch.arange(count, device=x.device)
    if scorer == "divprune":
        return divprune(x, count)
    if scorer == "geoprune":
        score = residual_norm(x, spectrum(x)[1])
    else:
        pivots = min(count, max(4, min(16, math.ceil(0.02 * len(x)))))
        pivot_ids = x.float().norm(dim=1).argsort(descending=True, stable=True)[:pivots]
        unit = F.normalize(x.float(), dim=1)
        score = -(unit @ unit[pivot_ids].T).amax(1)
        score[pivot_ids] = torch.inf
    return score.argsort(descending=True, stable=True)[:count].sort().values


class Selection:
    """One image's pruning state. Tile-local IDs stay in original spatial order."""

    def __init__(self, grid, method, pixels):
        self.grid, self.method = grid, method
        self.ids = torch.arange(grid.groups, device=pixels.device).expand(grid.tiles, -1)
        self.cache = None
        self.grad = None
        self.ratios = dict(method.stages)
        self.pixels = pixels

    def choose(self, layer, lucid, grouped, *, quotas=None):
        """grouped() lazily returns [tiles, active, channels]. Return local kept IDs."""
        observer = selection_observer.get()
        if observer is None:
            return self._choose(layer, lucid, grouped, quotas)
        before = self.ids.size(1)
        with observer.interval():
            local = self._choose(layer, lucid, grouped, quotas)
        if layer in self.ratios:
            if local is None:
                counts = [before] * self.grid.tiles
            elif isinstance(local, list):
                counts = [indices.numel() for indices in local]
            else:
                counts = [local.size(1)] * self.grid.tiles
            observer.exit_quotas[layer] = counts
        return local

    def _choose(self, layer, lucid, grouped, quotas):
        method, ids = self.method, self.ids
        k = method.count(self.grid.groups, self.ratios.get(layer, 1), self.grid.tiles)
        pruning = layer in self.ratios and (min(quotas) if quotas else k) < ids.size(1)
        cache_here = (
            layer == lucid
            and method.scorer == "clearexit_v2"
            and method.cached_residual
            and (method.target_k < ids.numel() if method.target_k is not None else
                 method.count(self.grid.groups, method.stages[-1][1], self.grid.tiles) < ids.size(1))
        )
        if not pruning and not cache_here:
            return None
        if method.scorer == "vit_uniform":
            order = spatial_order(self.grid, ids)
        else:
            score = None
            if method.scorer != "previt_grad" and method.residual_mode != "absent":
                if (
                    cache_here
                    or not method.cached_residual
                    or method.scorer == "v1_local_grad"
                    or method.rank_gated
                ):
                    x = grouped().float().reshape(ids.numel(), -1)
                    values, direction = spectrum(x)
                    current = residual_norm(x, direction).reshape_as(ids)
                    if cache_here:
                        self.cache = current
                if not pruning:
                    return None
                if self.cache is None:
                    score = standardize(current)
                else:
                    score = standardize(self.cache.gather(1, ids))
                    if method.rank_gated and not cache_here:
                        energy = values[-1] / values.sum().clamp_min(1e-30)
                        weight = torch.where(energy < 0.60, (1 - energy).square(), 0.0)
                        score = (1 - weight) * score + weight * standardize(current)
            if method.use_grad or method.scorer in ("previt_grad", "v1_local_grad"):
                if self.grad is None:
                    self.grad = self.grid.gradient(self.pixels)
                gradient = standardize(self.grad.gather(1, ids))
                score = gradient if score is None else torch.add(score, gradient, alpha=method.grad_weight)
            if score is None:
                # With no signal, stable descending sort visits original IDs in order.
                score = torch.zeros_like(ids, dtype=torch.float32)
            if method.use_anchors and method.anchor_ratio > 0:
                anchors = spatial_order(self.grid, ids)
                if quotas:
                    for row, quota in enumerate(quotas):
                        score[row, anchors[row, :max(1, round(method.anchor_ratio * quota))]] = torch.inf
                else:
                    score.scatter_(1, anchors[:, :max(1, round(method.anchor_ratio * k))], torch.inf)
            order = score.argsort(dim=1, descending=True, stable=True)
        if quotas:
            # The final ragged exit is consumed by tile-length buckets in the InternVL adapter.
            return [row[:q].sort().values for row, q in zip(order, quotas, strict=True)]
        local = order[:, :k].sort(dim=1).values
        self.ids = ids.gather(1, local)
        return local
