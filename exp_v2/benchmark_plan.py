"""Published comparison matrix. Ratios use the original grid; layers are zero-based.

All equal-budget (*_eq_*) methods set min_tokens=0 and snap_32=False so every
method keeps the exact same token count as DivPrune/DART/GeoPrune on every image.
Deployment-ready (*_adapt_*) modes additionally enable a 256-token floor
and 32-token hardware alignment to avoid tiny-image overhead and OCR collapse.
"""

from dataclasses import dataclass, replace

from .scorers import Method

CORE_STAGES = ("qwen3_4b_main", "qwen3_4b_ablation", "qwen3_8b", "internvl3_8b")
ADDON_STAGES = ("qwen3_4b_ewsg_iso", "qwen3_4b_plateau_fair", "qwen3_4b_sensitivity", "qwen3_8b_adapt")


@dataclass(frozen=True)
class Stage:
    model: str
    depth: int
    taps: tuple
    datasets: dict
    methods: tuple
    audit: bool = False


def plan():
    q4 = "Qwen/Qwen3-VL-4B-Instruct"
    q8 = "Qwen/Qwen3-VL-8B-Instruct"
    main = dict(OCRBench=400, DocVQA=200, ChartQA=200, TextVQA=200, MMBench=200)
    main["CV-Bench-Count"] = 120
    ablation = dict(OCRBench=200, DocVQA=100, ChartQA=100)
    eight_datasets = {"OCRBench": 250, "DocVQA": 120, "ChartQA": 120, "MMBench": 120}

    def comparisons(depth, taps, *, both_post=False, dart=True, include_adapt=False):
        start, mid, end = taps
        methods = [Method("full")]
        for kind in ("divprune", "dart", "geoprune"):
            if kind == "dart" and not dart:
                continue
            for pct in (50, 35) if both_post else (50,):
                methods.append(
                    Method(f"{kind}_{pct}", kind, ((depth - 1, pct / 100),), min_tokens=0, snap_32=False)
                )
        methods.append(Method("previt_grad_50", "previt_grad", ((-1, 0.50),), min_tokens=0, snap_32=False))
        methods.extend(
            [
                Method(
                    "clearexit_eq_50",
                    "clearexit_v2",
                    ((start, 0.80), (mid, 0.50)),
                    min_tokens=0,
                    snap_32=False,
                ),
                Method(
                    f"clearexit_L{start}_eq_50",
                    "clearexit_v2",
                    ((start, 0.50),),
                    min_tokens=0,
                    snap_32=False,
                ),
                Method(
                    "clearexit_eq_35",
                    "clearexit_v2",
                    ((start, 0.75), (mid, 0.50), (end, 0.35)),
                    min_tokens=0,
                    snap_32=False,
                ),
            ]
        )
        if include_adapt:
            methods.append(
                Method(
                    "clearexit_adapt_50",
                    "clearexit_v2",
                    ((start, 0.80), (mid, 0.50)),
                    min_tokens=256,
                    snap_32=True,
                )
            )
        return tuple(methods)

    t4, t8 = (5, 11, 17), (8, 16, 24)
    four = comparisons(24, t4, both_post=True, dart=True, include_adapt=True)
    ref_eq = next(m for m in four if m.name == "clearexit_eq_50")
    ref_adapt = next(m for m in four if m.name == "clearexit_adapt_50")
    variants = (
        ref_eq,
        replace(ref_eq, name="abl_no_ewsg_50", use_early_window=False),
        replace(ref_eq, name="abl_no_grad_50", use_grad=False),
        replace(ref_eq, name="abl_no_anchors_50", use_anchors=False),
        replace(ref_eq, name="abl_zero_ds_50", deepstack_mode="zero"),
        replace(ref_eq, name="abl_uniform_50", scorer="vit_uniform"),
        ref_adapt,
        replace(ref_adapt, name="clearexit_L5_adapt_50", stages=((5, 0.50),)),
    )
    isolation = tuple(
        replace(
            ref_eq,
            name=f"iso_L{layer}_{label}_50",
            stages=((layer, 0.50),),
            use_early_window=cached,
            use_grad=full,
            use_anchors=full,
        )
        for layer, label, cached, full in (
            (11, "cur_spec_only", False, False),
            (11, "ewsg_only", True, False),
            (11, "cur_full", False, True),
            (11, "ewsg_full", True, True),
            (17, "cur_spec_only", False, False),
            (17, "ewsg_only", True, False),
        )
    )
    sensitivity = (
        *(replace(ref_adapt, name=f"sens_floor_{n}", min_tokens=n) for n in (128, 192, 320, 384)),
        replace(ref_eq, name="sens_anchor_05", anchor_ratio=0.05),
        replace(ref_eq, name="sens_anchor_20", anchor_ratio=0.20),
        replace(ref_eq, name="sens_grad_05", grad_weight=0.5),
        replace(ref_eq, name="sens_grad_20", grad_weight=2.0),
    )

    def adaptive(name, scorer, stages):
        return replace(ref_adapt, name=name, scorer=scorer, stages=stages)

    previt_adapt = adaptive("previt_grad_adapt_50", "previt_grad", ((-1, 0.50),))
    return {
        "qwen3_4b_main": Stage(q4, 24, t4, main, four),
        "qwen3_4b_ablation": Stage(q4, 24, t4, ablation, variants),
        "qwen3_8b": Stage(
            q8,
            27,
            t8,
            eight_datasets,
            comparisons(27, t8, both_post=False, dart=True, include_adapt=False),
            True,
        ),
        "internvl3_8b": Stage(
            "OpenGVLab/InternVL3-8B-hf",
            24,
            (),
            dict(OCRBench=200, DocVQA=100, ChartQA=100, MMBench=100),
            comparisons(24, t4, both_post=False, dart=False, include_adapt=False),
            True,
        ),
        "qwen3_4b_ewsg_iso": Stage(q4, 24, t4, ablation, isolation),
        "qwen3_4b_plateau_fair": Stage(
            q4,
            24,
            t4,
            main,
            (
                adaptive("divprune_adapt_50", "divprune", ((23, 0.50),)),
                adaptive("geoprune_adapt_50", "geoprune", ((23, 0.50),)),
                previt_adapt,
                adaptive("clearexit_L5_adapt_50", "clearexit_v2", ((5, 0.50),)),
            ),
        ),
        "qwen3_4b_sensitivity": Stage(q4, 24, t4, ablation, sensitivity),
        "qwen3_8b_adapt": Stage(
            q8,
            27,
            t8,
            eight_datasets,
            (
                adaptive("divprune_adapt_50", "divprune", ((26, 0.50),)),
                previt_adapt,
                adaptive("clearexit_adapt_50", "clearexit_v2", ((8, 0.80), (16, 0.50))),
                adaptive("clearexit_L8_adapt_50", "clearexit_v2", ((8, 0.50),)),
            ),
        ),
    }
