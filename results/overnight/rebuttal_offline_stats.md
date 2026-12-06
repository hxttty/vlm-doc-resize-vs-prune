# Offline rebuttal audit

The 70-page Qwen3-VL-4B tail shows a measured p95 advantage for adaptive PixelPrune. Removing its logged selector cost also moves the entire pointwise interval for the mean below zero. These comparisons share a nominal 50% budget and have different realized token counts.

| 70-page PixelPrune minus resize | Mean Δ ms [95% CI] | p95 Δ ms [95% CI] |
| --- | --- | --- |
| Measured | -86.27 [-292.76, 106.50] | -1,879.60 [-2,187.32, -1,084.96] |
| Zero-overhead counterfactual | -744.57 [-1,039.47, -474.78] | -3,224.95 [-3,506.72, -2,209.16] |

On the original 48 pages, lowering the resize budget to 25% gives a separate measured operating point. The additional 22 pages have only the 50% run.

| Qwen3-VL-4B, same 48 pages | Mean score | Mean ms | Median ms | p95 ms | Mean retained % |
| --- | --- | --- | --- | --- | --- |
| `naive_resize_adapt_50` | 0.92293 | 1,965.96 | 1,095.31 | 5,312.08 | 50.32 |
| `pixelprune_adapt_50` | 0.94097 | 1,854.35 | 1,514.66 | 3,442.44 | 35.26 |
| `naive_resize_adapt_25` | 0.93687 | 882.44 | 544.92 | 2,274.98 | 25.28 |

Among the six same-K score interactions, only the InternVL3 PreViT contrast passes the archived 75-contrast Holm correction. The conclusion persists under the ten-annotator leave-one-out score.

### Adaptive PixelPrune at the 50% budget

| Cohort | n | Measured mean ms | Selector mean ms | Selector-free mean ms | Measured Δ to resize ms [95% CI] | Selector-free Δ to resize ms [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| Official OCRBench · Qwen3-VL-4B | 1000 | 272.00 | 70.27 | 201.72 | 31.48 [13.65, 48.11] | -38.79 [-65.08, -15.69] |
| Panel · Qwen3-VL-4B | 160 | 831.25 | 296.16 | 535.08 | 32.46 [-52.42, 109.74] | -263.70 [-382.80, -158.11] |
| Panel · InternVL3-8B | 160 | 794.15 | 214.59 | 579.56 | 218.75 [186.30, 249.99] | 4.15 [-26.02, 33.81] |
| Panel · Qwen3-VL-8B | 160 | 1,057.76 | 289.18 | 768.58 | -154.61 [-310.64, -13.22] | -443.80 [-632.77, -274.65] |

After removing the recorded selector cost, the two Qwen panel means favor PixelPrune at 50%. On InternVL3 the interval for its mean difference still spans zero. The arm-by-arm tables cover the 35% and 25% budgets as well. [All latency tables](#selector-counterfactuals)

## Timing and bootstrap definitions

Panel pages follow frozen manifest order and are resampled within five task/resolution strata in first-appearance order. The pooled tail preserves 48 panel and 22 extra pages. P1 samples 930 sorted RGB-hash clusters with the paper’s SHA-256-derived image stream. All prompts on each sampled image travel together, and each replicate uses its own prompt count.

Pointwise 95% percentile intervals use NumPy linear quantiles at 0.025 and 0.975 over 10,000 paired replicates, with paper seed 42 and NumPy PCG64. The companion JSON gives full precision.

| Field | Measured interval |
| --- | --- |
| `e2e_ttft_ms` | Synchronized host perf_counter from a decoded PIL image through the first synchronized greedy token. Image loading/decoding and continuation generation are outside. |
| `preprocess_ms` | Same host start to the synchronized prepared boundary. Includes policy/grid planning, resize/tiling, processor, transfers, any input selection and setup. |
| `resize_ms` | Host subinterval of preparation. Qwen logs the explicit PIL resize or timed native processor resize calls. InternVL sums native processor resizes, which can also be inside tile construction. |
| `input_selector_ms` | PixelPrune ext_ms is a synchronized host interval after preparing the input batch, inside preparation. Includes input conversion, official CPU mask, restoration, mask hashing, transfer/hook setup and final synchronization where applicable. Zero on native bypass. |
| `selector_ms` | input_selector_ms plus the SelectionTimer intervals for Selection.choose/post_indices inside the model vision phase. The archive used CUDA events for that observer. Calls on a no-op path can have positive elapsed time. |
| `vit_ms` | CUDA vision_start to vision_end. Native hooks span the vision tower through its output/projector. Manual paths enclose pruned_features or native_features and any timed in-model selection. |
| `llm_prefill_ms` | CUDA llm_start to first, including the first greedy-token argmax. Inter-phase prompt compaction and setup can lie outside this interval. |
| `model_ttft_ms` | CUDA start to first within run_prepared. Contains the ViT and LLM phase timers plus inter-phase work. |
| `model_wall_to_first_ms` | Synchronized host duration from prepared to the first-token callback. With preprocess_ms it partitions e2e_ttft_ms at the same host timestamp. |

`e2e_no_selector_ms = e2e_ttft_ms − selector_ms`. Input selection is inside preparation. The remaining observer interval, `selector_ms − input_selector_ms`, lies inside ViT. The intervals run at different times. Full and resize have zero selector work. Qwen PixelPrune uses the input interval. InternVL PixelPrune also records a timed no-op in the all-kept tile path on 62 zero-threshold pages (maximum observer interval 0.048032 ms). ClearExit, PreViT and GeoPrune use the in-model observer.

The frozen-work counterfactual removes the logged selector interval exactly once. It credits the entire in-model CUDA-event duration as recoverable host time, holds masks, K, layout and other work fixed, and retains the cost of untimed gathers and setup. The resulting lower bound describes that counterfactual. Only the original end-to-end times were measured.

The unadjusted phase sum is preparation + ViT + LLM. For the comparable sum, remove the input selector from preparation and the observer from ViT before adding LLM. The table counts successful arm observations. Some Qwen4 OCRBench observations also occur in the panel. The combined row counts their appearances in each source.

| Archive scope | Successful rows | Min selector-free ms | Below unadjusted sum | Min gap to unadjusted ms | Below adjusted sum | Min gap to adjusted ms | Both selector intervals > 0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p1/ocrbench | 9000 | 94.553 | 2774 | -1,546.412 | 0 | 1.804 | 0 |
| p2/matrix | 3200 | 94.418 | 1480 | -1,562.732 | 0 | 1.811 | 0 |
| p3/matrix | 3200 | 90.156 | 2052 | -368.199 | 0 | 0.898 | 62 |
| p4/matrix | 3191 | 110.149 | 1465 | -1,529.958 | 0 | 1.859 | 0 |
| p2/tail_extra | 132 | 413.093 | 72 | -1,533.737 | 0 | 3.543 | 0 |
| all_successful_arm_rows | 18723 | 90.156 | 7843 | -1,562.732 | 0 | 0.898 | 62 |

The synchronized host partition and the CUDA phase containment passed on each successful observation. [Request clocks](../../exp_v2/shield_methods.py) · [Model clocks](../../exp_v2/adapters.py) · [Observer](../../exp_v2/scorers.py) · [Request scheduling](../../exp_v2/shield_suite.py) · [Resampling](../../exp_v2/build_paper_stats.py)

Across the 70 pages the wrapper restored 0 groups. PixelPrune retained 28.88% of pooled tokens and resize retained 50.26%. The measured score difference was 0.64 [-2.12, 4.30] pp. The archived 15-test Holm p for the measured p95 difference was 0.03360.

## Original 48 large DocVQA pages across budgets

Eligibility uses Qwen4 native N > 4,096. IDs, image hashes, questions and references match across the three models. ClearExit uses the archived matched arms at the adaptive scaler’s realized K. P1 uses the name `clearexit_L5_adapt_50` and the p2 matrix uses `clearexit_L5_matched_*`. Mean retention averages each page’s K/N.

### Qwen3-VL-4B · p2

Native N spans 4,104–16,280 on these pages. 48/48 exceed 4,096 in this model’s own processor. Arm means and quantiles use successful requests. Score differences are in percentage points (pp).

| Arm | Scored / scheduled | Mean score | Mean TTFT ms | Median ms | p95 ms | Mean K | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 48/48 | 0.921625 | 5,030.554 | 2,565.100 | 14,464.228 | 7,538.792 | 1.000000 |
| `naive_resize_adapt_50` | 48/48 | 0.922927 | 1,965.960 | 1,095.313 | 5,312.078 | 3,789.146 | 0.503179 |
| `naive_resize_adapt_35` | 48/48 | 0.909630 | 1,277.130 | 742.156 | 3,351.654 | 2,650.604 | 0.351921 |
| `naive_resize_adapt_25` | 48/48 | 0.936872 | 882.437 | 544.918 | 2,274.980 | 1,902.542 | 0.252787 |
| `pixelprune_adapt_50` | 48/48 | 0.940970 | 1,854.348 | 1,514.662 | 3,442.439 | 2,169.396 | 0.352569 |
| `pixelprune_adapt_35` | 48/48 | 0.837498 | 1,703.155 | 1,367.281 | 3,374.592 | 1,806.708 | 0.281089 |
| `pixelprune_adapt_25` | 48/48 | 0.690507 | 1,579.264 | 1,101.240 | 3,342.187 | 1,442.188 | 0.217261 |
| `clearexit_L5_matched_50` | 48/48 | 0.921625 | 2,578.716 | 1,364.862 | 7,285.435 | 3,789.146 | 0.503179 |
| `clearexit_L5_matched_35` | 48/48 | 0.882259 | 2,027.487 | 1,083.530 | 5,759.909 | 2,650.604 | 0.351921 |
| `clearexit_L5_matched_25` | 48/48 | 0.864668 | 1,718.097 | 911.198 | 4,925.392 | 1,902.542 | 0.252787 |

| Cross-budget contrast on all 48 | Δ score pp [95% CI] | Δ mean E2E ms [95% CI] | Δ median ms [95% CI] | Δ p95 ms [95% CI] |
| --- | --- | --- | --- | --- |
| `naive_resize_adapt_25` − `naive_resize_adapt_50` | 1.39 [-1.35, 6.12] | -1,083.52 [-1,370.73, -829.78] | -550.39 [-854.21, -453.82] | -3,037.10 [-3,082.89, -2,954.72] |
| `naive_resize_adapt_25` − `pixelprune_adapt_50` | -0.41 [-6.51, 5.92] | -971.91 [-1,130.55, -828.93] | -969.74 [-1,221.26, -754.33] | -1,167.46 [-2,580.75, -872.79] |

### InternVL3-8B · p3

Native N spans 1,792–3,328 on these pages. 0/48 exceed 4,096 in this model’s own processor. Arm means and quantiles use successful requests. Score differences are in percentage points (pp).

| Arm | Scored / scheduled | Mean score | Mean TTFT ms | Median ms | p95 ms | Mean K | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 48/48 | 0.911725 | 1,270.230 | 1,366.036 | 1,674.950 | 2,933.333 | 1.000000 |
| `internvl_resize_adapt_50` | 48/48 | 0.873383 | 700.026 | 723.692 | 1,038.822 | 1,536.000 | 0.523012 |
| `internvl_resize_adapt_35` | 48/48 | 0.773983 | 486.829 | 473.528 | 839.431 | 949.333 | 0.324752 |
| `internvl_resize_adapt_25` | 48/48 | 0.723996 | 443.519 | 373.853 | 838.748 | 832.000 | 0.268583 |
| `pixelprune_tile_adapt_50` | 48/48 | 0.900937 | 947.608 | 940.695 | 1,302.639 | 1,311.312 | 0.457096 |
| `pixelprune_tile_adapt_35` | 48/48 | 0.859199 | 867.550 | 882.321 | 1,119.878 | 1,052.208 | 0.365589 |
| `pixelprune_tile_adapt_25` | 48/48 | 0.781320 | 804.233 | 822.438 | 1,101.829 | 846.188 | 0.290735 |
| `clearexit_matched_50` | 48/48 | 0.831676 | 777.782 | 811.830 | 1,121.528 | 1,536.000 | 0.523012 |
| `clearexit_matched_35` | 48/48 | 0.679561 | 595.744 | 588.432 | 946.300 | 949.333 | 0.324752 |
| `clearexit_matched_25` | 48/48 | 0.620533 | 558.498 | 494.504 | 951.132 | 832.000 | 0.268583 |

| Cross-budget contrast on all 48 | Δ score pp [95% CI] | Δ mean E2E ms [95% CI] | Δ median ms [95% CI] | Δ p95 ms [95% CI] |
| --- | --- | --- | --- | --- |
| `internvl_resize_adapt_25` − `internvl_resize_adapt_50` | -14.94 [-24.85, -5.76] | -256.51 [-286.71, -224.88] | -349.84 [-364.46, -191.90] | -200.07 [-365.30, -179.55] |
| `internvl_resize_adapt_25` − `pixelprune_tile_adapt_50` | -17.69 [-29.32, -6.50] | -504.09 [-567.78, -443.65] | -566.84 [-644.79, -391.56] | -463.89 [-707.08, -343.24] |

### Qwen3-VL-8B · p4

Native N spans 4,104–16,280 on these pages. 48/48 exceed 4,096 in this model’s own processor. Arm means and quantiles use successful requests. Score differences are in percentage points (pp).

| Arm | Scored / scheduled | Mean score | Mean TTFT ms | Median ms | p95 ms | Mean K | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 39/48 | 0.941572 | 4,321.253 | 3,152.394 | 8,398.769 | 5,530.564 | 1.000000 |
| `naive_resize_adapt_50` | 48/48 | 0.982033 | 2,934.811 | 1,711.976 | 7,655.503 | 3,789.146 | 0.503179 |
| `naive_resize_adapt_35` | 48/48 | 0.960975 | 1,890.209 | 1,161.192 | 4,794.004 | 2,650.604 | 0.351921 |
| `naive_resize_adapt_25` | 48/48 | 0.969384 | 1,302.067 | 807.404 | 3,267.407 | 1,902.542 | 0.252787 |
| `pixelprune_adapt_50` | 48/48 | 0.951225 | 2,274.642 | 2,019.531 | 3,921.153 | 2,169.396 | 0.352569 |
| `pixelprune_adapt_35` | 48/48 | 0.874142 | 2,049.136 | 1,814.506 | 3,828.973 | 1,806.708 | 0.281089 |
| `pixelprune_adapt_25` | 48/48 | 0.691301 | 1,842.877 | 1,439.140 | 3,674.291 | 1,442.188 | 0.217261 |
| `clearexit_L8_matched_50` | 48/48 | 0.953830 | 4,027.023 | 2,171.656 | 11,245.149 | 3,789.146 | 0.503179 |
| `clearexit_L8_matched_35` | 48/48 | 0.920356 | 3,241.759 | 1,740.506 | 9,049.455 | 2,650.604 | 0.351921 |
| `clearexit_L8_matched_25` | 48/48 | 0.880094 | 2,779.481 | 1,471.987 | 7,916.235 | 1,902.542 | 0.252787 |

| Cross-budget contrast on all 48 | Δ score pp [95% CI] | Δ mean E2E ms [95% CI] | Δ median ms [95% CI] | Δ p95 ms [95% CI] |
| --- | --- | --- | --- | --- |
| `naive_resize_adapt_25` − `naive_resize_adapt_50` | -1.26 [-6.25, 2.28] | -1,632.74 [-2,039.62, -1,272.98] | -904.57 [-1,294.88, -753.09] | -4,388.10 [-4,437.90, -4,321.36] |
| `naive_resize_adapt_25` − `pixelprune_adapt_50` | 1.82 [-0.70, 6.28] | -972.58 [-1,203.89, -746.93] | -1,212.13 [-1,519.00, -861.31] | -653.75 [-2,578.50, -179.04] |

## Floor activation and distinct grids · Qwen3-VL-8B

Each cell is **nominally below floor / native bypass**. The first count uses integer floor(b × N) < F. The second counts N ≤ F and is included in the first. DocVQA/ChartQA/OCRBench/TextVQA have 80/24/32/24 pages. The planner uses ceil(b × N). Both predicates give the same classifications on this panel.

| Budget % | F | DocVQA | ChartQA | OCRBench | TextVQA | All | Pixel actual raw K < F, N > F |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 64 | 0 / 0 | 4 / 0 | 19 / 0 | 0 / 0 | 23 / 0 | 45 |
| 25 | 96 | 1 / 0 | 4 / 1 | 20 / 15 | 0 / 0 | 25 / 16 | 51 |
| 25 | 128 | 1 / 0 | 21 / 2 | 22 / 15 | 0 / 0 | 44 / 17 | 58 |
| 25 | 256 | 3 / 0 | 24 / 4 | 26 / 20 | 22 / 0 | 75 / 24 | 72 |
| 35 | 64 | 0 / 0 | 4 / 0 | 16 / 0 | 0 / 0 | 20 / 0 | 21 |
| 35 | 96 | 0 / 0 | 4 / 1 | 20 / 15 | 0 / 0 | 24 / 16 | 15 |
| 35 | 128 | 1 / 0 | 4 / 2 | 20 / 15 | 0 / 0 | 25 / 17 | 36 |
| 35 | 256 | 1 / 0 | 23 / 4 | 23 / 20 | 12 / 0 | 59 / 24 | 50 |
| 50 | 64 | 0 / 0 | 2 / 0 | 15 / 0 | 0 / 0 | 17 / 0 | 11 |
| 50 | 96 | 0 / 0 | 4 / 1 | 16 / 15 | 0 / 0 | 20 / 16 | 2 |
| 50 | 128 | 0 / 0 | 4 / 2 | 19 / 15 | 0 / 0 | 23 / 17 | 11 |
| 50 | 256 | 1 / 0 | 21 / 4 | 22 / 20 | 0 / 0 | 44 / 24 | 29 |

The last column uses the recorded threshold-mask size. A nominal budget crossing and an actual PixelPrune restoration answer different questions. PixelPrune bypasses small pages and otherwise restores groups without reshaping the native raster. Its rectangular grid stays fixed on each page while mask membership and K can change.

The following reconstruction connects the observed unsnapped F=0 plain resize with the observed snapped F=256 adaptive resize. F=64/96/128 use the same snapping as F=256. The last column counts ordered pairs of (resize height/width, PixelPrune native height/width).

| Budget % | F | Distinct resize grids | Distinct PixelPrune grids | Distinct PixelPrune K | Distinct grid pairs |
| --- | --- | --- | --- | --- | --- |
| 25 | 0 | 73 | 87 | 137 | 87 |
| 25 | 64 | 64 | 87 | 108 | 87 |
| 25 | 96 | 73 | 87 | 97 | 87 |
| 25 | 128 | 72 | 87 | 92 | 87 |
| 25 | 256 | 71 | 87 | 76 | 87 |
| 25 | union | 129 | 87 | 144 | 187 |
| 35 | 0 | 78 | 87 | 144 | 87 |
| 35 | 64 | 70 | 87 | 130 | 87 |
| 35 | 96 | 77 | 87 | 125 | 87 |
| 35 | 128 | 76 | 87 | 112 | 87 |
| 35 | 256 | 76 | 87 | 99 | 87 |
| 35 | union | 145 | 87 | 155 | 184 |
| 50 | 0 | 78 | 87 | 148 | 87 |
| 50 | 64 | 76 | 87 | 140 | 87 |
| 50 | 96 | 82 | 87 | 141 | 87 |
| 50 | 128 | 81 | 87 | 133 | 87 |
| 50 | 256 | 83 | 87 | 118 | 87 |
| 50 | union | 133 | 87 | 158 | 166 |
| all | union | 328 | 87 | 384 | 436 |

Holding snapping fixed across all five floors isolates how the floor changes geometry. Each entry below counts the union of distinct resize shapes. All three sweeps use the same raw threshold masks.

| Resize snapping convention | 25% | 35% | 50% | Across all budgets |
| --- | --- | --- | --- | --- |
| Snap at positive F | 129 | 145 | 133 | 328 |
| Always snap | 97 | 98 | 98 | 214 |
| Never snap | 106 | 112 | 105 | 249 |

Intermediate-floor grid counts are deterministic planner reconstructions. The archive supplies score and timing observations at the two deployed endpoints. [Grid rounding](../../exp_v2/litmus_suite.py) · [Budget targeting and mask restoration](../../exp_v2/shield_methods.py)

## Paired interaction power · panel of 160

The interaction is (method − adaptive resize) at 25% minus the same gap at 50%. Each term uses the same page and its method matches resize K at that budget. SD is the sample SD of the 160 within-page interactions. Two-sided 80%-power MDE uses (z₁₋α/₂ + z₀.₈) × SD / √160. This normal approximation uses the observed dispersion. The corrected columns use the most stringent step of each Holm family.

| Model | Method | Interaction pp [95% CI] | Paired SD pp | MDE .05 pp | MDE .05/6 pp | MDE .05/75 pp | Raw p | Archived Holm 75 | Exploratory Holm 6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | ClearExit | -8.38 [-14.13, -2.97] | 36.24 | 8.03 | 9.97 | 12.16 | 0.003600 | 0.179982 | 0.014399 |
| Qwen3-VL-4B | PreViT | -8.90 [-14.32, -3.68] | 34.94 | 7.74 | 9.61 | 11.73 | 0.001300 | 0.072793 | 0.006499 |
| InternVL3-8B | ClearExit | -9.69 [-16.81, -2.54] | 46.66 | 10.33 | 12.84 | 15.66 | 0.008199 | 0.360764 | 0.024598 |
| InternVL3-8B | PreViT | -13.45 [-20.81, -6.20] | 48.80 | 10.81 | 13.43 | 16.38 | 0.000400 | 0.025597 | 0.002400 |
| Qwen3-VL-8B | ClearExit | -5.52 [-11.07, -0.52] | 34.62 | 7.67 | 9.52 | 11.62 | 0.040796 | 1.000000 | 0.057594 |
| Qwen3-VL-8B | PreViT | -6.48 [-12.28, -0.75] | 37.13 | 8.22 | 10.21 | 12.46 | 0.028797 | 1.000000 | 0.057594 |

The full 75-test family includes five contrast types, three budget levels and their changes relative to 50% at each model. All 75 recomputed score estimates, intervals, raw p-values and adjusted p-values agree with the archived tables. The focused six-test Holm adjustment is an **exploratory sensitivity analysis**.

## TextVQA scoring sensitivity

With frozen predictions and the same answer normalization, ten-fold leave-one-annotator-out scoring changed **311/1440** TextVQA arm–page scores. At one, two and three matching answers, the harness awards ⅓, ⅔ and 1. The ten-fold scores are 0.3, 0.6 and 0.9. The panel weights are 50% DocVQA, 15% ChartQA, 20% OCRBench and 15% TextVQA for every complete 160-page comparison.

| Model | Method | Frozen Δ pp | LOO Δ pp [95% CI] | LOO raw p | LOO Holm 75 | LOO exploratory Holm 6 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | ClearExit | -8.38 | -8.28 [-13.86, -2.97] | 0.003500 | 0.174983 | 0.013999 |
| Qwen3-VL-4B | PreViT | -8.90 | -8.81 [-14.18, -3.60] | 0.001200 | 0.067193 | 0.005999 |
| InternVL3-8B | ClearExit | -9.69 | -9.75 [-16.85, -2.65] | 0.007299 | 0.321168 | 0.021898 |
| InternVL3-8B | PreViT | -13.45 | -13.45 [-20.79, -6.24] | 0.000300 | 0.019498 | 0.001800 |
| Qwen3-VL-8B | ClearExit | -5.52 | -5.48 [-11.02, -0.47] | 0.041996 | 1.000000 | 0.061194 |
| Qwen3-VL-8B | PreViT | -6.48 | -6.34 [-12.03, -0.66] | 0.030597 | 1.000000 | 0.061194 |

The leave-one-out adjustment uses all 75 newly computed p-values. The six-test sensitivity uses its own six newly computed p-values. The arm-level table keeps each metric’s successful-page denominator.

| Model | Arm | Panel n | Frozen panel score | LOO panel score | Frozen TextVQA mean | LOO TextVQA mean | Changed / 24 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | `full` | 160 | 0.87718 | 0.87427 | 0.90278 | 0.88333 | 6 |
| Qwen3-VL-4B | `pixelprune_tau0` | 160 | 0.88799 | 0.88507 | 0.90278 | 0.88333 | 6 |
| Qwen3-VL-4B | `naive_resize_adapt_50` | 160 | 0.86507 | 0.86299 | 0.76389 | 0.75000 | 6 |
| Qwen3-VL-4B | `naive_resize_50` | 160 | 0.84972 | 0.84722 | 0.79167 | 0.77500 | 6 |
| Qwen3-VL-4B | `pixelprune_adapt_50` | 160 | 0.86924 | 0.86632 | 0.77778 | 0.75833 | 6 |
| Qwen3-VL-4B | `pixelprune_tau_50` | 160 | 0.85049 | 0.84757 | 0.77778 | 0.75833 | 6 |
| Qwen3-VL-4B | `clearexit_L5_matched_50` | 160 | 0.88135 | 0.87864 | 0.88889 | 0.87083 | 5 |
| Qwen3-VL-4B | `previt_grad_matched_50` | 160 | 0.87395 | 0.87083 | 0.87500 | 0.85417 | 7 |
| Qwen3-VL-4B | `naive_resize_adapt_35` | 160 | 0.87567 | 0.87317 | 0.87500 | 0.85833 | 6 |
| Qwen3-VL-4B | `naive_resize_35` | 160 | 0.82775 | 0.82504 | 0.80556 | 0.78750 | 7 |
| Qwen3-VL-4B | `pixelprune_adapt_35` | 160 | 0.77793 | 0.77584 | 0.63889 | 0.62500 | 4 |
| Qwen3-VL-4B | `pixelprune_tau_35` | 160 | 0.68775 | 0.68566 | 0.59722 | 0.58333 | 4 |
| Qwen3-VL-4B | `clearexit_L5_matched_35` | 160 | 0.84037 | 0.83766 | 0.84722 | 0.82917 | 5 |
| Qwen3-VL-4B | `previt_grad_matched_35` | 160 | 0.85963 | 0.85692 | 0.88889 | 0.87083 | 5 |
| Qwen3-VL-4B | `naive_resize_adapt_25` | 160 | 0.89009 | 0.88759 | 0.83333 | 0.81667 | 6 |
| Qwen3-VL-4B | `naive_resize_25` | 160 | 0.81717 | 0.81571 | 0.76389 | 0.75417 | 3 |
| Qwen3-VL-4B | `pixelprune_adapt_25` | 160 | 0.60983 | 0.60795 | 0.37500 | 0.36250 | 3 |
| Qwen3-VL-4B | `pixelprune_tau_25` | 160 | 0.49837 | 0.49712 | 0.37500 | 0.36667 | 2 |
| Qwen3-VL-4B | `clearexit_L5_matched_25` | 160 | 0.82257 | 0.82049 | 0.76389 | 0.75000 | 4 |
| Qwen3-VL-4B | `previt_grad_matched_25` | 160 | 0.81002 | 0.80731 | 0.84722 | 0.82917 | 5 |
| InternVL3-8B | `full` | 160 | 0.88185 | 0.87914 | 0.93056 | 0.91250 | 5 |
| InternVL3-8B | `pixelprune_tile_tau0` | 160 | 0.86971 | 0.86700 | 0.88889 | 0.87083 | 5 |
| InternVL3-8B | `internvl_resize_adapt_50` | 160 | 0.85993 | 0.85701 | 0.86111 | 0.84167 | 6 |
| InternVL3-8B | `internvl_resize_50` | 160 | 0.85993 | 0.85701 | 0.86111 | 0.84167 | 6 |
| InternVL3-8B | `pixelprune_tile_adapt_50` | 160 | 0.84528 | 0.84216 | 0.83333 | 0.81250 | 6 |
| InternVL3-8B | `pixelprune_tile_tau_50` | 160 | 0.83903 | 0.83591 | 0.83333 | 0.81250 | 6 |
| InternVL3-8B | `clearexit_matched_50` | 160 | 0.83518 | 0.83289 | 0.77778 | 0.76250 | 5 |
| InternVL3-8B | `previt_grad_matched_50` | 160 | 0.77074 | 0.76782 | 0.73611 | 0.71667 | 6 |
| InternVL3-8B | `internvl_resize_adapt_35` | 160 | 0.80699 | 0.80469 | 0.86111 | 0.84583 | 5 |
| InternVL3-8B | `internvl_resize_35` | 160 | 0.80699 | 0.80469 | 0.86111 | 0.84583 | 5 |
| InternVL3-8B | `pixelprune_tile_adapt_35` | 160 | 0.77260 | 0.76948 | 0.62500 | 0.60417 | 6 |
| InternVL3-8B | `pixelprune_tile_tau_35` | 160 | 0.76010 | 0.75698 | 0.58333 | 0.56250 | 6 |
| InternVL3-8B | `clearexit_matched_35` | 160 | 0.70859 | 0.70651 | 0.68056 | 0.66667 | 6 |
| InternVL3-8B | `previt_grad_matched_35` | 160 | 0.62737 | 0.62528 | 0.63889 | 0.62500 | 4 |
| InternVL3-8B | `internvl_resize_adapt_25` | 160 | 0.76044 | 0.75815 | 0.81944 | 0.80417 | 5 |
| InternVL3-8B | `internvl_resize_25` | 160 | 0.76044 | 0.75815 | 0.81944 | 0.80417 | 5 |
| InternVL3-8B | `pixelprune_tile_adapt_25` | 160 | 0.61315 | 0.61190 | 0.41667 | 0.40833 | 2 |
| InternVL3-8B | `pixelprune_tile_tau_25` | 160 | 0.60273 | 0.60148 | 0.41667 | 0.40833 | 2 |
| InternVL3-8B | `clearexit_matched_25` | 160 | 0.63880 | 0.63651 | 0.61111 | 0.59583 | 7 |
| InternVL3-8B | `previt_grad_matched_25` | 160 | 0.53674 | 0.53445 | 0.65278 | 0.63750 | 4 |
| Qwen3-VL-8B | `full` | 151 | 0.90618 | 0.90264 | 0.93056 | 0.90833 | 6 |
| Qwen3-VL-8B | `pixelprune_tau0` | 160 | 0.89833 | 0.89499 | 0.93056 | 0.90833 | 6 |
| Qwen3-VL-8B | `naive_resize_adapt_50` | 160 | 0.89260 | 0.89010 | 0.83333 | 0.81667 | 6 |
| Qwen3-VL-8B | `naive_resize_50` | 160 | 0.88791 | 0.88437 | 0.90278 | 0.87917 | 7 |
| Qwen3-VL-8B | `pixelprune_adapt_50` | 160 | 0.89794 | 0.89523 | 0.80556 | 0.78750 | 6 |
| Qwen3-VL-8B | `pixelprune_tau_50` | 160 | 0.88544 | 0.88273 | 0.80556 | 0.78750 | 6 |
| Qwen3-VL-8B | `clearexit_L8_matched_50` | 160 | 0.91591 | 0.91320 | 0.93056 | 0.91250 | 5 |
| Qwen3-VL-8B | `previt_grad_matched_50` | 160 | 0.90406 | 0.90093 | 0.91667 | 0.89583 | 5 |
| Qwen3-VL-8B | `naive_resize_adapt_35` | 160 | 0.88836 | 0.88482 | 0.86111 | 0.83750 | 7 |
| Qwen3-VL-8B | `naive_resize_35` | 160 | 0.86693 | 0.86443 | 0.83333 | 0.81667 | 6 |
| Qwen3-VL-8B | `pixelprune_adapt_35` | 160 | 0.80042 | 0.79876 | 0.61111 | 0.60000 | 3 |
| Qwen3-VL-8B | `pixelprune_tau_35` | 160 | 0.73614 | 0.73385 | 0.61111 | 0.59583 | 4 |
| Qwen3-VL-8B | `clearexit_L8_matched_35` | 160 | 0.89128 | 0.88816 | 0.91667 | 0.89583 | 6 |
| Qwen3-VL-8B | `previt_grad_matched_35` | 160 | 0.88034 | 0.87763 | 0.88889 | 0.87083 | 5 |
| Qwen3-VL-8B | `naive_resize_adapt_25` | 160 | 0.89603 | 0.89249 | 0.86111 | 0.83750 | 7 |
| Qwen3-VL-8B | `naive_resize_25` | 160 | 0.82312 | 0.82062 | 0.75000 | 0.73333 | 6 |
| Qwen3-VL-8B | `pixelprune_adapt_25` | 160 | 0.66547 | 0.66359 | 0.45833 | 0.44583 | 3 |
| Qwen3-VL-8B | `pixelprune_tau_25` | 160 | 0.50245 | 0.50120 | 0.37500 | 0.36667 | 2 |
| Qwen3-VL-8B | `clearexit_L8_matched_25` | 160 | 0.86410 | 0.86076 | 0.88889 | 0.86667 | 6 |
| Qwen3-VL-8B | `previt_grad_matched_25` | 160 | 0.84264 | 0.83994 | 0.84722 | 0.82917 | 5 |

[Harness scoring](../../exp_v2/datasets_eval.py) · [Bundled ten-fold rule](../../third_party/PixelPrune/eval/vlmeval/dataset/utils/vqa_eval.py)

## Offline bypass-only OCRBench

The policy routes 578 prompts with N ≤ 256 to their measured full requests. It uses the raw arm on the other 422. The reconstructed mean combines the selected request-wall measurements and omits any extra dispatch cost.

| Arm or policy | Correct / 1,000 | Correct on small / 578 | Correct on larger / 422 | Mean E2E ms [95% CI] |
| --- | --- | --- | --- | --- |
| `full` | 839 | 473 | 366 | 474.57 [368.23, 595.26] |
| `pixelprune_tau_50` | 785 | 430 | 355 | 276.76 [242.65, 315.24] |
| `pixelprune_adapt_50` | 830 | 473 | 357 | 272.00 [237.68, 310.54] |
| `naive_resize_50` | 789 | 442 | 347 | 238.47 [199.89, 282.17] |
| `naive_resize_adapt_50` | 827 | 473 | 354 | 240.51 [201.83, 284.25] |
| `pixelprune_bypass_only` | 828 | 473 | 355 | 271.47 [237.31, 309.99] |
| `resize_bypass_only` | 820 | 473 | 347 | 238.90 [200.33, 282.59] |

| Policy minus reference | Wins | Losses | Ties | Δ score pp [95% CI] | Δ mean E2E ms [95% CI] |
| --- | --- | --- | --- | --- | --- |
| `pixelprune_bypass_only` − `pixelprune_tau_50` | 50 | 7 | 943 | 4.30 [2.89, 5.81] | -5.29 [-5.69, -4.89] |
| `pixelprune_bypass_only` − `pixelprune_adapt_50` | 2 | 4 | 994 | -0.20 [-0.70, 0.30] | -0.53 [-0.93, -0.14] |
| `pixelprune_bypass_only` − `full` | 8 | 19 | 973 | -1.10 [-2.23, 0.10] | -203.10 [-290.27, -126.58] |
| `resize_bypass_only` − `naive_resize_50` | 46 | 15 | 939 | 3.10 [1.66, 4.62] | 0.43 [0.31, 0.55] |
| `resize_bypass_only` − `naive_resize_adapt_50` | 5 | 12 | 983 | -0.70 [-1.59, 0.10] | -1.61 [-2.01, -1.23] |
| `resize_bypass_only` − `full` | 11 | 30 | 959 | -1.90 [-3.24, -0.62] | -235.66 [-312.64, -167.81] |
| `pixelprune_bypass_only` − `resize_bypass_only` | 27 | 19 | 954 | 0.80 [-0.62, 2.34] | 32.56 [14.66, 49.14] |

## Qwen3-VL-8B completion and failure-conditioned scores

Full returned a first token on 151/160 pages. All nine failures were large DocVQA pages. Each of the 19 compressed arms completed 160/160. The 160-page score below assigns zero for each failure. Giving each failed request infinite time to first token makes the full arm’s unconditional p95 infinite. Every finite full-arm latency here uses its 151 successes.

| Arm | Completed | Score on 160 | Δ vs full on 160 pp [95% CI] | Score on full’s 9 OOM | Score on common 151 | Mean E2E on 151 ms | Paired Δ score on 151 pp [95% CI] | Paired Δ mean E2E on 151 ms [95% CI] | 151 score Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 151/160 | 0.85520 | 0.00 [0.00, 0.00] | failed | 0.90618 | 1,807.24 | reference | reference | — |
| `pixelprune_tau0` | 160/160 | 0.89833 | 4.31 [1.12, 8.00] | 0.77778 | 0.90551 | 1,297.60 | -0.07 [-2.05, 1.92] | -509.64 [-696.32, -344.47] | 1.00000 |
| `naive_resize_adapt_50` | 160/160 | 0.89260 | 3.74 [-0.48, 8.06] | 1.00000 | 0.88619 | 829.54 | -2.00 [-5.21, 0.96] | -977.70 [-1,088.20, -875.44] | 1.00000 |
| `naive_resize_50` | 160/160 | 0.88791 | 3.27 [-1.08, 7.61] | 1.00000 | 0.88123 | 817.15 | -2.49 [-5.67, 0.44] | -990.09 [-1,100.54, -887.62] | 1.00000 |
| `pixelprune_adapt_50` | 160/160 | 0.89794 | 4.27 [0.15, 8.54] | 1.00000 | 0.89185 | 895.42 | -1.43 [-4.40, 1.28] | -911.83 [-1,057.01, -777.12] | 1.00000 |
| `pixelprune_tau_50` | 160/160 | 0.88544 | 3.02 [-1.46, 7.67] | 1.00000 | 0.87861 | 887.28 | -2.76 [-6.31, 0.42] | -919.96 [-1,065.85, -785.39] | 1.00000 |
| `clearexit_L8_matched_50` | 160/160 | 0.91591 | 6.07 [2.84, 9.82] | 1.00000 | 0.91089 | 1,037.04 | 0.47 [-0.49, 1.99] | -770.20 [-854.82, -691.69] | 1.00000 |
| `previt_grad_matched_50` | 160/160 | 0.90406 | 4.89 [1.28, 8.75] | 0.88889 | 0.90496 | 835.62 | -0.12 [-2.32, 1.99] | -971.62 [-1,080.74, -870.52] | 1.00000 |
| `naive_resize_adapt_35` | 160/160 | 0.88836 | 3.32 [-0.76, 7.48] | 1.00000 | 0.88171 | 576.90 | -2.45 [-5.38, 0.01] | -1,230.34 [-1,364.89, -1,105.61] | 0.81282 |
| `naive_resize_35` | 160/160 | 0.86693 | 1.17 [-3.57, 5.83] | 0.88889 | 0.86562 | 559.63 | -4.06 [-8.01, -0.46] | -1,247.61 [-1,382.49, -1,122.85] | 0.47315 |
| `pixelprune_adapt_35` | 160/160 | 0.80042 | -5.48 [-11.50, 0.36] | 1.00000 | 0.78853 | 775.67 | -11.76 [-17.09, -6.99] | -1,031.57 [-1,172.70, -902.00] | 0.00190 |
| `pixelprune_tau_35` | 160/160 | 0.73614 | -11.91 [-18.81, -5.16] | 1.00000 | 0.72041 | 760.42 | -18.58 [-24.86, -12.51] | -1,046.83 [-1,187.83, -918.43] | 0.00190 |
| `clearexit_L8_matched_35` | 160/160 | 0.89128 | 3.61 [-0.75, 8.12] | 1.00000 | 0.88480 | 842.35 | -2.14 [-5.32, 0.81] | -964.90 [-1,068.52, -868.86] | 1.00000 |
| `previt_grad_matched_35` | 160/160 | 0.88034 | 2.51 [-1.97, 7.01] | 0.88889 | 0.87983 | 593.88 | -2.63 [-6.18, 0.52] | -1,213.36 [-1,346.35, -1,090.16] | 1.00000 |
| `naive_resize_adapt_25` | 160/160 | 0.89603 | 4.08 [0.16, 8.25] | 1.00000 | 0.88983 | 431.20 | -1.63 [-4.36, 0.82] | -1,376.04 [-1,525.35, -1,237.10] | 1.00000 |
| `naive_resize_25` | 160/160 | 0.82312 | -3.21 [-8.96, 2.55] | 1.00000 | 0.81257 | 405.65 | -9.36 [-14.52, -4.37] | -1,401.59 [-1,551.15, -1,262.54] | 0.00190 |
| `pixelprune_adapt_25` | 160/160 | 0.66547 | -18.97 [-26.43, -11.55] | 1.00000 | 0.64553 | 693.42 | -26.06 [-32.44, -19.95] | -1,113.82 [-1,259.99, -979.73] | 0.00190 |
| `pixelprune_tau_25` | 160/160 | 0.50245 | -35.28 [-43.67, -27.03] | 1.00000 | 0.47279 | 668.31 | -43.34 [-50.79, -36.04] | -1,138.93 [-1,285.03, -1,004.98] | 0.00190 |
| `clearexit_L8_matched_25` | 160/160 | 0.86410 | 0.89 [-4.87, 6.60] | 1.00000 | 0.85600 | 722.39 | -5.02 [-9.89, -0.47] | -1,084.85 [-1,200.25, -977.40] | 0.47315 |
| `previt_grad_matched_25` | 160/160 | 0.84264 | -1.26 [-6.87, 4.25] | 1.00000 | 0.83327 | 455.96 | -7.29 [-11.96, -2.92] | -1,351.29 [-1,498.26, -1,214.36] | 0.03220 |

Each row below gives all compressed scores on that failed full request. Arms scoring 1 are represented by the count in column three. Column four names every exception and its actual score.

| Failed page | Native N | Compressed arms scoring 1 / 19 | Other scores |
| --- | --- | --- | --- |
| DocVQA/2999 | 16240 | 18 | `pixelprune_tau0` 0 |
| DocVQA/3278 | 16170 | 19 | all scored 1 |
| DocVQA/3012 | 16280 | 19 | all scored 1 |
| DocVQA/393 | 16240 | 15 | `pixelprune_tau0` 0, `previt_grad_matched_50` 0, `naive_resize_35` 0, `previt_grad_matched_35` 0 |
| DocVQA/430 | 16240 | 19 | all scored 1 |
| DocVQA/384 | 16240 | 19 | all scored 1 |
| DocVQA/551 | 16240 | 19 | all scored 1 |
| DocVQA/2995 | 16280 | 19 | all scored 1 |
| DocVQA/412 | 16240 | 19 | all scored 1 |

| Adaptive PixelPrune minus adaptive resize | All 160 Δ mean ms [95% CI] | Common 151 Δ mean ms [95% CI] |
| --- | --- | --- |
| 50% | -154.61 [-310.64, -13.22] | 65.88 [-2.01, 132.76] |
| 35% | 128.07 [43.45, 208.03] | 198.77 [141.46, 256.30] |
| 25% | 268.93 [200.87, 340.68] | 262.22 [199.32, 327.88] |

## P0 CPU and GPU selector timing

The first recorded image was `DocVQA/1088`. Both devices used prepositioned tensors. The two thresholds were interleaved per image and CPU preceded GPU at each threshold. “First” denotes the first recorded image for that threshold. It already follows calibration, and positive τ follows the zero-threshold call. “Warm” covers calls 2–32 on different images. Bootstrapping the single first observation returns the same value on every draw.

| τ | Calls | n | Device | Mean ms | Median ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | first | 1 | CPU | 64.949 | 64.949 | 64.949 |
| 0 | first | 1 | GPU | 189.962 | 189.962 | 189.962 |
| 0 | warm | 31 | CPU | 27.035 | 3.832 | 96.761 |
| 0 | warm | 31 | GPU | 2.018 | 0.971 | 4.372 |
| 0 | all | 32 | CPU | 28.220 | 3.874 | 96.134 |
| 0 | all | 32 | GPU | 7.891 | 0.971 | 9.677 |
| 0.29687500703125 | first | 1 | CPU | 117.514 | 117.514 | 117.514 |
| 0.29687500703125 | first | 1 | GPU | 306.701 | 306.701 | 306.701 |
| 0.29687500703125 | warm | 31 | CPU | 152.949 | 63.890 | 383.381 |
| 0.29687500703125 | warm | 31 | GPU | 401.982 | 170.489 | 1,015.041 |
| 0.29687500703125 | all | 32 | CPU | 151.841 | 63.919 | 383.296 |
| 0.29687500703125 | all | 32 | GPU | 399.004 | 172.363 | 1,013.923 |

At each threshold all 32 CPU/GPU mask equality flags are true and all 32 token counts agree. The P0 log omits per-device mask SHA-256 digests. The image SHA-256 identifies the input RGB. Paired GPU-minus-CPU intervals for all three statistics are in the JSON. [Timing log](clearexit-v2-shield-01/p0/selector_timing.json) · [Timing loop](../../exp_v2/shield_diagnostics.py)

## Table 17 reverse replay

Replay retrieves donor K from the same model’s matrix before the timed request. All arms receive the donor’s requested count. The table tests the realized count after grid rounding.

| Model | Donor | Replay arm | Requested matches / 32 | Realized matches / 32 | Max absolute ΔK | Signed ΔK range |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | `pixelprune_tau0` | `clearexit_L5_at_pixelprune_tau0` | 32 | 32 | 0 | [0, 0] |
| Qwen3-VL-4B | `pixelprune_tau0` | `naive_resize_at_pixelprune_tau0` | 32 | 14 | 19 | [-14, 19] |
| Qwen3-VL-4B | `pixelprune_tau_50` | `clearexit_L5_at_pixelprune_tau_50` | 32 | 32 | 0 | [0, 0] |
| Qwen3-VL-4B | `pixelprune_tau_50` | `naive_resize_at_pixelprune_tau_50` | 32 | 7 | 23 | [-23, 12] |
| Qwen3-VL-8B | `pixelprune_tau0` | `clearexit_L8_at_pixelprune_tau0` | 32 | 32 | 0 | [0, 0] |
| Qwen3-VL-8B | `pixelprune_tau0` | `naive_resize_at_pixelprune_tau0` | 32 | 14 | 19 | [-14, 19] |
| Qwen3-VL-8B | `pixelprune_tau_50` | `clearexit_L8_at_pixelprune_tau_50` | 32 | 32 | 0 | [0, 0] |
| Qwen3-VL-8B | `pixelprune_tau_50` | `naive_resize_at_pixelprune_tau_50` | 32 | 7 | 23 | [-23, 12] |

## InternVL3 12-cell attribution

The 96 pages comprise 80 DocVQA and 16 OCRBench images. The 12 interventions share the L5/L11 schedule and the scaler’s final K on every page. Layer-0 PreViT comparisons use the same page and K with a different schedule.

| Attribution cell | Mean score [95% CI] | Mean E2E ms [95% CI] | Mean selector ms [95% CI] |
| --- | --- | --- | --- |
| `residual_absent_sobel0_anchors0` | 0.6483 [0.5566, 0.7394] | 710.08 [671.59, 747.94] | 0.82 [0.76, 0.89] |
| `residual_absent_sobel0_anchors1` | 0.6797 [0.5879, 0.7687] | 710.92 [672.33, 748.57] | 1.97 [1.87, 2.07] |
| `residual_absent_sobel1_anchors0` | 0.8684 [0.8036, 0.9274] | 710.50 [671.96, 748.42] | 1.98 [1.89, 2.07] |
| `residual_absent_sobel1_anchors1` | 0.8571 [0.7888, 0.9198] | 710.67 [672.25, 748.36] | 3.41 [3.29, 3.53] |
| `residual_cached_L5_sobel0_anchors0` | 0.8685 [0.8035, 0.9285] | 721.95 [683.39, 759.84] | 22.77 [21.97, 23.55] |
| `residual_cached_L5_sobel0_anchors1` | 0.8367 [0.7628, 0.9035] | 722.44 [683.81, 760.22] | 24.47 [23.69, 25.24] |
| `residual_cached_L5_sobel1_anchors0` | 0.8574 [0.7899, 0.9194] | 723.01 [684.58, 760.90] | 24.00 [23.22, 24.74] |
| `residual_cached_L5_sobel1_anchors1` | 0.8538 [0.7859, 0.9176] | 722.85 [684.46, 760.68] | 25.39 [24.61, 26.15] |
| `residual_recomputed_sobel0_anchors0` | 0.8285 [0.7564, 0.8971] | 736.55 [698.07, 774.43] | 45.82 [44.65, 46.97] |
| `residual_recomputed_sobel0_anchors1` | 0.8150 [0.7432, 0.8817] | 736.82 [698.32, 774.51] | 47.13 [45.86, 48.37] |
| `residual_recomputed_sobel1_anchors0` | 0.8657 [0.7999, 0.9260] | 736.60 [698.05, 774.49] | 46.62 [45.43, 47.73] |
| `residual_recomputed_sobel1_anchors1` | 0.8505 [0.7791, 0.9157] | 738.29 [699.63, 776.02] | 48.00 [46.77, 49.18] |

| Manifest-order comparison | Δ score pp [95% CI] | Δ mean E2E ms [95% CI] |
| --- | --- | --- |
| `residual_cached_L5_sobel1_anchors1` − `residual_absent_sobel1_anchors1` | -0.33 [-5.32, 4.76] | 12.18 [11.30, 13.03] |
| Exploratory · `residual_absent_sobel1_anchors1` − `previt_grad_matched_50` | 5.86 [-0.73, 12.54] | 42.73 [39.59, 45.71] |
| Exploratory · `residual_cached_L5_sobel1_anchors1` − `previt_grad_matched_50` | 5.53 [-1.45, 12.80] | 54.91 [51.80, 57.90] |

The live report printed -0.33 pp [-5.34, 4.69] and +12.18 ms [11.30, 13.06] for cached L5 with Sobel and anchors versus Sobel and anchors alone. The live report iterated an unsorted shard glob. The original filesystem order was unrecorded. Frozen manifest order reproduces both point estimates and gives the slightly different finite-resample endpoints above. Both intervals for the score cross zero. [Printed interval](clearexit-v2-shield-01/summary_shield.md) · [Live report traversal](../../exp_v2/shield_report.py)

## Selector counterfactuals

Δ is the arm statistic minus adaptive resize at the indicated budget on identical observations. Unbudgeted controls have a contrast at each available budget. A p95 Δ subtracts the two p95s within each resample. The JSON also reports the median and p95 of the individual paired differences. The resize reference has zero selector time, so its measured and counterfactual clocks coincide.

### Official OCRBench · Qwen3-VL-4B

**Mean in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 1000 | 474.57 [368.23, 595.26] | 0.00 [0.00, 0.00] | 474.57 [368.23, 595.26] | 234.05 [166.20, 310.98] | 234.05 [166.20, 310.98] |
| `naive_resize_adapt_50` | 50 | 1000 | 240.51 [201.83, 284.25] | 0.00 [0.00, 0.00] | 240.51 [201.83, 284.25] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 1000 | 238.47 [199.89, 282.17] | 0.00 [0.00, 0.00] | 238.47 [199.89, 282.17] | -2.04 [-2.43, -1.67] | -2.04 [-2.43, -1.67] |
| `pixelprune_adapt_50` | 50 | 1000 | 272.00 [237.68, 310.54] | 70.27 [57.48, 84.61] | 201.72 [179.72, 227.19] | 31.48 [13.65, 48.11] | -38.79 [-65.08, -15.69] |
| `pixelprune_tau_50` | 50 | 1000 | 276.76 [242.65, 315.24] | 75.15 [62.47, 89.28] | 201.61 [179.66, 227.00] | 36.24 [18.44, 52.57] | -38.90 [-65.17, -15.84] |
| `pixelprune_tau0` | 50 | 1000 | 289.86 [249.96, 335.80] | 14.16 [10.77, 17.97] | 275.70 [238.57, 318.75] | 49.35 [19.97, 78.33] | 35.19 [4.18, 64.48] |
| `clearexit_L5_adapt_50` | 50 | 1000 | 287.93 [234.89, 347.92] | 6.69 [6.11, 7.27] | 281.24 [228.55, 340.79] | 47.41 [33.10, 63.71] | 40.73 [26.74, 56.70] |
| `previt_grad_adapt_50` | 50 | 1000 | 247.58 [206.19, 294.44] | 0.92 [0.83, 1.02] | 246.66 [205.33, 293.43] | 7.07 [4.21, 10.43] | 6.15 [3.35, 9.45] |
| `geoprune_pre_merger_adapt_50` | 50 | 1000 | 396.33 [309.15, 494.97] | 5.96 [5.48, 6.45] | 390.37 [303.06, 488.87] | 155.82 [107.14, 210.76] | 149.85 [101.36, 204.46] |

**Median in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 1000 | 103.11 [101.18, 104.55] | 0.00 [0.00, 0.00] | 103.11 [101.18, 104.55] | -0.01 [-1.11, 0.50] | -0.01 [-1.11, 0.50] |
| `naive_resize_adapt_50` | 50 | 1000 | 103.11 [101.39, 105.20] | 0.00 [0.00, 0.00] | 103.11 [101.39, 105.20] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 1000 | 101.10 [100.25, 102.54] | 0.00 [0.00, 0.00] | 101.10 [100.25, 102.54] | -2.01 [-3.16, -0.99] | -2.01 [-3.16, -0.99] |
| `pixelprune_adapt_50` | 50 | 1000 | 102.93 [101.38, 104.64] | 0.00 [0.00, 0.00] | 102.93 [101.38, 104.64] | -0.18 [-0.97, 0.54] | -0.18 [-0.97, 0.53] |
| `pixelprune_tau_50` | 50 | 1000 | 116.58 [113.78, 121.87] | 14.12 [12.11, 16.99] | 102.58 [101.63, 104.60] | 13.47 [12.23, 16.97] | -0.53 [-1.30, 0.60] |
| `pixelprune_tau0` | 50 | 1000 | 105.75 [103.54, 107.84] | 1.80 [1.65, 2.03] | 103.82 [101.94, 105.80] | 2.64 [1.64, 3.29] | 0.71 [-0.22, 1.43] |
| `clearexit_L5_adapt_50` | 50 | 1000 | 102.80 [101.11, 104.46] | 0.00 [0.00, 0.00] | 102.80 [101.11, 104.46] | -0.31 [-1.25, 0.24] | -0.32 [-1.25, 0.24] |
| `previt_grad_adapt_50` | 50 | 1000 | 102.95 [101.11, 104.47] | 0.03 [0.03, 0.03] | 102.94 [101.11, 104.47] | -0.17 [-1.16, 0.46] | -0.17 [-1.17, 0.45] |
| `geoprune_pre_merger_adapt_50` | 50 | 1000 | 103.14 [101.35, 104.93] | 0.15 [0.14, 0.16] | 103.01 [101.23, 104.79] | 0.02 [-0.84, 0.70] | -0.10 [-0.97, 0.57] |

**P95 in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 1000 | 1,658.25 [1,541.35, 1,731.36] | 0.00 [0.00, 0.00] | 1,658.25 [1,541.35, 1,731.36] | 913.00 [832.72, 954.23] | 913.00 [832.72, 954.23] |
| `naive_resize_adapt_50` | 50 | 1000 | 745.24 [707.27, 778.16] | 0.00 [0.00, 0.00] | 745.24 [707.27, 778.16] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 1000 | 729.46 [701.11, 767.62] | 0.00 [0.00, 0.00] | 729.46 [701.11, 767.62] | -15.78 [-20.73, 0.58] | -15.78 [-20.73, 0.58] |
| `pixelprune_adapt_50` | 50 | 1000 | 951.26 [807.84, 1,121.22] | 345.38 [328.14, 357.32] | 637.57 [513.94, 808.47] | 206.01 [104.40, 355.22] | -107.68 [-204.81, 36.95] |
| `pixelprune_tau_50` | 50 | 1000 | 967.81 [808.79, 1,153.85] | 340.39 [324.28, 356.66] | 636.67 [520.48, 815.26] | 222.57 [103.14, 377.64] | -108.58 [-203.52, 42.74] |
| `pixelprune_tau0` | 50 | 1000 | 1,304.18 [850.05, 1,768.58] | 64.03 [41.37, 81.80] | 1,266.81 [811.66, 1,627.18] | 558.94 [146.19, 989.12] | 521.56 [98.86, 849.70] |
| `clearexit_L5_adapt_50` | 50 | 1000 | 894.87 [849.27, 944.25] | 22.75 [22.05, 23.38] | 872.68 [827.34, 921.98] | 149.62 [134.56, 169.83] | 127.43 [112.47, 147.86] |
| `previt_grad_adapt_50` | 50 | 1000 | 762.06 [714.11, 795.89] | 3.16 [2.90, 3.63] | 759.76 [711.91, 792.12] | 16.82 [-2.39, 27.06] | 14.52 [-4.67, 24.73] |
| `geoprune_pre_merger_adapt_50` | 50 | 1000 | 1,277.44 [1,229.05, 1,352.06] | 17.77 [17.38, 18.13] | 1,261.01 [1,212.43, 1,333.98] | 532.20 [515.86, 575.07] | 515.77 [499.10, 556.70] |

### Panel · Qwen3-VL-4B

**Mean in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 160 | 1,927.83 [1,554.25, 2,347.85] | 0.00 [0.00, 0.00] | 1,927.83 [1,554.25, 2,347.85] | 1,129.04 [888.19, 1,399.97] | 1,129.04 [888.19, 1,399.97] |
| `full` | 35 | 160 | 1,927.83 [1,554.25, 2,347.85] | 0.00 [0.00, 0.00] | 1,927.83 [1,554.25, 2,347.85] | 1,382.11 [1,090.57, 1,709.32] | 1,382.11 [1,090.57, 1,709.32] |
| `full` | 25 | 160 | 1,927.83 [1,554.25, 2,347.85] | 0.00 [0.00, 0.00] | 1,927.83 [1,554.25, 2,347.85] | 1,531.29 [1,212.97, 1,889.06] | 1,531.29 [1,212.97, 1,889.06] |
| `pixelprune_tau0` | 50 | 160 | 967.34 [878.23, 1,065.22] | 62.83 [51.85, 75.08] | 904.51 [815.55, 1,000.02] | 168.56 [15.94, 311.06] | 105.72 [-57.11, 256.75] |
| `pixelprune_tau0` | 35 | 160 | 967.34 [878.23, 1,065.22] | 62.83 [51.85, 75.08] | 904.51 [815.55, 1,000.02] | 421.62 [311.06, 529.87] | 358.79 [240.17, 473.10] |
| `pixelprune_tau0` | 25 | 160 | 967.34 [878.23, 1,065.22] | 62.83 [51.85, 75.08] | 904.51 [815.55, 1,000.02] | 570.80 [475.32, 668.36] | 507.97 [407.11, 609.70] |
| `naive_resize_adapt_50` | 50 | 160 | 798.79 [665.53, 947.62] | 0.00 [0.00, 0.00] | 798.79 [665.53, 947.62] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 160 | 793.33 [660.67, 941.33] | 0.00 [0.00, 0.00] | 793.33 [660.67, 941.33] | -5.46 [-7.81, -3.09] | -5.46 [-7.81, -3.09] |
| `pixelprune_adapt_50` | 50 | 160 | 831.25 [743.62, 925.85] | 296.16 [260.49, 335.67] | 535.08 [475.91, 598.43] | 32.46 [-52.42, 109.74] | -263.70 [-382.80, -158.11] |
| `pixelprune_tau_50` | 50 | 160 | 832.04 [744.47, 926.42] | 297.32 [261.79, 336.66] | 534.72 [475.68, 598.05] | 33.25 [-51.90, 110.58] | -264.07 [-383.09, -158.29] |
| `clearexit_L5_matched_50` | 50 | 160 | 1,019.57 [833.44, 1,229.00] | 16.95 [16.08, 17.85] | 1,002.62 [816.86, 1,211.60] | 220.79 [167.37, 280.94] | 203.84 [150.94, 263.49] |
| `previt_grad_matched_50` | 50 | 160 | 831.52 [686.46, 993.92] | 2.26 [2.06, 2.48] | 829.26 [684.41, 991.53] | 32.74 [20.34, 46.82] | 30.48 [18.23, 44.37] |
| `naive_resize_adapt_35` | 35 | 160 | 545.72 [463.00, 638.19] | 0.00 [0.00, 0.00] | 545.72 [463.00, 638.19] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_35` | 35 | 160 | 539.60 [457.40, 631.03] | 0.00 [0.00, 0.00] | 539.60 [457.40, 631.03] | -6.12 [-8.08, -4.30] | -6.12 [-8.08, -4.30] |
| `pixelprune_adapt_35` | 35 | 160 | 756.80 [668.30, 851.87] | 294.34 [258.73, 333.77] | 462.46 [404.37, 525.36] | 211.08 [167.24, 255.96] | -83.26 [-146.99, -24.67] |
| `pixelprune_tau_35` | 35 | 160 | 758.28 [669.78, 853.14] | 296.36 [260.86, 335.66] | 461.92 [403.78, 524.92] | 212.56 [168.52, 257.95] | -83.80 [-147.79, -25.12] |
| `clearexit_L5_matched_35` | 35 | 160 | 816.98 [670.12, 981.81] | 16.95 [16.08, 17.83] | 800.03 [653.28, 964.56] | 271.26 [206.93, 343.70] | 254.31 [190.44, 326.23] |
| `previt_grad_matched_35` | 35 | 160 | 594.07 [496.64, 703.18] | 2.28 [2.08, 2.50] | 591.79 [494.57, 700.70] | 48.35 [33.49, 65.18] | 46.07 [31.35, 62.71] |
| `naive_resize_adapt_25` | 25 | 160 | 396.54 [340.98, 458.67] | 0.00 [0.00, 0.00] | 396.54 [340.98, 458.67] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_25` | 25 | 160 | 392.51 [336.96, 454.42] | 0.00 [0.00, 0.00] | 392.51 [336.96, 454.42] | -4.03 [-5.46, -2.72] | -4.03 [-5.46, -2.72] |
| `pixelprune_adapt_25` | 25 | 160 | 705.82 [615.65, 802.23] | 293.87 [258.10, 333.36] | 411.95 [351.91, 477.02] | 309.28 [261.27, 361.37] | 15.41 [-29.01, 60.86] |
| `pixelprune_tau_25` | 25 | 160 | 704.02 [613.55, 800.86] | 294.69 [259.15, 334.18] | 409.33 [348.54, 474.77] | 307.48 [258.41, 359.38] | 12.79 [-32.21, 58.96] |
| `clearexit_L5_matched_25` | 25 | 160 | 699.79 [573.58, 841.73] | 16.93 [16.03, 17.83] | 682.86 [556.97, 824.26] | 303.25 [232.45, 382.59] | 286.32 [216.06, 365.36] |
| `previt_grad_matched_25` | 25 | 160 | 457.70 [385.01, 539.79] | 2.23 [2.03, 2.44] | 455.48 [382.94, 537.38] | 61.16 [43.95, 80.85] | 58.94 [41.87, 78.41] |

**Median in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 160 | 779.51 [339.11, 1,580.94] | 0.00 [0.00, 0.00] | 779.51 [339.11, 1,580.94] | 391.98 [140.36, 872.83] | 391.98 [140.36, 872.83] |
| `full` | 35 | 160 | 779.51 [339.11, 1,580.94] | 0.00 [0.00, 0.00] | 779.51 [339.11, 1,580.94] | 491.71 [192.32, 1,062.86] | 491.71 [192.32, 1,062.86] |
| `full` | 25 | 160 | 779.51 [339.11, 1,580.94] | 0.00 [0.00, 0.00] | 779.51 [339.11, 1,580.94] | 562.75 [217.39, 1,205.71] | 562.75 [217.39, 1,205.71] |
| `pixelprune_tau0` | 50 | 160 | 434.73 [283.18, 581.87] | 17.57 [8.36, 40.86] | 396.49 [274.88, 538.19] | 47.20 [-234.51, 177.20] | 8.96 [-291.71, 149.93] |
| `pixelprune_tau0` | 35 | 160 | 434.73 [283.18, 581.87] | 17.57 [8.36, 40.86] | 396.49 [274.88, 538.19] | 146.93 [-44.64, 259.56] | 108.69 [-101.07, 222.93] |
| `pixelprune_tau0` | 25 | 160 | 434.73 [283.18, 581.87] | 17.57 [8.36, 40.86] | 396.49 [274.88, 538.19] | 217.97 [82.04, 325.72] | 179.72 [39.54, 276.02] |
| `naive_resize_adapt_50` | 50 | 160 | 387.53 [182.16, 707.80] | 0.00 [0.00, 0.00] | 387.53 [182.16, 707.80] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 160 | 386.12 [183.43, 701.34] | 0.00 [0.00, 0.00] | 386.12 [183.43, 701.34] | -1.41 [-16.44, 11.70] | -1.41 [-16.44, 11.70] |
| `pixelprune_adapt_50` | 50 | 160 | 467.79 [289.74, 687.14] | 184.83 [85.18, 328.79] | 267.42 [195.58, 340.44] | 80.26 [-90.41, 233.65] | -120.12 [-398.32, 40.09] |
| `pixelprune_tau_50` | 50 | 160 | 475.19 [290.95, 695.34] | 187.59 [85.27, 327.45] | 269.01 [199.38, 346.26] | 87.66 [-89.08, 240.83] | -118.52 [-399.29, 40.30] |
| `clearexit_L5_matched_50` | 50 | 160 | 457.98 [215.74, 852.75] | 20.64 [19.84, 21.02] | 435.35 [198.03, 831.65] | 70.45 [29.87, 144.72] | 47.82 [11.12, 123.63] |
| `previt_grad_matched_50` | 50 | 160 | 390.29 [185.84, 716.48] | 2.03 [1.53, 2.18] | 388.39 [184.38, 714.36] | 2.76 [-2.25, 9.74] | 0.85 [-4.32, 7.83] |
| `naive_resize_adapt_35` | 35 | 160 | 287.80 [138.48, 517.37] | 0.00 [0.00, 0.00] | 287.80 [138.48, 517.37] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_35` | 35 | 160 | 271.75 [129.58, 520.24] | 0.00 [0.00, 0.00] | 271.75 [129.58, 520.24] | -16.05 [-24.29, 5.24] | -16.05 [-24.29, 5.24] |
| `pixelprune_adapt_35` | 35 | 160 | 362.60 [237.74, 573.14] | 183.73 [83.75, 332.17] | 203.58 [149.74, 224.38] | 74.81 [44.57, 241.40] | -84.22 [-298.55, 43.85] |
| `pixelprune_tau_35` | 35 | 160 | 366.45 [238.43, 575.35] | 179.07 [88.91, 330.96] | 204.30 [150.14, 222.05] | 78.66 [41.01, 247.30] | -83.49 [-299.15, 43.50] |
| `clearexit_L5_matched_35` | 35 | 160 | 380.06 [178.09, 706.38] | 20.61 [19.42, 21.11] | 357.48 [161.02, 684.74] | 92.26 [37.35, 191.56] | 69.68 [19.97, 169.09] |
| `previt_grad_matched_35` | 35 | 160 | 297.97 [143.14, 543.12] | 2.13 [1.77, 2.19] | 296.21 [140.81, 540.95] | 10.18 [1.80, 27.24] | 8.41 [0.31, 25.09] |
| `naive_resize_adapt_25` | 25 | 160 | 216.76 [120.29, 374.75] | 0.00 [0.00, 0.00] | 216.76 [120.29, 374.75] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_25` | 25 | 160 | 213.82 [119.62, 373.91] | 0.00 [0.00, 0.00] | 213.82 [119.62, 373.91] | -2.94 [-3.78, 7.38] | -2.94 [-3.78, 7.38] |
| `pixelprune_adapt_25` | 25 | 160 | 363.89 [214.28, 550.36] | 180.57 [84.10, 327.86] | 196.85 [142.83, 214.30] | 147.12 [94.00, 304.25] | -19.91 [-162.33, 59.41] |
| `pixelprune_tau_25` | 25 | 160 | 358.48 [218.07, 549.83] | 179.87 [88.23, 327.58] | 194.93 [142.96, 210.89] | 141.71 [97.66, 304.18] | -21.83 [-166.24, 58.27] |
| `clearexit_L5_matched_25` | 25 | 160 | 319.15 [161.05, 589.73] | 20.66 [20.15, 20.98] | 297.38 [144.00, 568.28] | 102.39 [39.78, 216.54] | 80.62 [22.45, 194.82] |
| `previt_grad_matched_25` | 25 | 160 | 236.87 [126.24, 410.02] | 1.84 [1.47, 2.15] | 234.39 [124.78, 407.87] | 20.11 [5.42, 37.47] | 17.63 [3.98, 35.25] |

**P95 in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 160 | 14,374.13 [4,351.15, 14,448.86] | 0.00 [0.00, 0.00] | 14,374.13 [4,351.15, 14,448.86] | 9,164.64 [2,563.94, 9,191.18] | 9,164.64 [2,563.94, 9,191.18] |
| `full` | 35 | 160 | 14,374.13 [4,351.15, 14,448.86] | 0.00 [0.00, 0.00] | 14,374.13 [4,351.15, 14,448.86] | 11,091.49 [3,211.67, 11,113.82] | 11,091.49 [3,211.67, 11,113.82] |
| `full` | 25 | 160 | 14,374.13 [4,351.15, 14,448.86] | 0.00 [0.00, 0.00] | 14,374.13 [4,351.15, 14,448.86] | 12,116.38 [3,569.07, 12,182.41] | 12,116.38 [3,569.07, 12,182.41] |
| `pixelprune_tau0` | 50 | 160 | 2,976.33 [2,418.34, 3,803.76] | 419.15 [134.89, 425.36] | 2,722.26 [2,240.10, 3,721.81] | -2,233.16 [-2,792.46, 1,660.40] | -2,487.23 [-2,888.34, 1,554.57] |
| `pixelprune_tau0` | 35 | 160 | 2,976.33 [2,418.34, 3,803.76] | 419.15 [134.89, 425.36] | 2,722.26 [2,240.10, 3,721.81] | -306.31 [-860.10, 2,403.34] | -560.38 [-950.32, 2,297.29] |
| `pixelprune_tau0` | 25 | 160 | 2,976.33 [2,418.34, 3,803.76] | 419.15 [134.89, 425.36] | 2,722.26 [2,240.10, 3,721.81] | 718.58 [210.68, 2,857.98] | 464.51 [120.76, 2,771.69] |
| `naive_resize_adapt_50` | 50 | 160 | 5,209.49 [1,787.20, 5,283.79] | 0.00 [0.00, 0.00] | 5,209.49 [1,787.20, 5,283.79] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 160 | 5,219.89 [1,760.27, 5,250.23] | 0.00 [0.00, 0.00] | 5,219.89 [1,760.27, 5,250.23] | 10.40 [-40.11, 34.12] | 10.40 [-40.11, 34.12] |
| `pixelprune_adapt_50` | 50 | 160 | 3,000.73 [2,239.61, 3,270.11] | 1,520.60 [674.49, 1,531.49] | 1,814.28 [1,535.82, 1,829.95] | -2,208.76 [-2,409.89, 690.20] | -3,395.22 [-3,627.22, -128.61] |
| `pixelprune_tau_50` | 50 | 160 | 2,973.97 [2,236.50, 3,257.47] | 1,514.63 [659.31, 1,533.43] | 1,803.40 [1,526.89, 1,836.78] | -2,235.53 [-2,382.84, 689.52] | -3,406.09 [-3,619.72, -122.73] |
| `clearexit_L5_matched_50` | 50 | 160 | 7,186.83 [2,230.95, 7,258.62] | 33.83 [26.29, 34.93] | 7,152.05 [2,204.65, 7,224.05] | 1,977.33 [443.74, 2,033.59] | 1,942.56 [417.45, 1,998.21] |
| `previt_grad_matched_50` | 50 | 160 | 5,655.64 [1,816.73, 5,706.06] | 8.43 [4.41, 8.58] | 5,647.06 [1,812.42, 5,697.57] | 446.15 [35.30, 471.01] | 437.57 [31.29, 462.41] |
| `naive_resize_adapt_35` | 35 | 160 | 3,282.64 [1,139.47, 3,342.59] | 0.00 [0.00, 0.00] | 3,282.64 [1,139.47, 3,342.59] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_35` | 35 | 160 | 3,281.06 [1,138.72, 3,297.07] | 0.00 [0.00, 0.00] | 3,281.06 [1,138.72, 3,297.07] | -1.58 [-55.46, 9.02] | -1.58 [-55.46, 9.02] |
| `pixelprune_adapt_35` | 35 | 160 | 2,890.92 [1,752.93, 3,256.27] | 1,513.35 [662.11, 1,523.10] | 1,666.46 [1,257.58, 1,826.74] | -391.72 [-450.67, 1,346.91] | -1,616.18 [-1,794.08, 308.74] |
| `pixelprune_tau_35` | 35 | 160 | 2,919.15 [1,761.07, 3,240.07] | 1,511.31 [662.22, 1,528.48] | 1,666.70 [1,267.33, 1,816.47] | -363.49 [-465.31, 1,364.82] | -1,615.94 [-1,796.30, 305.46] |
| `clearexit_L5_matched_35` | 35 | 160 | 5,655.66 [1,707.73, 5,733.38] | 33.87 [26.21, 34.91] | 5,621.32 [1,682.02, 5,697.98] | 2,373.02 [568.25, 2,403.32] | 2,338.68 [542.54, 2,367.56] |
| `previt_grad_matched_35` | 35 | 160 | 3,815.11 [1,220.54, 3,871.56] | 8.53 [4.59, 8.60] | 3,806.54 [1,216.06, 3,862.04] | 532.47 [70.65, 534.12] | 523.90 [66.68, 525.54] |
| `naive_resize_adapt_25` | 25 | 160 | 2,257.75 [782.08, 2,272.51] | 0.00 [0.00, 0.00] | 2,257.75 [782.08, 2,272.51] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_25` | 25 | 160 | 2,236.05 [780.48, 2,260.42] | 0.00 [0.00, 0.00] | 2,236.05 [780.48, 2,260.42] | -21.70 [-35.42, 3.31] | -21.70 [-35.42, 3.31] |
| `pixelprune_adapt_25` | 25 | 160 | 2,809.92 [1,700.82, 3,204.98] | 1,500.28 [667.61, 1,537.79] | 1,604.89 [1,245.41, 1,790.52] | 552.17 [537.87, 1,746.41] | -652.86 [-739.65, 693.87] |
| `pixelprune_tau_25` | 25 | 160 | 2,796.66 [1,696.01, 3,194.38] | 1,508.89 [667.42, 1,534.03] | 1,611.97 [1,264.13, 1,799.02] | 538.91 [525.47, 1,760.41] | -645.78 [-772.81, 695.20] |
| `clearexit_L5_matched_25` | 25 | 160 | 4,861.62 [1,443.08, 4,885.61] | 32.82 [25.96, 35.87] | 4,826.93 [1,415.24, 4,850.04] | 2,603.87 [661.00, 2,622.43] | 2,569.18 [633.16, 2,586.62] |
| `previt_grad_matched_25` | 25 | 160 | 2,860.74 [881.98, 2,882.34] | 8.21 [4.64, 8.57] | 2,852.17 [877.60, 2,873.81] | 602.99 [99.91, 622.05] | 594.42 [95.53, 613.52] |

### Panel · InternVL3-8B

**Mean in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 160 | 1,060.08 [1,012.49, 1,107.96] | 0.00 [0.00, 0.00] | 1,060.08 [1,012.49, 1,107.96] | 484.67 [457.07, 511.57] | 484.67 [457.07, 511.57] |
| `full` | 35 | 160 | 1,060.08 [1,012.49, 1,107.96] | 0.00 [0.00, 0.00] | 1,060.08 [1,012.49, 1,107.96] | 664.04 [631.63, 695.91] | 664.04 [631.63, 695.91] |
| `full` | 25 | 160 | 1,060.08 [1,012.49, 1,107.96] | 0.00 [0.00, 0.00] | 1,060.08 [1,012.49, 1,107.96] | 729.39 [695.68, 762.75] | 729.39 [695.68, 762.75] |
| `pixelprune_tile_tau0` | 50 | 160 | 836.38 [788.83, 882.79] | 16.21 [15.46, 16.95] | 820.17 [773.06, 865.96] | 260.98 [217.93, 303.36] | 244.77 [201.76, 286.95] |
| `pixelprune_tile_tau0` | 35 | 160 | 836.38 [788.83, 882.79] | 16.21 [15.46, 16.95] | 820.17 [773.06, 865.96] | 440.34 [400.99, 478.34] | 424.13 [384.98, 461.94] |
| `pixelprune_tile_tau0` | 25 | 160 | 836.38 [788.83, 882.79] | 16.21 [15.46, 16.95] | 820.17 [773.06, 865.96] | 505.69 [462.11, 547.85] | 489.48 [446.16, 531.40] |
| `internvl_resize_adapt_50` | 50 | 160 | 575.40 [547.96, 602.57] | 0.00 [0.00, 0.00] | 575.40 [547.96, 602.57] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_50` | 50 | 160 | 576.00 [548.55, 603.16] | 0.00 [0.00, 0.00] | 576.00 [548.55, 603.16] | 0.59 [-1.01, 2.20] | 0.59 [-1.01, 2.20] |
| `pixelprune_tile_adapt_50` | 50 | 160 | 794.15 [753.83, 835.37] | 214.59 [204.94, 224.05] | 579.56 [546.52, 613.61] | 218.75 [186.30, 249.99] | 4.15 [-26.02, 33.81] |
| `pixelprune_tile_tau_50` | 50 | 160 | 794.10 [753.68, 835.43] | 215.30 [205.77, 224.72] | 578.80 [545.73, 612.89] | 218.70 [186.20, 249.92] | 3.39 [-26.76, 33.09] |
| `clearexit_matched_50` | 50 | 160 | 640.60 [611.33, 669.57] | 23.41 [22.63, 24.16] | 617.18 [588.58, 645.59] | 65.19 [61.56, 68.73] | 41.78 [38.72, 44.75] |
| `previt_grad_matched_50` | 50 | 160 | 592.98 [565.35, 620.64] | 2.36 [2.29, 2.44] | 590.62 [563.03, 618.20] | 17.58 [16.03, 19.07] | 15.21 [13.71, 16.68] |
| `internvl_resize_adapt_35` | 35 | 160 | 396.04 [372.12, 420.86] | 0.00 [0.00, 0.00] | 396.04 [372.12, 420.86] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_35` | 35 | 160 | 395.88 [371.93, 420.95] | 0.00 [0.00, 0.00] | 395.88 [371.93, 420.95] | -0.16 [-1.57, 1.24] | -0.16 [-1.57, 1.24] |
| `pixelprune_tile_adapt_35` | 35 | 160 | 699.60 [666.55, 733.71] | 213.11 [203.55, 222.49] | 486.49 [460.01, 514.16] | 303.57 [276.26, 331.59] | 90.45 [64.59, 116.63] |
| `pixelprune_tile_tau_35` | 35 | 160 | 696.50 [662.64, 730.85] | 214.46 [204.81, 224.04] | 482.03 [455.36, 509.31] | 300.46 [272.73, 328.27] | 86.00 [60.21, 112.12] |
| `clearexit_matched_35` | 35 | 160 | 485.26 [459.95, 511.43] | 24.63 [23.00, 27.18] | 460.64 [435.79, 486.03] | 89.22 [85.21, 93.16] | 64.60 [61.11, 67.99] |
| `previt_grad_matched_35` | 35 | 160 | 418.96 [395.06, 443.66] | 2.34 [2.27, 2.42] | 416.61 [392.72, 441.27] | 22.92 [21.12, 24.72] | 20.58 [18.81, 22.35] |
| `internvl_resize_adapt_25` | 25 | 160 | 330.69 [306.99, 355.15] | 0.00 [0.00, 0.00] | 330.69 [306.99, 355.15] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_25` | 25 | 160 | 330.73 [307.20, 355.09] | 0.00 [0.00, 0.00] | 330.73 [307.20, 355.09] | 0.05 [-1.52, 1.77] | 0.05 [-1.52, 1.77] |
| `pixelprune_tile_adapt_25` | 25 | 160 | 633.66 [600.81, 666.17] | 211.89 [202.31, 221.33] | 421.77 [395.93, 447.84] | 302.97 [277.21, 328.68] | 91.08 [67.06, 115.26] |
| `pixelprune_tile_tau_25` | 25 | 160 | 623.59 [589.68, 657.55] | 213.45 [204.12, 222.67] | 410.13 [382.59, 438.32] | 292.90 [265.62, 320.28] | 79.44 [53.54, 105.34] |
| `clearexit_matched_25` | 25 | 160 | 429.38 [405.02, 454.90] | 23.69 [22.93, 24.41] | 405.69 [381.63, 430.68] | 98.70 [94.70, 102.68] | 75.00 [71.57, 78.45] |
| `previt_grad_matched_25` | 25 | 160 | 358.53 [335.77, 382.40] | 2.51 [2.34, 2.76] | 356.02 [333.33, 379.90] | 27.84 [25.99, 29.74] | 25.34 [23.53, 27.18] |

**Median in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 160 | 1,314.98 [1,048.11, 1,341.77] | 0.00 [0.00, 0.00] | 1,314.98 [1,048.11, 1,341.77] | 755.97 [523.78, 783.16] | 755.97 [523.78, 783.16] |
| `full` | 35 | 160 | 1,314.98 [1,048.11, 1,341.77] | 0.00 [0.00, 0.00] | 1,314.98 [1,048.11, 1,341.77] | 950.39 [687.64, 973.50] | 950.39 [687.64, 973.50] |
| `full` | 25 | 160 | 1,314.98 [1,048.11, 1,341.77] | 0.00 [0.00, 0.00] | 1,314.98 [1,048.11, 1,341.77] | 980.58 [799.52, 1,043.00] | 980.58 [799.52, 1,043.00] |
| `pixelprune_tile_tau0` | 50 | 160 | 764.03 [720.40, 839.31] | 19.64 [15.93, 19.98] | 746.44 [709.01, 818.36] | 205.02 [51.03, 251.45] | 187.43 [35.89, 234.82] |
| `pixelprune_tile_tau0` | 35 | 160 | 764.03 [720.40, 839.31] | 19.64 [15.93, 19.98] | 746.44 [709.01, 818.36] | 399.44 [343.66, 442.76] | 381.85 [328.37, 421.70] |
| `pixelprune_tile_tau0` | 25 | 160 | 764.03 [720.40, 839.31] | 19.64 [15.93, 19.98] | 746.44 [709.01, 818.36] | 429.63 [390.48, 569.92] | 412.04 [378.13, 557.01] |
| `internvl_resize_adapt_50` | 50 | 160 | 559.01 [513.47, 704.24] | 0.00 [0.00, 0.00] | 559.01 [513.47, 704.24] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_50` | 50 | 160 | 560.19 [518.79, 702.37] | 0.00 [0.00, 0.00] | 560.19 [518.79, 702.37] | 1.18 [-8.17, 8.93] | 1.18 [-8.17, 8.93] |
| `pixelprune_tile_adapt_50` | 50 | 160 | 792.67 [730.58, 857.42] | 270.56 [213.07, 274.16] | 570.97 [510.55, 593.75] | 233.66 [84.42, 298.77] | 11.95 [-144.27, 57.82] |
| `pixelprune_tile_tau_50` | 50 | 160 | 783.90 [728.92, 860.26] | 267.98 [214.05, 273.48] | 567.26 [513.32, 596.20] | 224.89 [73.80, 299.04] | 8.25 [-146.49, 56.47] |
| `clearexit_matched_50` | 50 | 160 | 623.40 [567.28, 782.03] | 25.71 [23.30, 26.56] | 594.40 [540.65, 753.83] | 64.39 [35.27, 87.95] | 35.39 [14.65, 59.68] |
| `previt_grad_matched_50` | 50 | 160 | 570.52 [525.27, 720.87] | 2.65 [2.44, 2.67] | 568.44 [523.75, 718.17] | 11.50 [3.11, 26.44] | 9.43 [1.06, 23.71] |
| `internvl_resize_adapt_35` | 35 | 160 | 364.59 [358.46, 430.89] | 0.00 [0.00, 0.00] | 364.59 [358.46, 430.89] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_35` | 35 | 160 | 362.95 [356.32, 424.40] | 0.00 [0.00, 0.00] | 362.95 [356.32, 424.40] | -1.64 [-14.84, 5.48] | -1.64 [-14.84, 5.48] |
| `pixelprune_tile_adapt_35` | 35 | 160 | 690.24 [625.00, 744.44] | 268.27 [213.03, 272.06] | 453.00 [422.67, 485.72] | 325.65 [251.57, 370.19] | 88.41 [31.69, 116.29] |
| `pixelprune_tile_tau_35` | 35 | 160 | 697.04 [641.29, 744.19] | 266.12 [212.48, 272.27] | 449.17 [426.03, 486.98] | 332.45 [256.05, 367.69] | 84.58 [31.36, 117.78] |
| `clearexit_matched_35` | 35 | 160 | 491.72 [482.59, 528.63] | 25.63 [24.72, 26.36] | 463.55 [455.41, 487.42] | 127.13 [85.74, 130.60] | 98.96 [58.14, 102.57] |
| `previt_grad_matched_35` | 35 | 160 | 393.34 [387.44, 441.77] | 2.64 [2.26, 2.67] | 390.99 [384.80, 439.34] | 28.75 [3.72, 32.55] | 26.40 [1.34, 29.83] |
| `internvl_resize_adapt_25` | 25 | 160 | 334.40 [184.77, 352.86] | 0.00 [0.00, 0.00] | 334.40 [184.77, 352.86] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_25` | 25 | 160 | 330.39 [185.76, 351.02] | 0.00 [0.00, 0.00] | 330.39 [185.76, 351.02] | -4.01 [-13.45, 41.41] | -4.01 [-13.45, 41.41] |
| `pixelprune_tile_adapt_25` | 25 | 160 | 595.35 [555.83, 638.21] | 266.95 [211.28, 271.22] | 353.53 [321.78, 397.95] | 260.96 [225.25, 393.12] | 19.14 [-10.82, 165.06] |
| `pixelprune_tile_tau_25` | 25 | 160 | 577.31 [526.42, 639.38] | 267.59 [212.80, 270.90] | 343.64 [308.79, 403.16] | 242.91 [207.40, 381.89] | 9.24 [-26.53, 161.17] |
| `clearexit_matched_25` | 25 | 160 | 436.67 [300.89, 480.24] | 25.72 [24.62, 26.25] | 409.06 [276.51, 454.50] | 102.27 [86.86, 141.31] | 74.66 [62.21, 117.85] |
| `previt_grad_matched_25` | 25 | 160 | 356.35 [240.49, 385.37] | 2.65 [2.45, 2.68] | 353.72 [238.47, 382.71] | 21.95 [12.18, 70.82] | 19.32 [9.56, 68.58] |

**P95 in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 160 | 1,658.35 [1,383.02, 1,671.53] | 0.00 [0.00, 0.00] | 1,658.35 [1,383.02, 1,671.53] | 639.99 [630.54, 651.36] | 639.99 [630.54, 651.36] |
| `full` | 35 | 160 | 1,658.35 [1,383.02, 1,671.53] | 0.00 [0.00, 0.00] | 1,658.35 [1,383.02, 1,671.53] | 952.19 [681.66, 980.58] | 952.19 [681.66, 980.58] |
| `full` | 25 | 160 | 1,658.35 [1,383.02, 1,671.53] | 0.00 [0.00, 0.00] | 1,658.35 [1,383.02, 1,671.53] | 986.48 [826.31, 997.42] | 986.48 [826.31, 997.42] |
| `pixelprune_tile_tau0` | 50 | 160 | 1,386.76 [1,383.07, 1,391.58] | 21.61 [20.96, 24.99] | 1,366.59 [1,362.41, 1,371.10] | 368.40 [352.25, 649.51] | 348.23 [331.72, 629.00] |
| `pixelprune_tile_tau0` | 35 | 160 | 1,386.76 [1,383.07, 1,391.58] | 21.61 [20.96, 24.99] | 1,366.59 [1,362.41, 1,371.10] | 680.60 [548.86, 720.62] | 660.43 [528.41, 699.96] |
| `pixelprune_tile_tau0` | 25 | 160 | 1,386.76 [1,383.07, 1,391.58] | 21.61 [20.96, 24.99] | 1,366.59 [1,362.41, 1,371.10] | 714.89 [549.91, 846.57] | 694.71 [529.31, 825.97] |
| `internvl_resize_adapt_50` | 50 | 160 | 1,018.36 [737.47, 1,032.65] | 0.00 [0.00, 0.00] | 1,018.36 [737.47, 1,032.65] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_50` | 50 | 160 | 1,021.23 [740.92, 1,031.62] | 0.00 [0.00, 0.00] | 1,021.23 [740.92, 1,031.62] | 2.87 [-1.62, 4.86] | 2.87 [-1.62, 4.86] |
| `pixelprune_tile_adapt_50` | 50 | 160 | 1,295.88 [1,223.27, 1,456.08] | 285.72 [283.48, 291.17] | 1,011.78 [938.30, 1,165.89] | 277.52 [202.00, 687.42] | -6.58 [-81.49, 396.72] |
| `pixelprune_tile_tau_50` | 50 | 160 | 1,303.38 [1,217.57, 1,449.46] | 286.18 [283.72, 297.74] | 1,006.51 [934.09, 1,164.23] | 285.02 [199.71, 679.27] | -11.85 [-81.64, 394.03] |
| `clearexit_matched_50` | 50 | 160 | 1,112.15 [822.83, 1,120.22] | 29.67 [29.10, 30.39] | 1,086.63 [795.36, 1,094.47] | 93.78 [80.76, 95.51] | 68.27 [53.62, 69.62] |
| `previt_grad_matched_50` | 50 | 160 | 1,048.79 [758.28, 1,057.86] | 3.03 [2.78, 3.20] | 1,046.10 [755.63, 1,055.19] | 30.43 [15.49, 33.28] | 27.74 [12.67, 30.60] |
| `internvl_resize_adapt_35` | 35 | 160 | 706.16 [670.86, 836.23] | 0.00 [0.00, 0.00] | 706.16 [670.86, 836.23] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_35` | 35 | 160 | 704.27 [671.72, 834.97] | 0.00 [0.00, 0.00] | 704.27 [671.72, 834.97] | -1.89 [-8.81, 8.78] | -1.89 [-8.81, 8.78] |
| `pixelprune_tile_adapt_35` | 35 | 160 | 1,119.35 [1,084.57, 1,169.31] | 281.59 [279.86, 284.87] | 821.19 [805.97, 888.40] | 413.19 [258.95, 503.79] | 115.02 [-24.01, 224.34] |
| `pixelprune_tile_tau_35` | 35 | 160 | 1,121.07 [1,080.58, 1,188.75] | 286.60 [281.85, 296.84] | 831.67 [803.17, 886.90] | 414.91 [251.53, 510.30] | 125.50 [-25.60, 219.32] |
| `clearexit_matched_35` | 35 | 160 | 804.16 [759.53, 943.08] | 29.49 [28.92, 30.98] | 778.65 [734.35, 917.55] | 97.99 [65.09, 126.02] | 72.49 [37.04, 100.57] |
| `previt_grad_matched_35` | 35 | 160 | 716.99 [700.92, 863.42] | 2.91 [2.78, 3.01] | 714.30 [698.19, 860.47] | 10.83 [2.26, 34.94] | 8.14 [-0.43, 32.28] |
| `internvl_resize_adapt_25` | 25 | 160 | 671.88 [541.45, 835.58] | 0.00 [0.00, 0.00] | 671.88 [541.45, 835.58] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `internvl_resize_25` | 25 | 160 | 671.79 [541.03, 837.75] | 0.00 [0.00, 0.00] | 671.79 [541.03, 837.75] | -0.08 [-3.12, 15.15] | -0.08 [-3.12, 15.15] |
| `pixelprune_tile_adapt_25` | 25 | 160 | 1,065.13 [1,031.21, 1,109.17] | 281.78 [279.57, 283.62] | 791.59 [753.72, 830.36] | 393.25 [224.82, 545.70] | 119.72 [-56.36, 266.83] |
| `pixelprune_tile_tau_25` | 25 | 160 | 1,068.56 [1,038.34, 1,104.90] | 281.09 [279.40, 283.47] | 788.18 [758.45, 828.46] | 396.69 [222.22, 539.51] | 116.30 [-53.97, 263.66] |
| `clearexit_matched_25` | 25 | 160 | 800.95 [643.52, 945.32] | 29.38 [28.82, 30.19] | 774.97 [615.68, 920.57] | 129.08 [101.53, 135.58] | 103.10 [73.83, 108.57] |
| `previt_grad_matched_25` | 25 | 160 | 706.57 [561.19, 866.15] | 2.89 [2.79, 3.53] | 703.87 [558.42, 863.42] | 34.69 [18.43, 38.48] | 31.99 [15.74, 35.49] |

### Panel · Qwen3-VL-8B

**Mean in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 151 | 1,807.24 [1,641.46, 1,985.23] | 0.00 [0.00, 0.00] | 1,807.24 [1,641.46, 1,985.23] | 977.70 [875.44, 1,088.20] | 977.70 [875.44, 1,088.20] |
| `full` | 35 | 151 | 1,807.24 [1,641.46, 1,985.23] | 0.00 [0.00, 0.00] | 1,807.24 [1,641.46, 1,985.23] | 1,230.34 [1,105.61, 1,364.89] | 1,230.34 [1,105.61, 1,364.89] |
| `full` | 25 | 151 | 1,807.24 [1,641.46, 1,985.23] | 0.00 [0.00, 0.00] | 1,807.24 [1,641.46, 1,985.23] | 1,376.04 [1,237.10, 1,525.35] | 1,376.04 [1,237.10, 1,525.35] |
| `pixelprune_tau0` | 50 | 160 | 1,375.97 [1,241.13, 1,521.01] | 39.91 [31.85, 48.98] | 1,336.06 [1,201.90, 1,479.53] | 163.60 [-83.65, 393.92] | 123.69 [-130.80, 360.08] |
| `pixelprune_tau0` | 35 | 160 | 1,375.97 [1,241.13, 1,521.01] | 39.91 [31.85, 48.98] | 1,336.06 [1,201.90, 1,479.53] | 562.86 [379.44, 739.95] | 522.95 [333.39, 704.90] |
| `pixelprune_tau0` | 25 | 160 | 1,375.97 [1,241.13, 1,521.01] | 39.91 [31.85, 48.98] | 1,336.06 [1,201.90, 1,479.53] | 785.61 [626.61, 944.35] | 745.70 [582.28, 906.84] |
| `naive_resize_adapt_50` | 50 | 160 | 1,212.37 [1,022.63, 1,423.88] | 0.00 [0.00, 0.00] | 1,212.37 [1,022.63, 1,423.88] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 160 | 1,199.13 [1,009.84, 1,409.81] | 0.00 [0.00, 0.00] | 1,199.13 [1,009.84, 1,409.81] | -13.25 [-18.49, -7.20] | -13.25 [-18.49, -7.20] |
| `pixelprune_adapt_50` | 50 | 160 | 1,057.76 [955.26, 1,166.12] | 289.18 [255.29, 326.39] | 768.58 [687.97, 853.74] | -154.61 [-310.64, -13.22] | -443.80 [-632.77, -274.65] |
| `pixelprune_tau_50` | 50 | 160 | 1,048.67 [946.55, 1,156.17] | 290.13 [256.57, 327.01] | 758.54 [678.47, 843.65] | -163.71 [-320.61, -21.74] | -453.84 [-642.77, -284.52] |
| `clearexit_L8_matched_50` | 50 | 160 | 1,607.19 [1,322.03, 1,926.65] | 21.14 [20.06, 22.25] | 1,586.05 [1,301.09, 1,905.48] | 394.81 [298.80, 502.58] | 373.68 [278.10, 480.92] |
| `previt_grad_matched_50` | 50 | 160 | 1,235.51 [1,036.62, 1,456.78] | 2.27 [2.07, 2.48] | 1,233.24 [1,034.54, 1,454.34] | 23.13 [13.67, 33.83] | 20.87 [11.58, 31.40] |
| `naive_resize_adapt_35` | 35 | 160 | 813.11 [696.37, 943.15] | 0.00 [0.00, 0.00] | 813.11 [696.37, 943.15] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_35` | 35 | 160 | 795.50 [678.66, 925.41] | 0.00 [0.00, 0.00] | 795.50 [678.66, 925.41] | -17.61 [-21.22, -14.04] | -17.61 [-21.22, -14.04] |
| `pixelprune_adapt_35` | 35 | 160 | 941.18 [839.65, 1,050.43] | 288.00 [254.18, 325.10] | 653.18 [575.62, 735.37] | 128.07 [43.45, 208.03] | -159.93 [-268.79, -60.81] |
| `pixelprune_tau_35` | 35 | 160 | 926.10 [823.94, 1,035.72] | 290.37 [256.35, 327.70] | 635.73 [557.64, 719.04] | 112.99 [27.76, 193.33] | -177.38 [-287.03, -77.54] |
| `clearexit_L8_matched_35` | 35 | 160 | 1,302.94 [1,072.71, 1,561.82] | 23.76 [20.32, 29.70] | 1,279.18 [1,048.71, 1,538.18] | 489.83 [376.16, 618.44] | 466.07 [352.38, 594.42] |
| `previt_grad_matched_35` | 35 | 160 | 849.95 [722.89, 991.58] | 2.24 [2.05, 2.46] | 847.71 [720.82, 989.12] | 36.84 [26.47, 48.63] | 34.60 [24.39, 46.20] |
| `naive_resize_adapt_25` | 25 | 160 | 590.36 [510.89, 678.45] | 0.00 [0.00, 0.00] | 590.36 [510.89, 678.45] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_25` | 25 | 160 | 565.37 [486.28, 653.40] | 0.00 [0.00, 0.00] | 565.37 [486.28, 653.40] | -25.00 [-28.26, -21.85] | -25.00 [-28.26, -21.85] |
| `pixelprune_adapt_25` | 25 | 160 | 859.30 [753.66, 971.62] | 288.33 [253.98, 326.00] | 570.97 [490.31, 656.04] | 268.93 [200.87, 340.68] | -19.39 [-97.13, 58.62] |
| `pixelprune_tau_25` | 25 | 160 | 837.41 [729.90, 952.66] | 291.20 [256.54, 329.17] | 546.21 [464.12, 633.83] | 247.05 [177.88, 320.28] | -44.15 [-123.02, 34.32] |
| `clearexit_L8_matched_25` | 25 | 160 | 1,125.58 [922.44, 1,353.43] | 22.69 [20.47, 26.11] | 1,102.89 [900.20, 1,330.14] | 535.22 [411.46, 674.70] | 512.52 [389.38, 651.82] |
| `previt_grad_matched_25` | 25 | 160 | 639.44 [547.81, 741.86] | 2.34 [2.09, 2.65] | 637.10 [545.70, 739.27] | 49.08 [36.62, 63.13] | 46.73 [34.42, 60.62] |

**Median in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 151 | 558.69 [405.27, 1,311.57] | 0.00 [0.00, 0.00] | 558.69 [405.27, 1,311.57] | 222.59 [116.18, 663.32] | 222.59 [116.18, 663.32] |
| `full` | 35 | 151 | 558.69 [405.27, 1,311.57] | 0.00 [0.00, 0.00] | 558.69 [405.27, 1,311.57] | 305.51 [195.30, 856.69] | 305.51 [195.30, 856.69] |
| `full` | 25 | 151 | 558.69 [405.27, 1,311.57] | 0.00 [0.00, 0.00] | 558.69 [405.27, 1,311.57] | 345.95 [199.58, 947.95] | 345.95 [199.58, 947.95] |
| `pixelprune_tau0` | 50 | 160 | 598.30 [442.31, 837.91] | 16.51 [8.46, 28.67] | 568.95 [424.91, 817.20] | -7.45 [-473.72, 229.01] | -36.81 [-495.34, 219.74] |
| `pixelprune_tau0` | 35 | 160 | 598.30 [442.31, 837.91] | 16.51 [8.46, 28.67] | 568.95 [424.91, 817.20] | 173.85 [-127.56, 333.65] | 144.49 [-154.71, 313.32] |
| `pixelprune_tau0` | 25 | 160 | 598.30 [442.31, 837.91] | 16.51 [8.46, 28.67] | 568.95 [424.91, 817.20] | 248.42 [79.75, 424.25] | 219.06 [61.69, 397.77] |
| `naive_resize_adapt_50` | 50 | 160 | 605.75 [312.43, 1,114.38] | 0.00 [0.00, 0.00] | 605.75 [312.43, 1,114.38] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 160 | 574.94 [326.65, 1,113.27] | 0.00 [0.00, 0.00] | 574.94 [326.65, 1,113.27] | -30.81 [-34.29, 73.50] | -30.81 [-34.29, 73.50] |
| `pixelprune_adapt_50` | 50 | 160 | 575.70 [426.39, 835.00] | 181.78 [87.49, 322.70] | 403.92 [335.56, 475.61] | -30.06 [-375.36, 151.89] | -201.84 [-658.67, 40.83] |
| `pixelprune_tau_50` | 50 | 160 | 576.42 [423.89, 829.57] | 183.56 [84.52, 322.45] | 401.90 [334.06, 473.85] | -29.33 [-373.50, 153.66] | -203.85 [-654.38, 37.43] |
| `clearexit_L8_matched_50` | 50 | 160 | 724.19 [363.38, 1,395.87] | 25.49 [22.43, 26.27] | 695.00 [342.59, 1,368.50] | 118.44 [48.64, 281.42] | 89.25 [27.10, 254.88] |
| `previt_grad_matched_50` | 50 | 160 | 607.03 [316.29, 1,129.80] | 1.88 [1.55, 2.17] | 605.30 [314.84, 1,127.62] | 1.28 [-8.36, 17.83] | -0.45 [-10.05, 15.63] |
| `naive_resize_adapt_35` | 35 | 160 | 424.45 [237.24, 757.78] | 0.00 [0.00, 0.00] | 424.45 [237.24, 757.78] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_35` | 35 | 160 | 415.01 [223.35, 760.03] | 0.00 [0.00, 0.00] | 415.01 [223.35, 760.03] | -9.44 [-22.16, 5.67] | -9.44 [-22.16, 5.67] |
| `pixelprune_adapt_35` | 35 | 160 | 474.96 [356.78, 656.80] | 179.54 [85.45, 323.69] | 287.41 [246.52, 313.60] | 50.50 [-127.79, 198.04] | -137.04 [-461.09, 31.21] |
| `pixelprune_tau_35` | 35 | 160 | 477.50 [356.45, 621.83] | 180.34 [83.74, 321.16] | 266.92 [233.12, 311.47] | 53.05 [-154.55, 187.23] | -157.54 [-467.20, 12.39] |
| `clearexit_L8_matched_35` | 35 | 160 | 579.59 [297.52, 1,105.38] | 25.85 [22.74, 26.60] | 551.61 [277.06, 1,079.11] | 155.14 [57.83, 344.61] | 127.16 [36.79, 317.87] |
| `previt_grad_matched_35` | 35 | 160 | 442.16 [249.65, 785.82] | 1.96 [1.60, 2.17] | 440.37 [248.08, 783.73] | 17.71 [6.57, 29.89] | 15.92 [4.98, 27.69] |
| `naive_resize_adapt_25` | 25 | 160 | 349.89 [208.23, 542.38] | 0.00 [0.00, 0.00] | 349.89 [208.23, 542.38] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_25` | 25 | 160 | 353.32 [193.87, 537.99] | 0.00 [0.00, 0.00] | 353.32 [193.87, 537.99] | 3.43 [-16.77, 5.44] | 3.43 [-16.77, 5.44] |
| `pixelprune_adapt_25` | 25 | 160 | 465.40 [324.85, 618.26] | 178.79 [84.30, 319.72] | 276.65 [237.53, 288.37] | 115.52 [59.23, 237.97] | -73.24 [-255.55, 58.44] |
| `pixelprune_tau_25` | 25 | 160 | 459.11 [309.68, 557.71] | 179.21 [83.00, 321.21] | 224.27 [194.91, 239.17] | 109.22 [2.37, 210.14] | -125.61 [-311.05, 9.56] |
| `clearexit_L8_matched_25` | 25 | 160 | 533.80 [268.81, 910.19] | 25.84 [23.53, 26.60] | 505.40 [249.26, 883.12] | 183.91 [60.06, 370.92] | 155.51 [36.67, 344.12] |
| `previt_grad_matched_25` | 25 | 160 | 374.73 [211.75, 575.43] | 1.94 [1.71, 2.19] | 372.96 [210.32, 573.27] | 24.84 [2.40, 36.81] | 23.07 [0.90, 34.61] |

**P95 in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `full` | 50 | 151 | 5,679.69 [4,269.47, 7,299.61] | 0.00 [0.00, 0.00] | 5,679.69 [4,269.47, 7,299.61] | 3,324.15 [2,410.54, 4,356.28] | 3,324.15 [2,410.54, 4,356.28] |
| `full` | 35 | 151 | 5,679.69 [4,269.47, 7,299.61] | 0.00 [0.00, 0.00] | 5,679.69 [4,269.47, 7,299.61] | 4,084.03 [3,016.66, 5,365.58] | 4,084.03 [3,016.66, 5,365.58] |
| `full` | 25 | 151 | 5,679.69 [4,269.47, 7,299.61] | 0.00 [0.00, 0.00] | 5,679.69 [4,269.47, 7,299.61] | 4,599.21 [3,419.11, 5,958.62] | 4,599.21 [3,419.11, 5,958.62] |
| `pixelprune_tau0` | 50 | 160 | 4,125.11 [3,388.62, 5,573.20] | 279.69 [95.15, 288.54] | 4,078.36 [3,101.29, 5,454.14] | -3,452.99 [-4,175.20, 2,414.54] | -3,499.74 [-4,455.48, 2,307.49] |
| `pixelprune_tau0` | 35 | 160 | 4,125.11 [3,388.62, 5,573.20] | 279.69 [95.15, 288.54] | 4,078.36 [3,101.29, 5,454.14] | -566.18 [-1,290.42, 3,511.55] | -612.93 [-1,568.63, 3,390.14] |
| `pixelprune_tau0` | 25 | 160 | 4,125.11 [3,388.62, 5,573.20] | 279.69 [95.15, 288.54] | 4,078.36 [3,101.29, 5,454.14] | 885.69 [162.67, 4,126.99] | 838.95 [-117.75, 4,006.66] |
| `naive_resize_adapt_50` | 50 | 160 | 7,578.10 [2,667.77, 7,612.72] | 0.00 [0.00, 0.00] | 7,578.10 [2,667.77, 7,612.72] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_50` | 50 | 160 | 7,542.65 [2,658.27, 7,612.16] | 0.00 [0.00, 0.00] | 7,542.65 [2,658.27, 7,612.16] | -35.45 [-119.16, 15.23] | -35.45 [-119.16, 15.23] |
| `pixelprune_adapt_50` | 50 | 160 | 3,342.20 [2,983.92, 3,548.19] | 1,440.62 [666.32, 1,462.82] | 2,296.13 [1,882.45, 2,753.39] | -4,235.90 [-4,450.38, 390.91] | -5,281.97 [-5,587.54, -415.30] |
| `pixelprune_tau_50` | 50 | 160 | 3,312.65 [2,975.12, 3,544.00] | 1,437.87 [680.08, 1,449.39] | 2,282.01 [1,862.59, 2,777.55] | -4,265.45 [-4,456.53, 416.70] | -5,296.09 [-5,625.40, -425.70] |
| `clearexit_L8_matched_50` | 50 | 160 | 11,008.56 [3,496.35, 11,205.83] | 43.56 [33.95, 44.08] | 10,964.99 [3,462.47, 11,161.32] | 3,430.46 [828.58, 3,606.51] | 3,386.89 [794.70, 3,562.00] |
| `previt_grad_matched_50` | 50 | 160 | 7,840.22 [2,677.27, 7,959.62] | 8.56 [4.47, 8.61] | 7,831.60 [2,672.80, 7,950.95] | 262.12 [13.20, 355.25] | 253.50 [9.11, 346.61] |
| `naive_resize_adapt_35` | 35 | 160 | 4,691.29 [1,720.08, 4,758.92] | 0.00 [0.00, 0.00] | 4,691.29 [1,720.08, 4,758.92] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_35` | 35 | 160 | 4,687.72 [1,719.97, 4,741.24] | 0.00 [0.00, 0.00] | 4,687.72 [1,719.97, 4,741.24] | -3.57 [-87.71, 20.96] | -3.57 [-87.71, 20.96] |
| `pixelprune_adapt_35` | 35 | 160 | 3,226.90 [2,420.71, 3,564.30] | 1,432.58 [686.07, 1,464.92] | 2,073.08 [1,748.47, 2,343.60] | -1,464.39 [-1,621.46, 1,148.15] | -2,618.21 [-2,869.37, 172.15] |
| `pixelprune_tau_35` | 35 | 160 | 3,226.46 [2,401.31, 3,512.02] | 1,444.49 [701.71, 1,463.97] | 2,058.52 [1,737.36, 2,343.99] | -1,464.83 [-1,707.73, 1,158.32] | -2,632.76 [-2,880.04, 177.25] |
| `clearexit_L8_matched_35` | 35 | 160 | 8,949.50 [2,958.02, 8,985.34] | 43.71 [33.80, 44.46] | 8,905.04 [2,712.69, 8,941.29] | 4,258.21 [1,134.38, 4,283.23] | 4,213.75 [992.62, 4,239.02] |
| `previt_grad_matched_35` | 35 | 160 | 5,098.81 [1,759.66, 5,130.22] | 8.48 [4.44, 8.58] | 5,090.33 [1,755.22, 5,121.64] | 407.52 [32.80, 409.75] | 399.05 [28.13, 401.20] |
| `naive_resize_adapt_25` | 25 | 160 | 3,239.41 [1,208.82, 3,256.75] | 0.00 [0.00, 0.00] | 3,239.41 [1,208.82, 3,256.75] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `naive_resize_25` | 25 | 160 | 3,166.09 [1,196.09, 3,252.45] | 0.00 [0.00, 0.00] | 3,166.09 [1,196.09, 3,252.45] | -73.32 [-83.93, 5.40] | -73.32 [-83.93, 5.40] |
| `pixelprune_adapt_25` | 25 | 160 | 3,133.35 [2,426.90, 3,514.22] | 1,442.76 [665.98, 1,466.03] | 2,025.68 [1,589.05, 2,214.91] | -106.06 [-199.09, 1,782.07] | -1,213.73 [-1,548.30, 725.08] |
| `pixelprune_tau_25` | 25 | 160 | 3,217.16 [2,381.73, 3,524.49] | 1,458.69 [677.22, 1,474.39] | 2,045.42 [1,624.70, 2,192.25] | -22.26 [-148.33, 1,809.83] | -1,193.99 [-1,544.07, 715.89] |
| `clearexit_L8_matched_25` | 25 | 160 | 7,796.95 [2,373.31, 7,897.20] | 43.94 [34.20, 44.82] | 7,752.32 [2,340.05, 7,852.42] | 4,557.53 [1,164.49, 4,650.16] | 4,512.91 [1,131.23, 4,605.38] |
| `previt_grad_matched_25` | 25 | 160 | 3,693.62 [1,280.83, 3,724.06] | 8.54 [4.68, 8.59] | 3,684.95 [1,276.26, 3,715.48] | 454.21 [77.88, 468.30] | 445.54 [73.22, 459.73] |

### Unseen high-resolution DocVQA · Qwen3-VL-4B · 48 panel + 22 extra

**Mean in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `naive_resize_adapt_50` | 50 | 70 | 1,825.54 [1,485.20, 2,204.18] | 0.00 [0.00, 0.00] | 1,825.54 [1,485.20, 2,204.18] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `pixelprune_adapt_50` | 50 | 70 | 1,739.27 [1,529.79, 1,966.50] | 658.30 [569.91, 756.48] | 1,080.97 [941.60, 1,232.35] | -86.27 [-292.76, 106.50] | -744.57 [-1,039.47, -474.78] |

**Median in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `naive_resize_adapt_50` | 50 | 70 | 1,039.96 [887.38, 1,506.72] | 0.00 [0.00, 0.00] | 1,039.96 [887.38, 1,506.72] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `pixelprune_adapt_50` | 50 | 70 | 1,372.39 [1,260.27, 1,612.40] | 443.45 [410.74, 581.04] | 892.42 [708.17, 1,136.39] | 332.43 [-81.62, 548.20] | -147.54 [-566.99, 113.86] |

**P95 in milliseconds**

| Arm | Resize budget % | Paired n | Measured | Selector removed | Selector-free | Measured Δ to resize | Selector-free Δ to resize |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `naive_resize_adapt_50` | 50 | 70 | 5,308.76 [5,231.82, 5,337.71] | 0.00 [0.00, 0.00] | 5,308.76 [5,231.82, 5,337.71] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| `pixelprune_adapt_50` | 50 | 70 | 3,429.16 [3,057.13, 4,067.82] | 1,537.16 [1,520.98, 1,547.62] | 2,083.82 [1,817.10, 2,535.39] | -1,879.60 [-2,187.32, -1,084.96] | -3,224.95 [-3,506.72, -2,209.16] |

## Reproduction

From the project root, run the command below. The optional `-o` accepts the designated Markdown path. The JSON contains unrounded estimates, paired intervals, the per-page failure scores, input digests and source-code digests.

```sh
python3 exp_v2/compute_rebuttal_offline.py
```

[Machine-readable audit](rebuttal_offline_stats.json) · [Audit script](../../exp_v2/compute_rebuttal_offline.py) · [Published paper tables](master_paper_tables.json) · [Shield run summary](clearexit-v2-shield-01/summary_shield.md)
