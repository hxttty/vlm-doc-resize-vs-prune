# ClearExit master paper tables

## Executive summary

- Shield reconciles 23,148 scheduled cells, 21,649 live attempts, 1,499 shared observations and 0 unexpected errors. 9 DocVQA requests ran out of memory in p4/matrix/full, at native N 16,170–16,280.
- On official OCRBench (1,000 prompts), correct counts are full 839, adaptive resize 827, adaptive PixelPrune 830, raw PixelPrune 785. Adaptive minus raw PixelPrune is +4.50 pp [95% CI +3.01, +6.05], Holm p=4.88662e-08. The native-bypass stratum accounts for 43 net additional correct answers. On 123 above-floor, underfilled prompts the difference is +1.63 pp [95% CI -2.40, +5.69] and +2.27 ms.
- At 25% versus 50% adaptive resize, Qwen3-VL-4B moves from 0.8651 to 0.8901 (+2.50 pp [95% CI -0.43, +5.81]). Qwen3-VL-8B moves from 0.8926 to 0.8960 (+0.34 pp [95% CI -2.28, +3.07]). InternVL3-8B moves from 0.8599 to 0.7604 (-9.95 pp [95% CI -15.41, -4.60]). For Qwen3-VL-4B and Qwen3-VL-8B, realized K changes on 116 pages and floor binding rises from 44 to 77.
- The first 5% crossing and last plateau K are Qwen3-VL-4B B=1 at 288/256, Qwen3-VL-4B B=2 at 128/96, Qwen3-VL-4B B=4 at 64/32, InternVL3-8B B=1 at 96/64, Qwen3-VL-8B B=1 at 96/64.
- All 24 reference RGB hashes match. Final-output patch-first rank-1 AUROC is Qwen3-VL-4B 0.664, InternVL3-8B 0.705, Qwen3-VL-8B 0.640. At Qwen4 block 5, raw AUROC is 0.892 patch-first and 0.044 group-mean-first. Qwen4 effective rank and the two 8B rank-2/4 trajectories were not logged.
- On all 70 unseen high-N DocVQA pages, adaptive PixelPrune p95 E2E is 3429.16 ms.

## Reading the tables

- Scores and score differences are on a 0–1 scale. The executive summary converts differences to percentage points. Times are milliseconds. Descriptive mean and p95 use successful observations. P95 and CI quantiles use linear interpolation.
- Pointwise two-sided 95% percentile intervals use 10,000 paired draws with replacement. The same resampled units feed all arms of a contrast. Official OCRBench resamples image clusters and retains their questions. The matrix preserves sample size in all five page strata. Other diagnostics preserve represented strata. Discovery resamples RGB images within task.
- Two-sided exact McNemar tests condition on discordant prompts for binary two-arm score comparisons. The JSON includes the exact rational p-value. Fractional scores, factorial interactions and latency use a two-sided, null-centered bootstrap test with the plus-one correction. The smallest Monte Carlo p is 1/10001. Zero discordances give McNemar p=1. The JSON also gives Holm-adjusted bootstrap p-values for the same families and endpoints.
- Holm adjustment is step-down over all tests in each named family, separately for each endpoint. The OCRBench primary family contains all requested contrasts. Matrix primary pools models, budgets and both interaction contrasts. Confidence intervals are pointwise. The 10,000-draw intervals are Monte Carlo estimates. The tables print their computed endpoints at full precision.
- E2E TTFT measures decoded RGB input through synchronized first-token logits. Model TTFT excludes CPU preparation. Repeat scores and shared observations have their saved provenance. Full-arm OOMs contribute to coverage and failure counts.

## Contents

1. [Run and provenance audit](#audit)
2. [Roofline prefill knees](#roofline)
3. [Independent glyph-mask layer trajectories](#glyph)
4. [Official PixelPrune calibration and selector timing](#calibration)
5. [Official 1,000-prompt OCRBench confirmation](#ocrbench)
6. [Unseen three-model, three-budget panel](#matrix)
7. [Complete unseen high-resolution DocVQA tail](#tail)
8. [Controlled diagnostics, attribution and live controller](#diagnostics)
9. [Legacy discovery cohorts](#discovery)

<a id="audit"></a>

## 1. Run and provenance audit

### Archived runs

| Run | Status | Files | Scheduled | Attempted | Shared | Scored | OOMs | Unexpected errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit-v2-night-01 | failed | 322 | 27420 | 27420 | 0 | 27415 | 5 | 0 |
| clearexit-v2-addon-01 | completed | 305 | 13320 | 13320 | 0 | 13320 | 0 | 0 |
| clearexit-v2-litmus-01 | completed | 157 | 6300 | 6300 | 0 | 6300 | 0 | 0 |
| clearexit-v2-shield-01 | completed | 319 | 23148 | 21649 | 1499 | 23139 | 9 | 0 |

### Totals across runs

| Scheduled | Attempted | Shared | Scored | Failed | OOMs | Unexpected errors |
| --- | --- | --- | --- | --- | --- | --- |
| 70188 | 68689 | 1499 | 70174 | 14 | 14 | 0 |

Scheduled counts are prediction cells, including shared clocks and first-token repeats. Calibration, roofline microbenchmarks and glyph probes have separate denominators. Night’s wrapper recorded a failed exit. Its Qwen8 stage is partial. Shield’s outer process exited successfully and its internal p4 status includes the caught OOMs.

### Shield parts reconciled to status logs

| Part | Status | Scheduled | Attempted | Shared | Skipped | Failed | OOMs | Unexpected errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p0 | complete | 32 | 32 | 0 | 0 | 0 | 0 | 0 |
| p1 | complete | 9000 | 9000 | 0 | 0 | 0 | 0 | 0 |
| p2 | complete | 4900 | 4307 | 593 | 0 | 0 | 0 | 0 |
| p3 | complete | 5120 | 4646 | 474 | 0 | 0 | 0 | 0 |
| p4 | complete_with_errors | 4096 | 3664 | 432 | 0 | 9 | 9 | 0 |

### Prediction counts by archived stage and dataset

| Run | Stage | Cohort | Scheduled | Scored | Shared | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| clearexit-v2-addon-01 | qwen3_4b_ewsg_iso | ChartQA | 600 | 600 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_ewsg_iso | DocVQA | 600 | 600 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_ewsg_iso | OCRBench | 1200 | 1200 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_plateau_fair | CV-Bench-Count | 480 | 480 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_plateau_fair | ChartQA | 800 | 800 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_plateau_fair | DocVQA | 800 | 800 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_plateau_fair | MMBench | 800 | 800 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_plateau_fair | OCRBench | 1600 | 1600 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_plateau_fair | TextVQA | 800 | 800 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_sensitivity | ChartQA | 800 | 800 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_sensitivity | DocVQA | 800 | 800 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_4b_sensitivity | OCRBench | 1600 | 1600 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_8b_adapt | ChartQA | 480 | 480 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_8b_adapt | DocVQA | 480 | 480 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_8b_adapt | MMBench | 480 | 480 | 0 | 0 |
| clearexit-v2-addon-01 | qwen3_8b_adapt | OCRBench | 1000 | 1000 | 0 | 0 |
| clearexit-v2-litmus-01 | qwen3_4b_ablation | DocVQA | 100 | 100 | 0 | 0 |
| clearexit-v2-litmus-01 | qwen3_4b_ablation | OCRBench | 200 | 200 | 0 | 0 |
| clearexit-v2-litmus-01 | qwen3_4b_main | ChartQA | 1200 | 1200 | 0 | 0 |
| clearexit-v2-litmus-01 | qwen3_4b_main | DocVQA | 1200 | 1200 | 0 | 0 |
| clearexit-v2-litmus-01 | qwen3_4b_main | OCRBench | 2400 | 2400 | 0 | 0 |
| clearexit-v2-litmus-01 | qwen3_4b_main | TextVQA | 1200 | 1200 | 0 | 0 |
| clearexit-v2-night-01 | internvl3_8b | ChartQA | 700 | 700 | 0 | 0 |
| clearexit-v2-night-01 | internvl3_8b | DocVQA | 700 | 700 | 0 | 0 |
| clearexit-v2-night-01 | internvl3_8b | MMBench | 700 | 700 | 0 | 0 |
| clearexit-v2-night-01 | internvl3_8b | OCRBench | 1400 | 1400 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_ablation | ChartQA | 800 | 800 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_ablation | DocVQA | 800 | 800 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_ablation | OCRBench | 1600 | 1600 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_main | CV-Bench-Count | 1440 | 1440 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_main | ChartQA | 2400 | 2400 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_main | DocVQA | 2400 | 2400 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_main | MMBench | 2400 | 2400 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_main | OCRBench | 4800 | 4800 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_4b_main | TextVQA | 2400 | 2400 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_8b | ChartQA | 960 | 960 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_8b | DocVQA | 960 | 958 | 0 | 2 |
| clearexit-v2-night-01 | qwen3_8b | MMBench | 960 | 960 | 0 | 0 |
| clearexit-v2-night-01 | qwen3_8b | OCRBench | 2000 | 1997 | 0 | 3 |
| clearexit-v2-shield-01 | p0 | legacy | 32 | 32 | 0 | 0 |
| clearexit-v2-shield-01 | p1 | ocrbench | 9000 | 9000 | 0 | 0 |
| clearexit-v2-shield-01 | p2 | controller | 480 | 480 | 401 | 0 |
| clearexit-v2-shield-01 | p2 | controller_repeats | 288 | 288 | 0 | 0 |
| clearexit-v2-shield-01 | p2 | factorial | 512 | 512 | 0 | 0 |
| clearexit-v2-shield-01 | p2 | geo_paired | 160 | 160 | 0 | 0 |
| clearexit-v2-shield-01 | p2 | matrix | 3200 | 3200 | 192 | 0 |
| clearexit-v2-shield-01 | p2 | pixel_k_replay | 128 | 128 | 0 | 0 |
| clearexit-v2-shield-01 | p2 | tail | 132 | 132 | 0 | 0 |
| clearexit-v2-shield-01 | p3 | attribution | 1152 | 1152 | 0 | 0 |
| clearexit-v2-shield-01 | p3 | controller | 480 | 480 | 474 | 0 |
| clearexit-v2-shield-01 | p3 | controller_repeats | 288 | 288 | 0 | 0 |
| clearexit-v2-shield-01 | p3 | matrix | 3200 | 3200 | 0 | 0 |
| clearexit-v2-shield-01 | p4 | controller | 480 | 480 | 432 | 0 |
| clearexit-v2-shield-01 | p4 | controller_repeats | 288 | 288 | 0 | 0 |
| clearexit-v2-shield-01 | p4 | matrix | 3200 | 3191 | 0 | 9 |
| clearexit-v2-shield-01 | p4 | pixel_k_replay | 128 | 128 | 0 | 0 |

### Software, hardware and model identity

| Run | Stage | Model | Revision | Processor | Torch | Transformers | Cuda | Gpu | Dtype | Backend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| night | internvl3_8b | OpenGVLab/InternVL3-8B-hf | — | InternVLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| night | qwen3_4b_ablation | Qwen/Qwen3-VL-4B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| night | qwen3_4b_main | Qwen/Qwen3-VL-4B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| night | qwen3_8b | Qwen/Qwen3-VL-8B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| addon | qwen3_4b_ewsg_iso | Qwen/Qwen3-VL-4B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| addon | qwen3_4b_plateau_fair | Qwen/Qwen3-VL-4B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| addon | qwen3_4b_sensitivity | Qwen/Qwen3-VL-4B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| addon | qwen3_8b_adapt | Qwen/Qwen3-VL-8B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| litmus | qwen3_4b_ablation | Qwen/Qwen3-VL-4B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| litmus | qwen3_4b_main | Qwen/Qwen3-VL-4B-Instruct | — | Qwen3VLProcessor | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | torch.bfloat16 | sdpa |
| shield | prospective | Qwen/Qwen3-VL-4B-Instruct | ebb281ec70b05090aa6165b016eac8ec08e71b17 | — | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | bfloat16 | FLASH_ATTENTION |
| shield | prospective | OpenGVLab/InternVL3-8B-hf | 259a3b64a14623c0ec91a045cb43f7c5af5fa6af | — | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | bfloat16 | FLASH_ATTENTION |
| shield | prospective | Qwen/Qwen3-VL-8B-Instruct | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b | — | 2.11.0+cu128 | 5.26.0 | 12.8 | NVIDIA L4 | bfloat16 | FLASH_ATTENTION |

Discovery configurations record null model revisions. Shield pins each processor to the matching model commit. Full environment records, source snapshots, dataset fingerprints and input digests are in the JSON provenance.

### Shield execution settings

| Setting | Value |
| --- | --- |
| run_id | clearexit-v2-shield-01 |
| torch | 2.11.0+cu128 |
| transformers | 5.26.0 |
| cuda | 12.8 |
| gpu | NVIDIA L4 |
| dtype | bfloat16 |
| cpu_threads | 4 |
| cpu_interop_threads | 4 |
| sdpa_backend | FLASH_ATTENTION |
| decode_limit | 32 |
| seed | 42 |
| git_commit | 1e9f01d0ed6450540e303c618a686836ee6b6151 |
| git_commit_source | source snapshot |
| source_snapshot_commit | 1e9f01d0ed6450540e303c618a686836ee6b6151 |
| code_sha256 | 0d2a500bb92e4a6884cdb306309fabb5758010cc42912345746db68965bbcea1 |
| vendor_commit | 8d347eb1bdec92c5991057e75d424ecc1ecfe53e |
| vendor_code_sha256 | a21c715ae82e9c1e6c8ce352cde0412ac13c8db8f9d9af06e85ae148f9af0daa |

### Full-logit and cached-step parity

| Model | Mode | K | Tiles | Prefill error | Cached error |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | keep_all | 216 | — | 0 | 0 |
| Qwen3-VL-4B | pruned | 108 | — | 0 | 0 |
| InternVL3-8B | keep_all | 768 | 3 | 0 | 0 |
| Qwen3-VL-8B | keep_all | 216 | — | 0 | 0 |
| Qwen3-VL-8B | pruned | 108 | — | 0 | 0 |

### Individual OOMs across the four runs

| Run | Stage | Cohort | Page | Dataset | Native N | Width × height (px) | Arm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| night | qwen3_8b | DocVQA | DocVQA/1778 | DocVQA | 16280 | — | full |
| night | qwen3_8b | DocVQA | DocVQA/2024 | DocVQA | 16280 | — | full |
| night | qwen3_8b | OCRBench | OCRBench/704 | OCRBench | 16264 | — | full |
| night | qwen3_8b | OCRBench | OCRBench/658 | OCRBench | 16168 | — | full |
| night | qwen3_8b | OCRBench | OCRBench/738 | OCRBench | 16264 | — | full |
| shield | p4 | matrix | DocVQA/2999 | DocVQA | 16240 | 5338 × 6880 | full |
| shield | p4 | matrix | DocVQA/3278 | DocVQA | 16170 | 5371 × 7171 | full |
| shield | p4 | matrix | DocVQA/3012 | DocVQA | 16280 | 5367 × 7184 | full |
| shield | p4 | matrix | DocVQA/393 | DocVQA | 16240 | 6911 × 5378 | full |
| shield | p4 | matrix | DocVQA/430 | DocVQA | 16240 | 6921 × 5392 | full |
| shield | p4 | matrix | DocVQA/384 | DocVQA | 16240 | 6913 × 5382 | full |
| shield | p4 | matrix | DocVQA/551 | DocVQA | 16240 | 6915 × 5386 | full |
| shield | p4 | matrix | DocVQA/2995 | DocVQA | 16280 | 5313 × 7150 | full |
| shield | p4 | matrix | DocVQA/412 | DocVQA | 16240 | 6913 × 5382 | full |

### Qwen8 matrix completion by arm

| Arm | Scored n | Scheduled | Failed |
| --- | --- | --- | --- |
| clearexit_L8_matched_25 | 160 | 160 | 0 |
| clearexit_L8_matched_35 | 160 | 160 | 0 |
| clearexit_L8_matched_50 | 160 | 160 | 0 |
| full | 151 | 160 | 9 |
| naive_resize_25 | 160 | 160 | 0 |
| naive_resize_35 | 160 | 160 | 0 |
| naive_resize_50 | 160 | 160 | 0 |
| naive_resize_adapt_25 | 160 | 160 | 0 |
| naive_resize_adapt_35 | 160 | 160 | 0 |
| naive_resize_adapt_50 | 160 | 160 | 0 |
| pixelprune_adapt_25 | 160 | 160 | 0 |
| pixelprune_adapt_35 | 160 | 160 | 0 |
| pixelprune_adapt_50 | 160 | 160 | 0 |
| pixelprune_tau0 | 160 | 160 | 0 |
| pixelprune_tau_25 | 160 | 160 | 0 |
| pixelprune_tau_35 | 160 | 160 | 0 |
| pixelprune_tau_50 | 160 | 160 | 0 |
| previt_grad_matched_25 | 160 | 160 | 0 |
| previt_grad_matched_35 | 160 | 160 | 0 |
| previt_grad_matched_50 | 160 | 160 | 0 |

### GeoPrune replay against the archived night prediction

| Dataset | Scored n | Prediction | Score | Original tokens | Kept tokens | Generated tokens |
| --- | --- | --- | --- | --- | --- | --- |
| all | 32 | 32 | 32 | 32 | 32 | 32 |
| DocVQA | 8 | 8 | 8 | 8 | 8 | 8 |
| ChartQA | 8 | 8 | 8 | 8 | 8 | 8 |
| OCRBench | 8 | 8 | 8 | 8 | 8 | 8 |
| TextVQA | 8 | 8 | 8 | 8 | 8 | 8 |


<a id="roofline"></a>

## 2. Roofline prefill knees

Figure 1 uses decoder-prefill medians. The knee is the first sampled K exceeding 1.05 × the K=32 median at the same batch size. Last plateau K is the immediately preceding sampled K.

### First 5% crossing

| Model | B | Baseline median ms | Threshold ms | Last plateau K | Knee K |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 1 | 65.20576095581055 | 68.46604900360107 | 256 | 288 |
| Qwen3-VL-4B | 2 | 66.29785537719727 | 69.61274814605713 | 96 | 128 |
| Qwen3-VL-4B | 4 | 69.47174453735352 | 72.9453317642212 | 32 | 64 |
| InternVL3-8B | 1 | 70.55871963500977 | 74.08665561676025 | 64 | 96 |
| Qwen3-VL-8B | 1 | 80.17407989501953 | 84.1827838897705 | 64 | 96 |

### Figure 1 data

| Model | Batch size | K | Median ms | L text | Warmup | Iterations |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 1 | 32 | 65.20576095581055 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 64 | 64.92006301879883 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 96 | 65.84473419189453 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 128 | 65.77971267700195 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 160 | 66.07923126220703 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 192 | 67.73248291015625 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 224 | 67.54713439941406 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 256 | 68.08832168579102 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 288 | 69.74720001220703 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 320 | 70.39334487915039 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 352 | 84.32947158813477 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 384 | 85.90796661376953 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 448 | 90.24716567993164 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 512 | 115.94291305541992 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 640 | 127.2908821105957 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 768 | 155.38227081298828 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 896 | 186.1334991455078 | 40 | 3 | 10 |
| Qwen3-VL-4B | 1 | 1024 | 185.5872039794922 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 32 | 66.29785537719727 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 64 | 67.94854354858398 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 96 | 68.2716178894043 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 128 | 70.03289413452148 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 160 | 85.78252792358398 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 192 | 90.45913696289062 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 224 | 115.91270065307617 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 256 | 117.16147232055664 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 288 | 128.19251251220703 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 320 | 133.71084594726562 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 352 | 139.80570220947266 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 384 | 163.72940826416016 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 448 | 195.2696304321289 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 512 | 190.935546875 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 640 | 266.89585876464844 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 768 | 273.73875427246094 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 896 | 320.4090881347656 | 40 | 3 | 10 |
| Qwen3-VL-4B | 2 | 1024 | 359.71533203125 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 32 | 69.47174453735352 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 64 | 89.60818862915039 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 96 | 120.50944137573242 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 128 | 131.94649505615234 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 160 | 143.0978546142578 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 192 | 191.17670440673828 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 224 | 188.0447998046875 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 256 | 202.0193328857422 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 288 | 260.17535400390625 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 320 | 253.538818359375 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 352 | 264.98150634765625 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 384 | 273.9532928466797 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 448 | 324.43597412109375 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 512 | 361.1796569824219 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 640 | 446.7491912841797 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 768 | 541.6873168945312 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 896 | 641.3547668457031 | 40 | 3 | 10 |
| Qwen3-VL-4B | 4 | 1024 | 717.7011413574219 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 32 | 70.55871963500977 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 64 | 72.83148574829102 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 96 | 88.5324821472168 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 128 | 94.26739120483398 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 160 | 101.49580764770508 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 192 | 103.46905517578125 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 224 | 127.74911880493164 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 256 | 132.5675506591797 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 288 | 136.76748657226562 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 320 | 140.46361541748047 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 352 | 176.84889221191406 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 384 | 183.70816040039062 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 448 | 193.46533966064453 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 512 | 209.18067169189453 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 640 | 240.55706024169922 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 768 | 273.4576721191406 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 896 | 290.1007385253906 | 40 | 3 | 10 |
| InternVL3-8B | 1 | 1024 | 340.2859649658203 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 32 | 80.17407989501953 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 64 | 81.84832000732422 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 96 | 95.07430267333984 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 128 | 102.11737442016602 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 160 | 114.70899200439453 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 192 | 120.163330078125 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 224 | 153.4228515625 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 256 | 160.19251251220703 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 288 | 167.20178985595703 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 320 | 172.8573455810547 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 352 | 202.99366760253906 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 384 | 212.28492736816406 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 448 | 215.42092895507812 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 512 | 254.58585357666016 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 640 | 257.85496520996094 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 768 | 274.03314208984375 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 896 | 327.80389404296875 | 40 | 3 | 10 |
| Qwen3-VL-8B | 1 | 1024 | 369.48121643066406 | 40 | 3 | 10 |


<a id="glyph"></a>

## 3. Independent glyph-mask layer trajectories

All three models agree seed by seed on 24 independent glyph-mask pages. The SHA-256 of the concatenated RGB page hashes in seed order is `f7893256818625e8a0986f18b49db9824cc92cd3dc6294af0cb1fc6a00d8487a`. Intervals resample the same 24 pages across layers, ranks and models. They describe uncertainty across pages. The logs contain one AUROC measurement per page and layer.

### Reference RGB hashes by seed

| Seed | Image sha256 |
| --- | --- |
| 42 | e59e7960e6d2ae527a5028f39cc5934b523a7ba61e8cafcab00ee9264f63dcab |
| 43 | e60bce517159c4e83345e08d5e0e42827d3d461fc307e3eae339961c86c89a53 |
| 44 | 807890c353a202f6cf5c97261183e52a9597db08316083e2e3f34217a78e4250 |
| 45 | 74ac69338beff4f31649fe6eb35e21a5a7efcbb9546e08eb8e908e4f737a5291 |
| 46 | 420337aade364c6c9da46a5000f60700360742a2bf24aba4cd3e1cf42d0ecc80 |
| 47 | a729ac5637cb857065a5dac25da5aa53f283bcd094740b7c7a1593c6972b37b4 |
| 48 | cd240bdbf6ea4108d10060b7f0bfbaa68d5af83276f931086150bc5e222466ad |
| 49 | d047198aa18f50300435b912ce1ade83612c57c7efb1b5b9e0eff9cd1310e53b |
| 50 | 4b0e3fa8a1709b4b67c7fd874ae0dc77bccb3ad38c3cfe7d8f4da39cd5990760 |
| 51 | f96650073ec0d39f08d3631f2cb421f13997bf4ec37bd5ce26ebce0f63de292e |
| 52 | 1c7a56a7848fe7f126d0519fce3afe37aba2e54bc3cb06a94db1fe3b05783c84 |
| 53 | 31b67f980d158d152213ef6708f479014ddf7e7b2ecf3d2ce443564bf6ec42a6 |
| 54 | c271b4965dd7fbda4d255180f603dba241c1da6d7a38690bc2760dea66a9a628 |
| 55 | de36229e82272ff214ccfacd89098ae52fb30dbc727e2874612dd16f0980cbf9 |
| 56 | 267e286ed030e8bd3a83086cc01131c7ab97a8a3494d93e081c7fb739f3ffa91 |
| 57 | 7fdd425f6ce1be0fba3d27bc1bfd6169ecb01b43edb20d91f81f3387cfbf2971 |
| 58 | 9fedc8d33e5f9e56db3d4920d5fe801a04d353d43be22a0a1f9415dd86b9ca30 |
| 59 | 14bebd6c918fc6053a866f89bae0955ae46faafc89fcfd6e1e98c3bd55683154 |
| 60 | a1abc42568f676a54267826871b479fb7143bc92a6c6670985f03b1e15e138c7 |
| 61 | c668c17c6ba278e6716550795257a9271408cd6d4731ffcd40924dcc6d61ab1f |
| 62 | 96cb227d7f35fdd19063780a7059930087a3d16573e4d229616a7f96cbaa36c5 |
| 63 | cc81b29fab14895585afc4eb1fb3be9b25ad0e3733d113f405a5abe27de4fe03 |
| 64 | 98474d447a66dc55ace688465f9541f96dd55af340dc63aba2f58b10448af0f7 |
| 65 | 797a16bacd5a1948003f9a3f72ea3e119b73a296e0ba411935ffcd026a501e0a |

Qwen4 records patch-first and group-mean-first AUROC at ranks 0, 1, 2 and 4. Its probe did not record effective rank. The two 8B logs record effective rank, raw, centered and rank-1 AUROC. Rank-2/4 deflation and group-mean-first measurements are unavailable there. Centering has a separate field. Qwen4 pre_merger_raw aliases the last raw block. DeepStack taps and final projections retain their saved layer names.

### Figure 2 layer trajectories

| Model | Layer | effective rank [95% CI] | patch r0 [95% CI] | patch r1 [95% CI] | patch r2 [95% CI] | patch r4 [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | block_0 | — | 0.962699 [0.9586604468524457, 0.9667048925533891] | 0.973857 [0.9712502043694258, 0.9764352040986221] | 0.97045 [0.9679283812642098, 0.9729181398948034] | 0.953745 [0.9473288861413797, 0.9598006834586461] |
| Qwen3-VL-4B | block_1 | — | 0.936815 [0.930905378361543, 0.9426706983397405] | 0.968977 [0.9660741462061803, 0.9717832856501143] | 0.959295 [0.9564211202164491, 0.9621498732517163] | 0.951455 [0.9471295708790421, 0.9556649234766762] |
| Qwen3-VL-4B | block_2 | — | 0.922771 [0.9167552242055534, 0.9290782852719228] | 0.964406 [0.9613888723775745, 0.9673633667329947] | 0.954791 [0.9520389694099626, 0.9574264101684093] | 0.953542 [0.9479534907887379, 0.9590637422477206] |
| Qwen3-VL-4B | block_3 | — | 0.911043 [0.9033637724816799, 0.9187605819975336] | 0.961343 [0.9577460570260883, 0.9648866654684146] | 0.948718 [0.9454010766620438, 0.9519509848828117] | 0.952919 [0.946306568570435, 0.9590493901943167] |
| Qwen3-VL-4B | block_4 | — | 0.920747 [0.9111321256185572, 0.9296147492403785] | 0.966402 [0.9631734011694789, 0.9695838435863455] | 0.954979 [0.9522291380291183, 0.957712478749454] | 0.961886 [0.9566481318324804, 0.9664498063425223] |
| Qwen3-VL-4B | block_5 | — | 0.891915 [0.8813225785891216, 0.9024303160607815] | 0.971684 [0.9685211107134819, 0.9747715901583432] | 0.958397 [0.9553840588778257, 0.9613023149470489] | 0.943879 [0.9393097273384531, 0.9485388698677222] |
| Qwen3-VL-4B | block_6 | — | 0.78527 [0.7635549853866299, 0.8065404807527861] | 0.971311 [0.9675968024258812, 0.9747709151978293] | 0.950408 [0.9468780479704341, 0.9537866948793331] | 0.923751 [0.9189296507587036, 0.9284203157449762] |
| Qwen3-VL-4B | block_7 | — | 0.302643 [0.280237645873179, 0.3263941354273508] | 0.968202 [0.9641713108867407, 0.9719629038746158] | 0.939405 [0.9353808751950661, 0.9432642599567771] | 0.915118 [0.9103309798364838, 0.9197991884623964] |
| Qwen3-VL-4B | block_8 | — | 0.194764 [0.17444154277133445, 0.21692121874851483] | 0.965359 [0.9609054626276096, 0.9695502813905477] | 0.934377 [0.9276302764813105, 0.9408385713895162] | 0.917951 [0.9135912609597047, 0.9221189238751928] |
| Qwen3-VL-4B | block_9 | — | 0.179736 [0.15886062304489315, 0.2023472409772997] | 0.915215 [0.9085955602427324, 0.9215282420317332] | 0.887705 [0.8765104084586104, 0.8990138399725158] | 0.892174 [0.8784292875478665, 0.9058597907423973] |
| Qwen3-VL-4B | block_10 | — | 0.255815 [0.2344584931929906, 0.2790318473397444] | 0.829692 [0.8059133971109986, 0.8512699252615372] | 0.946471 [0.940843992990752, 0.95147413375477] | 0.903347 [0.8925445868323246, 0.9130389648800096] |
| Qwen3-VL-4B | block_11 | — | 0.566579 [0.5425900850134592, 0.5912885417230427] | 0.628312 [0.6050331123794119, 0.6527089715003968] | 0.947951 [0.941191362341245, 0.9539330509180824] | 0.890337 [0.8750260685260097, 0.9050778859605392] |
| Qwen3-VL-4B | block_12 | — | 0.294285 [0.2722441534977406, 0.3180267282295972] | 0.366509 [0.3421145892081161, 0.39290950863311686] | 0.89699 [0.888154779188335, 0.905308057491978] | 0.826075 [0.8019598112752041, 0.849079707575341] |
| Qwen3-VL-4B | block_13 | — | 0.337306 [0.3178343310331305, 0.3583824432144562] | 0.378375 [0.3579104844791194, 0.4006815161245565] | 0.855961 [0.8440224059546987, 0.8672702137380838] | 0.834367 [0.8200163615246614, 0.8480104349553584] |
| Qwen3-VL-4B | block_14 | — | 0.487633 [0.4694340862644215, 0.5071841248621543] | 0.565496 [0.5478682370856404, 0.5850789890935024] | 0.906494 [0.8989444386834899, 0.9138161270568769] | 0.892962 [0.8832782091572882, 0.9023519589255253] |
| Qwen3-VL-4B | block_15 | — | 0.480383 [0.4639339624283214, 0.49801120040938257] | 0.527929 [0.5126307344995439, 0.5447997978888452] | 0.862117 [0.8511907962461313, 0.8725831496839722] | 0.859345 [0.8503249623502294, 0.8680307190865277] |
| Qwen3-VL-4B | block_16 | — | 0.522533 [0.5064185289355616, 0.5386554365356764] | 0.59917 [0.5839060952266057, 0.6145066392297546] | 0.8641 [0.852860971664389, 0.8748361554617683] | 0.872164 [0.8636923192068934, 0.8802071658273538] |
| Qwen3-VL-4B | block_17 | — | 0.728036 [0.7148407164340218, 0.7402930644030372] | 0.792546 [0.7804762746517857, 0.8044401347637176] | 0.850026 [0.8367079372828206, 0.8629105360557635] | 0.848177 [0.8316348552082976, 0.8641467645143469] |
| Qwen3-VL-4B | block_18 | — | 0.73777 [0.7238897075255712, 0.751131851101915] | 0.767847 [0.75542895651112, 0.7800248286997279] | 0.813324 [0.8020364015052717, 0.8238260606924692] | 0.817619 [0.8029609503845374, 0.8319731639077266] |
| Qwen3-VL-4B | block_19 | — | 0.725109 [0.7117983867103855, 0.7382361394663652] | 0.740105 [0.7281665282944838, 0.7516972009092568] | 0.778406 [0.7668061068902413, 0.789174907716612] | 0.785771 [0.7723599491020043, 0.7988172883167863] |
| Qwen3-VL-4B | block_20 | — | 0.758716 [0.7454648776600757, 0.7716059401010473] | 0.723733 [0.7114313200116157, 0.7356745876992742] | 0.766987 [0.7547312119975687, 0.7784818581615884] | 0.767364 [0.7540541658177973, 0.7805023422464729] |
| Qwen3-VL-4B | block_21 | — | 0.783727 [0.7698530777047078, 0.7971615785732866] | 0.68608 [0.6714246399079761, 0.7004306675866246] | 0.740462 [0.72562171574682, 0.7550200633083781] | 0.766823 [0.7525039938588937, 0.7814852661142746] |
| Qwen3-VL-4B | block_22 | — | 0.730326 [0.7174812864512206, 0.7433211661254366] | 0.653758 [0.6411672209079067, 0.6665115852529804] | 0.719137 [0.7056176923215389, 0.7324274043863018] | 0.767268 [0.7483601834004123, 0.785536246187985] |
| Qwen3-VL-4B | block_23 | — | 0.34834 [0.3201625128121426, 0.37571025498521826] | 0.709115 [0.6853463634227712, 0.7331210983296236] | 0.633314 [0.6094770751272639, 0.6577364832783739] | 0.790703 [0.7767984226346016, 0.8045048469677567] |
| Qwen3-VL-4B | pre_merger_raw | — | 0.34834 [0.3201625128121426, 0.37571025498521826] | 0.709115 [0.6853463634227712, 0.7331210983296236] | 0.633314 [0.6094770751272639, 0.6577364832783739] | 0.790703 [0.7767984226346016, 0.8045048469677567] |
| Qwen3-VL-4B | pre_merger_norm | — | 0.662847 [0.6449490899220109, 0.6804865436628461] | 0.630431 [0.6110850665097435, 0.6497047752762833] | 0.664375 [0.6447795204197366, 0.6832501401503881] | 0.68057 [0.6626795848831535, 0.6984256968523065] |
| Qwen3-VL-4B | final_merger | — | 0.652799 [0.6364455468331774, 0.667708280434211] | 0.664116 [0.6502694077789783, 0.6778075536713004] | 0.7327 [0.7186893359447519, 0.7458996093521515] | 0.716583 [0.7039872298638026, 0.7290137878929575] |
| InternVL3-8B | block_0 | 18.7959 [15.96242623726527, 21.868294526139895] | 0.999988 [0.9999634400010109, 1.0000000074505806] | 1 [0.999999982615312, 1.0000000099341075] | — | — |
| InternVL3-8B | block_1 | 13.4983 [11.297002945343653, 15.878385660549004] | 0.999439 [0.9990980486075083, 0.9997350241368015] | 0.999951 [0.999884773294131, 0.9999949683745702] | — | — |
| InternVL3-8B | block_2 | 9.48309 [8.410055462519328, 10.617506862680118] | 0.994956 [0.9924203121413787, 0.9972745229800543] | 0.999885 [0.9997866882011295, 0.9999617772797743] | — | — |
| InternVL3-8B | block_3 | 15.7845 [14.701936013499894, 16.87254609167576] | 0.997921 [0.9968265352149804, 0.9988849193478624] | 0.999769 [0.9996093870451053, 0.9999075054501494] | — | — |
| InternVL3-8B | block_4 | 13.5763 [12.685905200242996, 14.468036588033039] | 0.996964 [0.9959476125737031, 0.9979512540623545] | 0.999711 [0.9995653667797645, 0.999841005106767] | — | — |
| InternVL3-8B | block_5 | 11.0588 [10.402357585231464, 11.70591938594977] | 0.869309 [0.8554089311510324, 0.8832521200180053] | 0.998326 [0.9979761618499954, 0.9986461073781053] | — | — |
| InternVL3-8B | block_6 | 17.9251 [16.87697333196799, 18.941706285874048] | 0.95532 [0.9498334258173903, 0.960726421015958] | 0.997118 [0.9965761516864101, 0.9976170984407265] | — | — |
| InternVL3-8B | block_7 | 19.3996 [18.298610719045005, 20.478017144401868] | 0.911535 [0.900270875232915, 0.9234427691747744] | 0.995456 [0.9945160305748383, 0.9962733998894691] | — | — |
| InternVL3-8B | block_8 | 21.8187 [20.63080503543218, 22.969413985808693] | 0.906825 [0.8978978636985023, 0.9167001108328501] | 0.994658 [0.9937777416780591, 0.9954907496149341] | — | — |
| InternVL3-8B | block_9 | 25.6544 [24.42067520221074, 26.847578899065653] | 0.891716 [0.8826707869768142, 0.9019172491505743] | 0.985774 [0.9834478498746951, 0.9878554026906688] | — | — |
| InternVL3-8B | block_10 | 31.0344 [29.71693611939748, 32.36682343681653] | 0.885681 [0.8767156817639867, 0.8958134255061546] | 0.979612 [0.97749220294257, 0.9818391481414437] | — | — |
| InternVL3-8B | block_11 | 35.3398 [33.84164725144704, 36.93006908496221] | 0.840185 [0.8258767917131384, 0.8548497891674439] | 0.961674 [0.9578134336819252, 0.9658188463499149] | — | — |
| InternVL3-8B | block_12 | 31.2315 [29.778750151395798, 32.622255390882486] | 0.837879 [0.8238040337959925, 0.8522201967736085] | 0.905558 [0.8840641079470516, 0.9258423073217273] | — | — |
| InternVL3-8B | block_13 | 36.0872 [34.36613822380701, 37.79053158760071] | 0.747422 [0.7350144057224194, 0.7598748658473292] | 0.879526 [0.8533228480567534, 0.9021885689968864] | — | — |
| InternVL3-8B | block_14 | 39.8767 [38.027683568000796, 41.77032984892527] | 0.81494 [0.8052330005293091, 0.8240906910970807] | 0.909661 [0.9020025734479228, 0.9168148402745525] | — | — |
| InternVL3-8B | block_15 | 39.3976 [37.66193509896596, 41.207853245735166] | 0.817208 [0.8089331947267056, 0.8256676882505417] | 0.897319 [0.8897898261745771, 0.9043846901506185] | — | — |
| InternVL3-8B | block_16 | 35.6814 [34.145144796371454, 37.25281867186228] | 0.812769 [0.8039278252050281, 0.8220080925151705] | 0.876901 [0.8678767163927357, 0.8851615032181144] | — | — |
| InternVL3-8B | block_17 | 32.3604 [30.706167753537496, 34.01980828245481] | 0.825994 [0.8172658844540516, 0.8349380637208621] | 0.872548 [0.8639816502730052, 0.8804544457544883] | — | — |
| InternVL3-8B | block_18 | 30.7576 [29.12281626065572, 32.421124790112174] | 0.839488 [0.8316948810592293, 0.8474589627236128] | 0.865883 [0.8578326796491941, 0.8734202111139894] | — | — |
| InternVL3-8B | block_19 | 26.1265 [24.704575767119724, 27.563488511244458] | 0.865293 [0.8581026329348485, 0.8724417969584465] | 0.871886 [0.8642905294274291, 0.8790105366458496] | — | — |
| InternVL3-8B | block_20 | 21.6026 [20.470090260108314, 22.737452463308973] | 0.882919 [0.8761238275095821, 0.8891144674892227] | 0.877134 [0.8698394715165099, 0.8839411892617742] | — | — |
| InternVL3-8B | block_21 | 17.6666 [16.845563837885855, 18.47823909620444] | 0.887561 [0.8808129051700235, 0.893526384793222] | 0.875123 [0.8681008946150541, 0.8815605779488882] | — | — |
| InternVL3-8B | block_22 | 18.5407 [17.791653795043626, 19.25351821879546] | 0.897482 [0.8921900562942028, 0.9020905723795294] | 0.876143 [0.8699299423644941, 0.8819527313113212] | — | — |
| InternVL3-8B | block_23 | 14.4684 [14.022581884264946, 14.889456512530645] | 0.909153 [0.9041246665641665, 0.913697824627161] | 0.875597 [0.8695666745305062, 0.8813717359676957] | — | — |
| InternVL3-8B | final_projector | 36.0725 [34.048638157049815, 38.03052607178688] | 0.622846 [0.6029189598436157, 0.6442242722337445] | 0.704725 [0.6925644369795919, 0.7172214391951759] | — | — |
| Qwen3-VL-8B | block_0 | 7.39244 [6.652019169926643, 8.125840681791306] | 0.993551 [0.9920141062388818, 0.9948777406786878] | 0.997779 [0.9972455120955904, 0.9982808794205388] | — | — |
| Qwen3-VL-8B | block_1 | 9.18569 [8.110056209067505, 10.262329349915186] | 0.983638 [0.9805067388340831, 0.9863529823720455] | 0.989981 [0.9886703557645281, 0.991275082093974] | — | — |
| Qwen3-VL-8B | block_2 | 6.95877 [6.135483789940675, 7.79472088565429] | 0.94609 [0.941202766324083, 0.9508390247821809] | 0.976053 [0.9741397581373652, 0.977906740270555] | — | — |
| Qwen3-VL-8B | block_3 | 8.46998 [7.484439336260159, 9.471774896979332] | 0.950422 [0.945947490260005, 0.954831299930811] | 0.973502 [0.9714398317659895, 0.9755225953956445] | — | — |
| Qwen3-VL-8B | block_4 | 10.0947 [8.962298046549162, 11.239705091218154] | 0.94953 [0.9457265005136529, 0.9532799374933044] | 0.961698 [0.9584387269491951, 0.9647464377184709] | — | — |
| Qwen3-VL-8B | block_5 | 17.1823 [15.339702370762826, 19.034235501289366] | 0.953972 [0.9510520244638125, 0.9568529692168037] | 0.973569 [0.9712700750057895, 0.9758062028015653] | — | — |
| Qwen3-VL-8B | block_6 | 14.449 [13.065890941023827, 15.818685993552208] | 0.957228 [0.9541098044564327, 0.9601770113532742] | 0.973147 [0.9706082061553996, 0.9755500428999464] | — | — |
| Qwen3-VL-8B | block_7 | 13.6285 [12.475701174139978, 14.779435512423515] | 0.960734 [0.9551311660557986, 0.9659691513205568] | 0.978893 [0.9761186306054394, 0.9815612714116773] | — | — |
| Qwen3-VL-8B | block_8 | 13.8841 [12.99887378414472, 14.752300718426705] | 0.982062 [0.9785544204215209, 0.9851527177418272] | 0.980109 [0.9772058449064691, 0.9829487311343352] | — | — |
| Qwen3-VL-8B | deepstack_8 | 33.2408 [32.871448548634845, 33.59362609783808] | 0.400673 [0.37853275702024497, 0.42376365304614105] | 0.516814 [0.4796453412932654, 0.5545801535869639] | — | — |
| Qwen3-VL-8B | block_9 | 7.3492 [6.896579437454542, 7.814413140217462] | 0.955614 [0.9515062037855386, 0.9597214101503292] | 0.981948 [0.9783218090732893, 0.9853107389062643] | — | — |
| Qwen3-VL-8B | block_10 | 8.45244 [7.933756764729817, 8.98031766662995] | 0.951759 [0.9486276142920057, 0.9547415699809789] | 0.980968 [0.9785301103567083, 0.9831904965763291] | — | — |
| Qwen3-VL-8B | block_11 | 9.43205 [8.906504285335542, 9.965921101967494] | 0.947824 [0.9434443162754178, 0.9521021150052548] | 0.9747 [0.9715187072133025, 0.9777983875945211] | — | — |
| Qwen3-VL-8B | block_12 | 13.0237 [12.335282900929451, 13.725903176267941] | 0.952872 [0.9483800160388152, 0.9571565472210447] | 0.977943 [0.9744731947779656, 0.9811453765879075] | — | — |
| Qwen3-VL-8B | block_13 | 14.1459 [13.513915867606798, 14.790353666742641] | 0.915347 [0.9077553128202757, 0.9230647452796499] | 0.941081 [0.9341908536230524, 0.947998143422107] | — | — |
| Qwen3-VL-8B | block_14 | 16.1773 [15.530543898542723, 16.843494830528893] | 0.915688 [0.9099264562129974, 0.9217060015226404] | 0.946798 [0.9412355165928602, 0.9526115419343113] | — | — |
| Qwen3-VL-8B | block_15 | 16.3931 [15.819163860877355, 16.986010389526683] | 0.91221 [0.9062509565924605, 0.9185462451229492] | 0.950997 [0.945719749107957, 0.9564949731032054] | — | — |
| Qwen3-VL-8B | block_16 | 15.6335 [15.230984448393185, 16.046978324651718] | 0.900443 [0.893603856054445, 0.9077223474780718] | 0.905893 [0.8961615928138296, 0.9158064929147561] | — | — |
| Qwen3-VL-8B | deepstack_16 | 30.9477 [30.065711696942646, 31.872456284364066] | 0.688193 [0.670932953308026, 0.7060466479510069] | 0.701629 [0.6852403825769822, 0.7186723733941714] | — | — |
| Qwen3-VL-8B | block_17 | 19.8083 [19.247572658459344, 20.382481493552525] | 0.921461 [0.9166347054764629, 0.9265268738692005] | 0.934106 [0.9272894193107882, 0.9409263158217072] | — | — |
| Qwen3-VL-8B | block_18 | 20.6183 [20.152741905053457, 21.08679872949918] | 0.935014 [0.9306193481509885, 0.9394184539094568] | 0.943753 [0.9379013568162918, 0.94976858223478] | — | — |
| Qwen3-VL-8B | block_19 | 14.7002 [14.523673972487451, 14.868379573027292] | 0.951976 [0.9483520638197661, 0.9553956517328819] | 0.931496 [0.9259683553129435, 0.9372227830191453] | — | — |
| Qwen3-VL-8B | block_20 | 12.0226 [11.870637649297715, 12.164385717113813] | 0.931632 [0.9273123980810245, 0.9355798369273544] | 0.882536 [0.8737344338869055, 0.8914483870690068] | — | — |
| Qwen3-VL-8B | block_21 | 11.2007 [11.055447108546891, 11.338002524773279] | 0.931438 [0.9276207871114214, 0.9350571190938354] | 0.865207 [0.8549502313137054, 0.8750233235458533] | — | — |
| Qwen3-VL-8B | block_22 | 5.97927 [5.919900681078435, 6.033771478136381] | 0.932549 [0.9274576272194585, 0.9378775300458073] | 0.863161 [0.8518581033373873, 0.873687565450867] | — | — |
| Qwen3-VL-8B | block_23 | 8.05184 [7.896142223974069, 8.204824946820736] | 0.923646 [0.9173792735983928, 0.9303927926967541] | 0.897673 [0.8907410984237989, 0.9047853955378135] | — | — |
| Qwen3-VL-8B | block_24 | 3.80305 [3.7667564297715823, 3.8380658221741517] | 0.844762 [0.8288995588819186, 0.8613019347190857] | 0.880626 [0.871445732191205, 0.8902666732668877] | — | — |
| Qwen3-VL-8B | deepstack_24 | 12.424 [12.109911825259527, 12.738678855697314] | 0.576239 [0.5586810844019056, 0.5940233513712883] | 0.779605 [0.7651244457190235, 0.794346284866333] | — | — |
| Qwen3-VL-8B | block_25 | 18.6102 [18.38252074321111, 18.81896401842435] | 0.887014 [0.8784853739043077, 0.8959566162899136] | 0.836206 [0.8220516826336582, 0.8508315049111843] | — | — |
| Qwen3-VL-8B | block_26 | 1.00144 [1.0013981480151415, 1.0014903496950867] | 0.23513 [0.2146596607596924, 0.2559618819504976] | 0.910985 [0.9028181185945868, 0.9188736936698357] | — | — |
| Qwen3-VL-8B | final_merger | 18.5065 [18.18381070693334, 18.820955683787663] | 0.654602 [0.6424546298881372, 0.6661581508815289] | 0.639975 [0.6281258589898546, 0.6514381395032008] | — | — |

### Qwen4 group-mean-first AUROC

| Layer | group r0 [95% CI] | group r1 [95% CI] | group r2 [95% CI] | group r4 [95% CI] |
| --- | --- | --- | --- | --- |
| block_0 | 0.502622 [0.47930942311262087, 0.5256680320948363] | 0.938591 [0.9308100743840139, 0.9460481288532415] | 0.9233 [0.917858059455951, 0.9286693825076023] | 0.875637 [0.8646824677785238, 0.8861611399799585] |
| block_1 | 0.208683 [0.19258236000314355, 0.2248298230425765] | 0.934891 [0.9268927234535416, 0.9426143437003096] | 0.925779 [0.9217960319171349, 0.929883015031616] | 0.923001 [0.9178976995870471, 0.9278909042477608] |
| block_2 | 0.0878001 [0.07108895688628157, 0.10692764098057522] | 0.929611 [0.9207559137915572, 0.938128104309241] | 0.921327 [0.9173266042644779, 0.925159886541466] | 0.932253 [0.9275490977490941, 0.9365175728996595] |
| block_3 | 0.0419643 [0.03161353373652673, 0.053393616371370925] | 0.926069 [0.9145961090922355, 0.9370826605086525] | 0.911427 [0.9071653218319019, 0.9155627361188332] | 0.922643 [0.9178437815358241, 0.9272074408829212] |
| block_4 | 0.077237 [0.062363540547085, 0.09205434347192447] | 0.934201 [0.9224637886509299, 0.9452874545628825] | 0.910487 [0.9060789426788688, 0.9150181561087568] | 0.922961 [0.917103389215966, 0.9286916648348172] |
| block_5 | 0.043619 [0.03156760145017567, 0.05742868213759114] | 0.932785 [0.9197998241831858, 0.9447421601042152] | 0.879691 [0.8730564259613554, 0.8866464555263519] | 0.901624 [0.8948474755510688, 0.9084538663427034] |
| block_6 | 0.0663397 [0.050932506757089865, 0.08387797849524455] | 0.903174 [0.8802955499539772, 0.9243559675912062] | 0.801025 [0.7898326521739364, 0.8130406139418482] | 0.832374 [0.8188851925854882, 0.8450519499679406] |
| block_7 | 0.0274633 [0.02016588914314828, 0.03629599484896365] | 0.883554 [0.8589316055178643, 0.9072030912463863] | 0.744887 [0.730337018892169, 0.7599914782991012] | 0.79277 [0.7741794295608997, 0.8115881264830629] |
| block_8 | 0.0123896 [0.008724287077226714, 0.01666916825597582] | 0.863936 [0.8406454221655926, 0.8863655782615145] | 0.747669 [0.725519868110617, 0.769917223478357] | 0.825967 [0.8075435106332104, 0.8441744400809208] |
| block_9 | 0.0261543 [0.01884205073826403, 0.03493771393114002] | 0.802748 [0.7745449759686986, 0.829524269948403] | 0.69539 [0.6698901587476332, 0.7212078320483366] | 0.784072 [0.7670377345134815, 0.8000550333410502] |
| block_10 | 0.0540327 [0.04264085545631436, 0.06765653355008301] | 0.745301 [0.7185428698857625, 0.7716478936995069] | 0.800032 [0.7683002789815266, 0.830986898764968] | 0.759827 [0.7454927006736397, 0.7736623446767529] |
| block_11 | 0.24589 [0.22412895735663674, 0.2686173529364168] | 0.686333 [0.6537845000003775, 0.7182554528738061] | 0.802143 [0.7679377005125085, 0.835169728162388] | 0.780049 [0.7656300816684961, 0.7938145250702898] |
| block_12 | 0.090171 [0.07387001418974251, 0.1085028298315592] | 0.538551 [0.4869636478523413, 0.5883929954841732] | 0.751301 [0.7151029054696362, 0.7861726776386301] | 0.728842 [0.7078759072348475, 0.7483096859728297] |
| block_13 | 0.152016 [0.13318578731268643, 0.17254955718138565] | 0.505956 [0.4623093230339388, 0.5490460672415792] | 0.723108 [0.6881728538622459, 0.7574604760855437] | 0.742489 [0.7229332429046432, 0.761168128065765] |
| block_14 | 0.241589 [0.219304710564514, 0.2652125309687108] | 0.624673 [0.5922738475104173, 0.6570016923050086] | 0.771133 [0.7420558567469319, 0.7997773726160328] | 0.791448 [0.768799894861877, 0.8126955804104606] |
| block_15 | 0.276792 [0.2569000704524418, 0.2976876659163584] | 0.575909 [0.5425392739164332, 0.6095678569438557] | 0.746016 [0.7140127207462986, 0.77805064873149] | 0.780745 [0.7605363701159755, 0.8003359497214357] |
| block_16 | 0.385874 [0.36780765634030105, 0.40446040788665416] | 0.650685 [0.6227945061400533, 0.6789348856235543] | 0.756737 [0.72644544330736, 0.7871371656656265] | 0.795021 [0.7716942921280862, 0.8172416536137461] |
| block_17 | 0.674345 [0.6590786409253876, 0.689568918881317] | 0.707557 [0.6848247063035766, 0.7308192767202853] | 0.762798 [0.7389313974728187, 0.786454087185363] | 0.800499 [0.7765057452643911, 0.8241304880008101] |
| block_18 | 0.677802 [0.6586435997858644, 0.696923433492581] | 0.703743 [0.6837461519986391, 0.7236926694711049] | 0.758005 [0.7374669146413605, 0.7781936417644222] | 0.791071 [0.7697792356833815, 0.8120938001200557] |
| block_19 | 0.683361 [0.662719207877914, 0.7042659084002176] | 0.693333 [0.6732177829990784, 0.7130463138843577] | 0.741422 [0.7206925980746746, 0.7616118233030041] | 0.774388 [0.7532692495112618, 0.7950205776219567] |
| block_20 | 0.746322 [0.7275831560914715, 0.7649594525496165] | 0.696776 [0.6764921573922038, 0.7165779683118065] | 0.747164 [0.7271496329456568, 0.7666634401927391] | 0.769631 [0.7489181135470668, 0.7896991895511747] |
| block_21 | 0.766252 [0.7476392642284433, 0.7845116119831801] | 0.686493 [0.6653947123015921, 0.7076343197375536] | 0.734838 [0.7141533359885216, 0.7552871999020379] | 0.770941 [0.7504744388163089, 0.7910502602656682] |
| block_22 | 0.74321 [0.725334189645946, 0.7611726056163509] | 0.670874 [0.6491091133405764, 0.6923278585697213] | 0.714523 [0.6925119968752066, 0.7357010670627158] | 0.773495 [0.7514007424935698, 0.7950483250742157] |
| block_23 | 0.349 [0.3208657973135511, 0.37627740368867907] | 0.681632 [0.650333926267922, 0.7135200894127289] | 0.658248 [0.6348305972293019, 0.6813801860436797] | 0.765032 [0.7436152070139845, 0.7865848599622647] |
| pre_merger_raw | 0.349 [0.3208657973135511, 0.37627740368867907] | 0.681632 [0.650333926267922, 0.7135200894127289] | 0.658248 [0.6348305972293019, 0.6813801860436797] | 0.765032 [0.7436152070139845, 0.7865848599622647] |
| pre_merger_norm | 0.689299 [0.6711851942663392, 0.7075065244610111] | 0.660111 [0.6399186725417774, 0.6807814067850511] | 0.681057 [0.6586845252662897, 0.7040883261089523] | 0.686783 [0.6687540632362168, 0.7056756669034561] |
| final_merger | 0.652799 [0.6364455468331774, 0.667708280434211] | 0.664116 [0.6502694077789783, 0.6778075536713004] | 0.7327 [0.7186893359447519, 0.7458996093521515] | 0.716583 [0.7039872298638026, 0.7290137878929575] |

### Paired effects of deflation and aggregation order

<details>
<summary>Show 316 paired contrasts</summary>

Holm adjustment uses the **Glyph AUROC contrasts** family.

| Model | Layer | Paired contrast | Scored n | Δ AUROC [95% CI] | AUROC p | AUROC Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | block_0 | patch_first, rank 1 − raw | 24 | 0.011158416668574015 [0.009209672237435977, 0.012988514453172683] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | patch_first, rank 2 − raw | 24 | 0.007751027743021647 [0.005395022717614969, 0.009955387065807977] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | patch_first, rank 4 − raw | 24 | -0.008953643341859182 [-0.014520188917716344, -0.004229854730268321] | 0.0012998700129987 | 0.045495450454954504 |
| Qwen3-VL-4B | block_0 | group_first, rank 1 − raw | 24 | 0.4359685704112053 [0.4101253015610079, 0.4624851712025702] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | group_first, rank 2 − raw | 24 | 0.42067769666512805 [0.3953441665197412, 0.4466139048027496] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | group_first, rank 4 − raw | 24 | 0.37301455686489743 [0.351339993874232, 0.3945306214503944] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | Group first − patch first, rank 0 | 24 | -0.4600767567753792 [-0.4837012031115592, -0.43676239711542925] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | Group first − patch first, rank 1 | 24 | -0.0352666030327479 [-0.040741461453338464, -0.030076827791829904] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | Group first − patch first, rank 2 | 24 | -0.04715008785327276 [-0.05173371862620115, -0.04288916401565075] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_0 | Group first − patch first, rank 4 | 24 | -0.07810855656862259 [-0.08628551252186298, -0.07034105199078719] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | patch_first, rank 1 − raw | 24 | 0.032161496579647064 [0.027782897713283697, 0.03650980995347102] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | patch_first, rank 2 − raw | 24 | 0.02247963845729828 [0.018175664233664672, 0.02677763948837916] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | patch_first, rank 4 − raw | 24 | 0.014640003442764282 [0.009847723692655564, 0.019596142632265882] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | group_first, rank 1 − raw | 24 | 0.7262078200777372 [0.7100702639048299, 0.7432575415509443] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | group_first, rank 2 − raw | 24 | 0.7170960480968157 [0.7000025710090995, 0.7348444419912994] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | group_first, rank 4 − raw | 24 | 0.7143174037337303 [0.6970897963736207, 0.7319480661147585] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | Group first − patch first, rank 0 | 24 | -0.7281321063637733 [-0.7432605971737455, -0.713748366603007] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | Group first − patch first, rank 1 | 24 | -0.034085782865683235 [-0.03960607008387645, -0.028851732797920703] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | Group first − patch first, rank 2 | 24 | -0.03351569672425588 [-0.036046665658553446, -0.031093404876689115] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_1 | Group first − patch first, rank 4 | 24 | -0.028454706072807312 [-0.0330275310203433, -0.023893672848741214] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | patch_first, rank 1 − raw | 24 | 0.041635364294052124 [0.037053327386577926, 0.04609874213735262] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | patch_first, rank 2 − raw | 24 | 0.03201961020628611 [0.02706605587154627, 0.036656802892684935] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | patch_first, rank 4 − raw | 24 | 0.030771344900131226 [0.025509553278485933, 0.03635357022285461] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | group_first, rank 1 − raw | 24 | 0.8418107644344369 [0.8227171053372634, 0.8597483396685371] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | group_first, rank 2 − raw | 24 | 0.8335264837369323 [0.8128026948465655, 0.8519244979640159] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | group_first, rank 4 − raw | 24 | 0.8444526533906659 [0.8246442580906054, 0.8623882315897693] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | Group first − patch first, rank 0 | 24 | -0.8349709004784623 [-0.8500229094410315, -0.8177300972670006] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | Group first − patch first, rank 1 | 24 | -0.034795500338077545 [-0.04083762001246214, -0.02901384352395932] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | Group first − patch first, rank 2 | 24 | -0.033464026947816215 [-0.03602259264638026, -0.03099533704419931] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_2 | Group first − patch first, rank 4 | 24 | -0.021289591987927754 [-0.025361348316073416, -0.01706626676023007] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | patch_first, rank 1 − raw | 24 | 0.05030000458161036 [0.0444642731299003, 0.056752648639182245] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | patch_first, rank 2 − raw | 24 | 0.03767555703719457 [0.03171940309305986, 0.04409734041740497] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | patch_first, rank 4 − raw | 24 | 0.041876427829265594 [0.035181200380126634, 0.049999058681229745] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | group_first, rank 1 − raw | 24 | 0.8841051230459319 [0.8702580749357973, 0.8980091284329925] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | group_first, rank 2 − raw | 24 | 0.8694629018136766 [0.8573618317197542, 0.8810626924947429] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | group_first, rank 4 − raw | 24 | 0.8806786407658365 [0.868979083642383, 0.8917570110080608] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | Group first − patch first, rank 0 | 24 | -0.8690783028432634 [-0.8789186048796788, -0.8593820102558917] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | Group first − patch first, rank 1 | 24 | -0.035273184378941856 [-0.04341103540112575, -0.02753636073321104] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | Group first − patch first, rank 2 | 24 | -0.037290958066781364 [-0.039655496428410215, -0.035072880610823635] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_3 | Group first − patch first, rank 4 | 24 | -0.030276089906692505 [-0.03512575229008993, -0.0252151678626736] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | patch_first, rank 1 − raw | 24 | 0.045654927690823875 [0.037997942479948206, 0.054612255779405434] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | patch_first, rank 2 − raw | 24 | 0.03423187881708145 [0.026437689488132795, 0.04306861435373624] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | patch_first, rank 4 − raw | 24 | 0.041139150659243263 [0.032983946676055594, 0.05082601681351662] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | group_first, rank 1 − raw | 24 | 0.8569642350000019 [0.8433103750867303, 0.8721716744621517] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | group_first, rank 2 − raw | 24 | 0.8332499533814067 [0.8186749272048472, 0.8481311839200013] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | group_first, rank 4 − raw | 24 | 0.8457242965620632 [0.8312001676851651, 0.8606143516371958] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | Group first − patch first, rank 0 | 24 | -0.8435103664717948 [-0.8559078986261738, -0.8313808081031311] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | Group first − patch first, rank 1 | 24 | -0.03220105916261673 [-0.040972342963020006, -0.024114949132005375] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | Group first − patch first, rank 2 | 24 | -0.04449229190746943 [-0.04732537778715293, -0.041602319106459625] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_4 | Group first − patch first, rank 4 | 24 | -0.038925220568974815 [-0.04413516229639451, -0.03380751330405474] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | patch_first, rank 1 − raw | 24 | 0.0797693133354187 [0.0702818850055337, 0.08969967731585105] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | patch_first, rank 2 − raw | 24 | 0.0664822980761528 [0.056856911381085715, 0.07643224311371645] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | patch_first, rank 4 − raw | 24 | 0.051964628199736275 [0.04282393846660852, 0.06132514048367738] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | group_first, rank 1 − raw | 24 | 0.8891654752757555 [0.8765391147787644, 0.9016142916227788] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | group_first, rank 2 − raw | 24 | 0.8360722604459928 [0.8246823690669165, 0.8473968348077808] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | group_first, rank 4 − raw | 24 | 0.8580050560897993 [0.8458882233089147, 0.8698023383219455] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | Group first − patch first, rank 0 | 24 | -0.8482955140934791 [-0.8585837148663511, -0.838039825440986] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | Group first − patch first, rank 1 | 24 | -0.038899352153142296 [-0.0488611242423455, -0.029676832569142185] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | Group first − patch first, rank 2 | 24 | -0.07870555172363917 [-0.08519439591715734, -0.0721325126166145] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_5 | Group first − patch first, rank 4 | 24 | -0.04225508620341619 [-0.04846823215484619, -0.03571135612825553] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | patch_first, rank 1 − raw | 24 | 0.18604052066802979 [0.16692651895185312, 0.20597168107827502] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | patch_first, rank 2 − raw | 24 | 0.16513841847578684 [0.14593847232560317, 0.1848902362709244] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | patch_first, rank 4 − raw | 24 | 0.1384814331928889 [0.11944782516608635, 0.1579730287194252] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | group_first, rank 1 − raw | 24 | 0.836833824403584 [0.8174083983506232, 0.8560756810882595] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | group_first, rank 2 − raw | 24 | 0.7346855026359359 [0.7217157193110324, 0.7476571171525089] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | group_first, rank 4 − raw | 24 | 0.7660344985003272 [0.7481562881497666, 0.7820995750875833] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | Group first − patch first, rank 0 | 24 | -0.7189302640035748 [-0.7364982646560141, -0.7019055061139322] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | Group first − patch first, rank 1 | 24 | -0.06813696026802063 [-0.08747490439563989, -0.05025178007781506] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | Group first − patch first, rank 2 | 24 | -0.14938317984342575 [-0.1596925657863418, -0.13861607257276776] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_6 | Group first − patch first, rank 4 | 24 | -0.09137719869613647 [-0.10177557244896888, -0.08141393469025691] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | patch_first, rank 1 − raw | 24 | 0.6655593135704597 [0.6431496126422037, 0.6867808868332456] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | patch_first, rank 2 − raw | 24 | 0.6367614784588417 [0.6139589296653867, 0.6581368351355195] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | patch_first, rank 4 − raw | 24 | 0.6124747513482968 [0.5892951833860328, 0.6343517031054944] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | group_first, rank 1 − raw | 24 | 0.8560906416387297 [0.8334058617940172, 0.877442173154365] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | group_first, rank 2 − raw | 24 | 0.7174235474279461 [0.7048898498062044, 0.7292087090580025] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | group_first, rank 4 − raw | 24 | 0.7653066407850323 [0.747235502540328, 0.7824751955879038] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | Group first − patch first, rank 0 | 24 | -0.27517986024031416 [-0.29339920964751703, -0.25741217098402563] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | Group first − patch first, rank 1 | 24 | -0.08464853217204411 [-0.10578789698580901, -0.06421583083768685] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | Group first − patch first, rank 2 | 24 | -0.19451779127120972 [-0.20742199172576267, -0.1809526218722264] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_7 | Group first − patch first, rank 4 | 24 | -0.12234797080357869 [-0.13808299576242763, -0.1067393882200122] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | patch_first, rank 1 − raw | 24 | 0.770594327400128 [0.7498179331111411, 0.7900900729466229] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | patch_first, rank 2 − raw | 24 | 0.7396128537754217 [0.7206931859410057, 0.757725187530741] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | patch_first, rank 4 − raw | 24 | 0.7231871051092943 [0.7005795504587392, 0.7438963907305151] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | group_first, rank 1 − raw | 24 | 0.8515461830296166 [0.8293785816811579, 0.8724733084133428] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | group_first, rank 2 − raw | 24 | 0.7352788595356591 [0.7149692395762638, 0.7551378252224822] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | group_first, rank 4 − raw | 24 | 0.8135777933396943 [0.7950397674419947, 0.8317171759630583] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | Group first − patch first, rank 0 | 24 | -0.18237468952914546 [-0.20198066404652007, -0.164256142708958] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | Group first − patch first, rank 1 | 24 | -0.10142283389965694 [-0.1209286855533719, -0.08231949415057897] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | Group first − patch first, rank 2 | 24 | -0.18670868376890817 [-0.20403334690878788, -0.16866101802637182] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_8 | Group first − patch first, rank 4 | 24 | -0.09198400129874547 [-0.10835920094201962, -0.07527182052532831] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | patch_first, rank 1 − raw | 24 | 0.735479436814785 [0.716385620723789, 0.7533086516118298] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | patch_first, rank 2 − raw | 24 | 0.707969181239605 [0.6927536591421812, 0.7225509139709174] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | patch_first, rank 4 − raw | 24 | 0.712438203394413 [0.6926512173532198, 0.7308359568628172] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | group_first, rank 1 − raw | 24 | 0.7765932028608707 [0.7518538794572427, 0.8000541269653089] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | group_first, rank 2 − raw | 24 | 0.6692351992048012 [0.6479522238815358, 0.6896266175011988] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | group_first, rank 4 − raw | 24 | 0.7579176694271155 [0.7412272170884535, 0.7738589219229955] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | Group first − patch first, rank 0 | 24 | -0.15358167838227624 [-0.17074709235845753, -0.13727971662932154] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | Group first − patch first, rank 1 | 24 | -0.11246791233619054 [-0.13464225952823958, -0.09134728902330001] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | Group first − patch first, rank 2 | 24 | -0.19231566041707993 [-0.20791160849233467, -0.17635146621614695] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_9 | Group first − patch first, rank 4 | 24 | -0.10810221234957378 [-0.11950058850149314, -0.0948631049444278] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | patch_first, rank 1 − raw | 24 | 0.5738772756109635 [0.5471732448631277, 0.6010700678142409] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | patch_first, rank 2 − raw | 24 | 0.6906563322991133 [0.6687376089238872, 0.7113677581461767] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | patch_first, rank 4 − raw | 24 | 0.6475318552305301 [0.6265558558205764, 0.6669121952416996] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | group_first, rank 1 − raw | 24 | 0.6912686832559606 [0.6697436980030034, 0.7125843133098291] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | group_first, rank 2 − raw | 24 | 0.7459996946466466 [0.7198299138903773, 0.7715609223154994] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | group_first, rank 4 − raw | 24 | 0.7057940769009292 [0.6922155213716906, 0.7185700495281101] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | Group first − patch first, rank 0 | 24 | -0.20178215966249505 [-0.21700108862520817, -0.18781897817971185] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | Group first − patch first, rank 1 | 24 | -0.08439075201749802 [-0.10889849967012803, -0.060737704361478496] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | Group first − patch first, rank 2 | 24 | -0.14643879731496176 [-0.1740873461589217, -0.11951067944367728] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_10 | Group first − patch first, rank 4 | 24 | -0.14351993799209595 [-0.15332012300690015, -0.13407313091059528] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | patch_first, rank 1 − raw | 24 | 0.06173295403520266 [0.056038716435432435, 0.0680213219486177] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | patch_first, rank 2 − raw | 24 | 0.3813725722332795 [0.3591946555611988, 0.4035346374536554] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | patch_first, rank 4 − raw | 24 | 0.3237581190963586 [0.30683305943384764, 0.34040642365192375] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | group_first, rank 1 − raw | 24 | 0.4404429377367099 [0.4154410639467339, 0.46556937699206175] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | group_first, rank 2 − raw | 24 | 0.5562538659820954 [0.5300403057442358, 0.5820251541056981] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | group_first, rank 4 − raw | 24 | 0.534159037594994 [0.5167924285400659, 0.5510569837875664] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | Group first − patch first, rank 0 | 24 | -0.3206892826904853 [-0.33862270062478883, -0.3033160673143963] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | Group first − patch first, rank 1 | 24 | 0.058020701011021934 [0.0315024063612024, 0.08668431403736272] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | Group first − patch first, rank 2 | 24 | -0.14580798894166946 [-0.17476549272735914, -0.11774101133147875] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_11 | Group first − patch first, rank 4 | 24 | -0.11028836419185002 [-0.1198562395448486, -0.10059905542681614] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | patch_first, rank 1 − raw | 24 | 0.0722234807908535 [0.06614684932865203, 0.07835017040682336] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | patch_first, rank 2 − raw | 24 | 0.6027051496009032 [0.5822258217260242, 0.6222336598671973] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | patch_first, rank 4 − raw | 24 | 0.5317897337178389 [0.5095322964402537, 0.5535578568155567] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | group_first, rank 1 − raw | 24 | 0.44837967104588944 [0.40652046056153873, 0.48864551653387023] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | group_first, rank 2 − raw | 24 | 0.6611301431742808 [0.6338130276611386, 0.6880461598280817] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | group_first, rank 4 − raw | 24 | 0.6386707305597762 [0.6201453423981245, 0.6566710538735303] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | Group first − patch first, rank 0 | 24 | -0.20411414575452605 [-0.21763688839661577, -0.1918913754595754] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | Group first − patch first, rank 1 | 24 | 0.1720420445005099 [0.13316875097031394, 0.2106364480840663] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | Group first − patch first, rank 2 | 24 | -0.14568915218114853 [-0.1745550393437346, -0.11761636702964703] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_12 | Group first − patch first, rank 4 | 24 | -0.09723314891258876 [-0.11083189422885577, -0.082398203574121] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | patch_first, rank 1 − raw | 24 | 0.041069138795137405 [0.03620261267448465, 0.04657929437234998] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | patch_first, rank 2 − raw | 24 | 0.5186551461617152 [0.5031506640836597, 0.5335327837616205] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | patch_first, rank 4 − raw | 24 | 0.4970615531007449 [0.4835706891492009, 0.5092675048547487] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | group_first, rank 1 − raw | 24 | 0.3539393814280629 [0.32153616707461574, 0.38490584684380635] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | group_first, rank 2 − raw | 24 | 0.5710913138464093 [0.5462803516304121, 0.5961124702900027] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | group_first, rank 4 − raw | 24 | 0.5904722707346082 [0.5771747194230556, 0.6039797662834948] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | Group first − patch first, rank 0 | 24 | -0.18528928576658169 [-0.1977178901589165, -0.17302921988690892] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | Group first − patch first, rank 1 | 24 | 0.12758095686634383 [0.09548484096303582, 0.15991934745882946] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | Group first − patch first, rank 2 | 24 | -0.13285311808188757 [-0.15916815946499507, -0.10730854452898105] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_13 | Group first − patch first, rank 4 | 24 | -0.0918785681327184 [-0.1026984109232823, -0.08051801354934772] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | patch_first, rank 1 − raw | 24 | 0.07786381120483081 [0.06984253544360398, 0.08786550012106696] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | patch_first, rank 2 − raw | 24 | 0.418861606468757 [0.40281017602731783, 0.434026512534668] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | patch_first, rank 4 − raw | 24 | 0.4053296111524105 [0.3904509182398518, 0.4188533050939441] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | group_first, rank 1 − raw | 24 | 0.38308445798854035 [0.36332976827397945, 0.40210873928541935] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | group_first, rank 2 − raw | 24 | 0.5295440113792816 [0.5102658641990274, 0.5489334639317046] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | group_first, rank 4 − raw | 24 | 0.5498589879522721 [0.5335532640883078, 0.5653529177109401] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | Group first − patch first, rank 0 | 24 | -0.2460437063127756 [-0.2632563259452581, -0.22850621275914212] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | Group first − patch first, rank 1 | 24 | 0.059176940470933914 [0.03447277195130786, 0.08320584576576948] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | Group first − patch first, rank 2 | 24 | -0.13536130140225092 [-0.15950326068947712, -0.11132351588457823] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_14 | Group first − patch first, rank 4 | 24 | -0.10151432951291402 [-0.11735947225242853, -0.0863645195340117] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | patch_first, rank 1 − raw | 24 | 0.04754606386025747 [0.04212239865834514, 0.05343046014507611] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | patch_first, rank 2 − raw | 24 | 0.381733978788058 [0.3692728376326462, 0.3938054763711989] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | patch_first, rank 4 − raw | 24 | 0.3789611682295799 [0.3664006721849243, 0.39048710695157446] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | group_first, rank 1 − raw | 24 | 0.2991169976691405 [0.27753143802595637, 0.3194328387733549] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | group_first, rank 2 − raw | 24 | 0.4692239897946517 [0.44838906281317276, 0.489662300546964] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | group_first, rank 4 − raw | 24 | 0.5039533091088136 [0.49228781963077684, 0.5157558556801329] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | Group first − patch first, rank 0 | 24 | -0.20359157646695772 [-0.21956457245784503, -0.18760257940739392] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | Group first − patch first, rank 1 | 24 | 0.0479793573419253 [0.0205847400551041, 0.07513271067291497] | 0.0006999300069993001 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | Group first − patch first, rank 2 | 24 | -0.11610156546036403 [-0.14041348950316507, -0.09216884548465412] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_15 | Group first − patch first, rank 4 | 24 | -0.07859943558772405 [-0.09354805157830318, -0.06370397874464592] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | patch_first, rank 1 − raw | 24 | 0.07663746923208237 [0.06678858241066336, 0.08885929947718978] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | patch_first, rank 2 − raw | 24 | 0.3415677895148595 [0.3292498282777766, 0.3538794848136604] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | patch_first, rank 4 − raw | 24 | 0.34963107854127884 [0.3379689423367381, 0.3613929405187567] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | group_first, rank 1 − raw | 24 | 0.2648104727268219 [0.24967223399629196, 0.27920710075025756] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | group_first, rank 2 − raw | 24 | 0.37086271494627 [0.3523484667452673, 0.38815659809236724] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | group_first, rank 4 − raw | 24 | 0.409147247672081 [0.3968004902514318, 0.42091819206252695] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | Group first − patch first, rank 0 | 24 | -0.13665841023127237 [-0.1520543100622793, -0.1214703902291755] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | Group first − patch first, rank 1 | 24 | 0.051514593263467155 [0.028653415106236937, 0.07378576224048931] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | Group first − patch first, rank 2 | 24 | -0.10736348479986191 [-0.12990399412810802, -0.08549310794721048] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_16 | Group first − patch first, rank 4 | 24 | -0.07714224110047023 [-0.09608645141124726, -0.05904074460268021] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | patch_first, rank 1 − raw | 24 | 0.0645105242729187 [0.05281755241254966, 0.0759486149996519] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | patch_first, rank 2 − raw | 24 | 0.12199040502309799 [0.1062455490231514, 0.13715676224480072] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | patch_first, rank 4 − raw | 24 | 0.12014112373193105 [0.10242143198847771, 0.13703178291519483] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | group_first, rank 1 − raw | 24 | 0.03321239848931631 [0.016166109840075174, 0.05004727138827244] | 0.00029997000299970003 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | group_first, rank 2 − raw | 24 | 0.08845349897940953 [0.0688296719143788, 0.10766800362616774] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | group_first, rank 4 − raw | 24 | 0.1261542265613874 [0.10714974794536829, 0.14460466510305803] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | Group first − patch first, rank 0 | 24 | -0.05369110405445099 [-0.061021727261443934, -0.04626759371409814] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | Group first − patch first, rank 1 | 24 | -0.08498922983805339 [-0.09869058423986038, -0.07071345690637827] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | Group first − patch first, rank 2 | 24 | -0.08722801009813945 [-0.1008435827990373, -0.07312317000081142] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_17 | Group first − patch first, rank 4 | 24 | -0.04767800122499466 [-0.058421734472115835, -0.036779605473081275] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | patch_first, rank 1 − raw | 24 | 0.030076545973618824 [0.023205009164909522, 0.03659368654092153] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | patch_first, rank 2 − raw | 24 | 0.07555301735798518 [0.06333300080150367, 0.08716638889163733] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | patch_first, rank 4 − raw | 24 | 0.07984877874453862 [0.06421713065356016, 0.094773605838418] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | group_first, rank 1 − raw | 24 | 0.025941101213296253 [0.015057181442777316, 0.03625639770179987] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | group_first, rank 2 − raw | 24 | 0.0802035927772522 [0.06634623172382513, 0.09350915408382812] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | group_first, rank 4 − raw | 24 | 0.11326942344506581 [0.09818539246916771, 0.127204467356205] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | Group first − patch first, rank 0 | 24 | -0.05996860315402349 [-0.0706543410817782, -0.049077754778166616] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | Group first − patch first, rank 1 | 24 | -0.06410404791434605 [-0.07777018466343481, -0.05042597806702058] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | Group first − patch first, rank 2 | 24 | -0.05531802773475647 [-0.06803880830605825, -0.042327156042059264] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_18 | Group first − patch first, rank 4 | 24 | -0.026547958453496296 [-0.03726637338598569, -0.01569926130274933] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | patch_first, rank 1 − raw | 24 | 0.01499638706445694 [0.009011406265199185, 0.020630530516306558] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | patch_first, rank 2 − raw | 24 | 0.053296675284703575 [0.04117400404065848, 0.0646097417299946] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | patch_first, rank 4 − raw | 24 | 0.060662259658177696 [0.04665056622276704, 0.07365331407636404] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | group_first, rank 1 − raw | 24 | 0.009972631931304932 [-1.0486940542856828e-05, 0.019616336313386756] | 0.0466953304669533 | 1.0 |
| Qwen3-VL-4B | block_19 | group_first, rank 2 − raw | 24 | 0.058061383664608 [0.043966720004876454, 0.07120530835042396] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | group_first, rank 4 − raw | 24 | 0.09102759261926015 [0.07632276583462955, 0.10479425117373466] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | Group first − patch first, rank 0 | 24 | -0.0417480543255806 [-0.054155402009685834, -0.028779791730145624] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | Group first − patch first, rank 1 | 24 | -0.046771809458732605 [-0.06105353261033694, -0.03225704828898112] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | Group first − patch first, rank 2 | 24 | -0.03698334594567617 [-0.050193078070878985, -0.023364754828313992] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_19 | Group first − patch first, rank 4 | 24 | -0.011382721364498138 [-0.0230636357019345, 0.0009260431552926664] | 0.06359364063593641 | 1.0 |
| Qwen3-VL-4B | block_20 | patch_first, rank 1 − raw | 24 | -0.03498321274916331 [-0.041600575732688105, -0.02913763945301374] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_20 | patch_first, rank 2 − raw | 24 | 0.008271393676598867 [-0.0022449903811017674, 0.017937867343425753] | 0.10938906109389061 | 1.0 |
| Qwen3-VL-4B | block_20 | patch_first, rank 4 − raw | 24 | 0.008648090064525604 [-0.0035577943548560143, 0.019866270820299785] | 0.1394860513948605 | 1.0 |
| Qwen3-VL-4B | block_20 | group_first, rank 1 − raw | 24 | -0.04954623679320017 [-0.05949123812218507, -0.04004343642542762] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_20 | group_first, rank 2 − raw | 24 | 0.0008418733874956766 [-0.011226761279006799, 0.012207152508199213] | 0.8943105689431057 | 1.0 |
| Qwen3-VL-4B | block_20 | group_first, rank 4 − raw | 24 | 0.023309220870335896 [0.009403177723288537, 0.03627319913357496] | 0.0005999400059994001 | 0.031596840315968405 |
| Qwen3-VL-4B | block_20 | Group first − patch first, rank 0 | 24 | -0.012393852074941 [-0.02203051367153724, -0.0021580609803398465] | 0.013998600139986002 | 0.4059594040595941 |
| Qwen3-VL-4B | block_20 | Group first − patch first, rank 1 | 24 | -0.026956876118977863 [-0.03933503925800324, -0.013786152253548305] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_20 | Group first − patch first, rank 2 | 24 | -0.01982337236404419 [-0.03184267276277145, -0.007205580733716489] | 0.0020997900209979003 | 0.07139286071392861 |
| Qwen3-VL-4B | block_20 | Group first − patch first, rank 4 | 24 | 0.002267278730869293 [-0.008853610170384248, 0.01406837689379851] | 0.7000299970003 | 1.0 |
| Qwen3-VL-4B | block_21 | patch_first, rank 1 − raw | 24 | -0.09764616688092549 [-0.10797596046080192, -0.08869145388404528] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_21 | patch_first, rank 2 − raw | 24 | -0.04326460758845011 [-0.057000548640886946, -0.03118432847162088] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_21 | patch_first, rank 4 − raw | 24 | -0.016903271277745564 [-0.03178740354875723, -0.0030653856694698336] | 0.021597840215978402 | 0.6047395260473952 |
| Qwen3-VL-4B | block_21 | group_first, rank 1 − raw | 24 | -0.0797592227657636 [-0.0909481393173337, -0.06953121467183034] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_21 | group_first, rank 2 − raw | 24 | -0.031414277851581573 [-0.04469241437812646, -0.019188798653582733] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_21 | group_first, rank 4 − raw | 24 | 0.004689134657382965 [-0.008840601642926535, 0.017479964904487128] | 0.48535146485351466 | 1.0 |
| Qwen3-VL-4B | block_21 | Group first − patch first, rank 0 | 24 | -0.01747477799654007 [-0.027698293204108874, -0.006796720127264665] | 0.000999900009999 | 0.036996300369963 |
| Qwen3-VL-4B | block_21 | Group first − patch first, rank 1 | 24 | 0.00041216611862182617 [-0.012957677369316419, 0.01473554627348979] | 0.9541045895410459 | 1.0 |
| Qwen3-VL-4B | block_21 | Group first − patch first, rank 2 | 24 | -0.005624448259671529 [-0.01825598645955324, 0.007833408253888284] | 0.39956004399560047 | 1.0 |
| Qwen3-VL-4B | block_21 | Group first − patch first, rank 4 | 24 | 0.00411762793858846 [-0.00817656038949887, 0.017569995857775196] | 0.5271472852714728 | 1.0 |
| Qwen3-VL-4B | block_22 | patch_first, rank 1 − raw | 24 | -0.07656792302926381 [-0.0870907923206687, -0.06708132941275836] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_22 | patch_first, rank 2 − raw | 24 | -0.01118880013624827 [-0.024633062072098255, 0.0008024031296372223] | 0.0836916308369163 | 1.0 |
| Qwen3-VL-4B | block_22 | patch_first, rank 4 − raw | 24 | 0.03694204241037369 [0.018041794188320637, 0.053880202832321325] | 0.0004999500049995 | 0.031596840315968405 |
| Qwen3-VL-4B | block_22 | group_first, rank 1 − raw | 24 | -0.07233572751283646 [-0.0846675330772996, -0.060691816918551925] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_22 | group_first, rank 2 − raw | 24 | -0.02868634710709254 [-0.041689155623316765, -0.016663750633597374] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_22 | group_first, rank 4 − raw | 24 | 0.03028510759274165 [0.01595088541507721, 0.04384438308576742] | 0.00019998000199980003 | 0.031596840315968405 |
| Qwen3-VL-4B | block_22 | Group first − patch first, rank 0 | 24 | 0.012883710364500681 [-0.00032805595546960795, 0.026126829845209917] | 0.05699430056994301 | 1.0 |
| Qwen3-VL-4B | block_22 | Group first − patch first, rank 1 | 24 | 0.01711590588092804 [0.0011430472135543822, 0.03370282600323357] | 0.037696230376962306 | 0.9047095290470953 |
| Qwen3-VL-4B | block_22 | Group first − patch first, rank 2 | 24 | -0.004613836606343587 [-0.021580415094892183, 0.0131162396321694] | 0.6024397560243976 | 1.0 |
| Qwen3-VL-4B | block_22 | Group first − patch first, rank 4 | 24 | 0.006226775546868642 [-0.0088166660318772, 0.022331449575722216] | 0.43685631436856315 | 1.0 |
| Qwen3-VL-4B | block_23 | patch_first, rank 1 − raw | 24 | 0.36077566755314666 [0.31305911345407367, 0.41002039965242143] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | patch_first, rank 2 − raw | 24 | 0.28497461540003616 [0.23713201543626686, 0.33490387693357965] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | patch_first, rank 4 − raw | 24 | 0.44236365022758645 [0.407491256048282, 0.47855378955913086] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | group_first, rank 1 − raw | 24 | 0.3326318021863699 [0.2749299235797177, 0.3912819222236673] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | group_first, rank 2 − raw | 24 | 0.30924813263118267 [0.26184620026809474, 0.35807613876337807] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | group_first, rank 4 − raw | 24 | 0.4160322279979785 [0.3711035184562206, 0.46192507425633567] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | Group first − patch first, rank 0 | 24 | 0.0006601735949516296 [0.0004624286356071631, 0.0008619834979375203] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | Group first − patch first, rank 1 | 24 | -0.027483691771825153 [-0.04283155339459578, -0.01187963386376699] | 0.0005999400059994001 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | Group first − patch first, rank 2 | 24 | 0.024933690826098125 [0.013238044828176499, 0.03698004496594269] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | block_23 | Group first − patch first, rank 4 | 24 | -0.02567124863465627 [-0.04217415458212296, -0.008375786493221923] | 0.0033996600339966003 | 0.10538946105389461 |
| Qwen3-VL-4B | pre_merger_norm | patch_first, rank 1 − raw | 24 | -0.03241613258918127 [-0.038811252700785795, -0.026313730329275132] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | pre_merger_norm | patch_first, rank 2 − raw | 24 | 0.0015285462141036987 [-0.0018686818579832713, 0.004914109222590923] | 0.36976302369763026 | 1.0 |
| Qwen3-VL-4B | pre_merger_norm | patch_first, rank 4 − raw | 24 | 0.017722855011622112 [0.011325324326753617, 0.023880324636896454] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | pre_merger_norm | group_first, rank 1 − raw | 24 | -0.029187344014644623 [-0.037899504291514556, -0.02090200663854679] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | pre_merger_norm | group_first, rank 2 − raw | 24 | -0.008241598804791769 [-0.014262426147858302, -0.002151542901992799] | 0.007599240075992401 | 0.22797720227977203 |
| Qwen3-VL-4B | pre_merger_norm | group_first, rank 4 − raw | 24 | -0.002515400449434916 [-0.010591556193927924, 0.005576561453441779] | 0.5471452854714528 | 1.0 |
| Qwen3-VL-4B | pre_merger_norm | Group first − patch first, rank 0 | 24 | 0.02645184099674225 [0.023760364390909672, 0.02905481979250908] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | pre_merger_norm | Group first − patch first, rank 1 | 24 | 0.02968062957127889 [0.023925429955124856, 0.03520906524111827] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | pre_merger_norm | Group first − patch first, rank 2 | 24 | 0.016681695977846783 [0.009161323867738247, 0.024258743474880856] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | pre_merger_norm | Group first − patch first, rank 4 | 24 | 0.006213585535685222 [-0.0007714836547772089, 0.01333887819200754] | 0.08499150084991501 | 1.0 |
| Qwen3-VL-4B | final_merger | patch_first, rank 1 − raw | 24 | 0.011317652960618338 [0.004154555561641852, 0.018769086152315134] | 0.0029997000299970002 | 0.098990100989901 |
| Qwen3-VL-4B | final_merger | patch_first, rank 2 − raw | 24 | 0.07990096012751262 [0.07486144999663036, 0.08506400088469188] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | final_merger | patch_first, rank 4 − raw | 24 | 0.06378441552321117 [0.05547915765394767, 0.07290333379060031] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | final_merger | group_first, rank 1 − raw | 24 | 0.011317652960618338 [0.004154555561641852, 0.018769086152315134] | 0.0029997000299970002 | 0.098990100989901 |
| Qwen3-VL-4B | final_merger | group_first, rank 2 − raw | 24 | 0.07990096012751262 [0.07486144999663036, 0.08506400088469188] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | final_merger | group_first, rank 4 − raw | 24 | 0.06378441552321117 [0.05547915765394767, 0.07290333379060031] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-4B | final_merger | Group first − patch first, rank 0 | 24 | 0.0 [0.0, 0.0] | 1.0 | 1.0 |
| Qwen3-VL-4B | final_merger | Group first − patch first, rank 1 | 24 | 0.0 [0.0, 0.0] | 1.0 | 1.0 |
| Qwen3-VL-4B | final_merger | Group first − patch first, rank 2 | 24 | 0.0 [0.0, 0.0] | 1.0 | 1.0 |
| Qwen3-VL-4B | final_merger | Group first − patch first, rank 4 | 24 | 0.0 [0.0, 0.0] | 1.0 | 1.0 |
| InternVL3-8B | block_0 | Patch first, rank 1 − raw | 24 | 1.2181699275970459e-05 [0.0, 3.654509782791138e-05] | 0.6286371362863714 | 1.0 |
| InternVL3-8B | block_1 | Patch first, rank 1 − raw | 24 | 0.0005115717649459839 [0.0002455682183305422, 0.0008134171366691589] | 0.000999900009999 | 0.036996300369963 |
| InternVL3-8B | block_2 | Patch first, rank 1 − raw | 24 | 0.0049293215076128645 [0.0026756650457779568, 0.007420167078574497] | 0.00019998000199980003 | 0.031596840315968405 |
| InternVL3-8B | block_3 | Patch first, rank 1 − raw | 24 | 0.001847808559735616 [0.0009762113293011983, 0.0028228047614296268] | 0.0005999400059994001 | 0.031596840315968405 |
| InternVL3-8B | block_4 | Patch first, rank 1 − raw | 24 | 0.002746356030305227 [0.0018339430913329124, 0.0036810865004857376] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_5 | Patch first, rank 1 − raw | 24 | 0.12901690105597177 [0.11530306159208217, 0.14272290219863257] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_6 | Patch first, rank 1 − raw | 24 | 0.0417976975440979 [0.036525576996306576, 0.047145968799789745] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_7 | Patch first, rank 1 − raw | 24 | 0.08392052849133809 [0.0724919308597843, 0.09486403844008842] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_8 | Patch first, rank 1 − raw | 24 | 0.08783365041017532 [0.07855060144017141, 0.09643049575388431] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_9 | Patch first, rank 1 − raw | 24 | 0.09405769407749176 [0.0854458931212624, 0.10188058310498793] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_10 | Patch first, rank 1 − raw | 24 | 0.09393077592055003 [0.08559970787415902, 0.10157628326366346] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_11 | Patch first, rank 1 − raw | 24 | 0.1214886133869489 [0.1099746137857437, 0.13312583981702725] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_12 | Patch first, rank 1 − raw | 24 | 0.06767971813678741 [0.04583804669479529, 0.09038561998556056] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_13 | Patch first, rank 1 − raw | 24 | 0.13210383305946985 [0.10949476175010205, 0.15448419402043023] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_14 | Patch first, rank 1 − raw | 24 | 0.09472111115852992 [0.08319336883723737, 0.1050914120549957] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_15 | Patch first, rank 1 − raw | 24 | 0.08011150111754735 [0.0746027449145913, 0.08565285994360844] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_16 | Patch first, rank 1 − raw | 24 | 0.0641316423813502 [0.057896780843536055, 0.07040008368591467] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_17 | Patch first, rank 1 − raw | 24 | 0.046554324527581535 [0.04064331625898679, 0.05271706357598305] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_18 | Patch first, rank 1 − raw | 24 | 0.026394106447696686 [0.020435991324484346, 0.032627333576480545] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_19 | Patch first, rank 1 − raw | 24 | 0.006593244771162669 [0.0006073604648311934, 0.01280175819993019] | 0.0331966803319668 | 0.8631136886311368 |
| InternVL3-8B | block_20 | Patch first, rank 1 − raw | 24 | -0.005785206953684489 [-0.011088245858748754, -0.00026312371095021616] | 0.035096490350964904 | 0.8774122587741227 |
| InternVL3-8B | block_21 | Patch first, rank 1 − raw | 24 | -0.012437455356121063 [-0.017442893174787363, -0.007333268597722057] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_22 | Patch first, rank 1 − raw | 24 | -0.02133885274330775 [-0.02599556880692641, -0.016626109803716347] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | block_23 | Patch first, rank 1 − raw | 24 | -0.03355629493792852 [-0.03741775142649809, -0.029612409944335623] | 9.999000099990002e-05 | 0.031596840315968405 |
| InternVL3-8B | final_projector | Patch first, rank 1 − raw | 24 | 0.08187910666068395 [0.06201999566207329, 0.1015828724950552] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_0 | Patch first, rank 1 − raw | 24 | 0.004227789739767711 [0.003299996256828308, 0.005328503002723058] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_1 | Patch first, rank 1 − raw | 24 | 0.006342582404613495 [0.004115260081986586, 0.008845569752156732] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_2 | Patch first, rank 1 − raw | 24 | 0.029963341852029163 [0.026422661542892453, 0.03350853770971298] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_3 | Patch first, rank 1 − raw | 24 | 0.023080522815386455 [0.01996297308554252, 0.02612026911228895] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_4 | Patch first, rank 1 − raw | 24 | 0.01216791570186615 [0.010862763288120428, 0.013431642949581147] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_5 | Patch first, rank 1 − raw | 24 | 0.01959682007630666 [0.017908568494021893, 0.02116034602125486] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_6 | Patch first, rank 1 − raw | 24 | 0.01591869443655014 [0.014615756273269654, 0.01731016139189402] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_7 | Patch first, rank 1 − raw | 24 | 0.018159404397010803 [0.015008074914415677, 0.021642279438674448] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_8 | Patch first, rank 1 − raw | 24 | -0.0019525910417238872 [-0.0036119886363546053, -0.0001974207038680715] | 0.023897610238976102 | 0.6452354764523548 |
| Qwen3-VL-8B | deepstack_8 | Patch first, rank 1 − raw | 24 | 0.11614017561078072 [0.09763013354192178, 0.1349005580569307] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_9 | Patch first, rank 1 − raw | 24 | 0.02633419632911682 [0.023932085186243058, 0.028787585534155367] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_10 | Patch first, rank 1 − raw | 24 | 0.02920900781949361 [0.026444840865830578, 0.031857641041278834] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_11 | Patch first, rank 1 − raw | 24 | 0.02687627573808034 [0.02446212209761143, 0.029333985596895217] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_12 | Patch first, rank 1 − raw | 24 | 0.025071024894714355 [0.021469475142657755, 0.028621072197953863] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_13 | Patch first, rank 1 − raw | 24 | 0.025734019776185352 [0.023605295456945896, 0.027950644120573995] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_14 | Patch first, rank 1 − raw | 24 | 0.031110485394795735 [0.028853890982766948, 0.03340306015064319] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_15 | Patch first, rank 1 − raw | 24 | 0.03878644108772278 [0.03558369372040033, 0.041975537935892746] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_16 | Patch first, rank 1 − raw | 24 | 0.005450092256069183 [-9.344313293695443e-05, 0.01040387743463118] | 0.041495850414958506 | 0.9544045595440457 |
| Qwen3-VL-8B | deepstack_16 | Patch first, rank 1 − raw | 24 | 0.013436667621135712 [0.00962065023680528, 0.01734388154000044] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_17 | Patch first, rank 1 − raw | 24 | 0.012644867102305094 [0.008122213619450728, 0.01653521042317152] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_18 | Patch first, rank 1 − raw | 24 | 0.008739173412322998 [0.004531864201029141, 0.012664154979089896] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_19 | Patch first, rank 1 − raw | 24 | -0.020479269325733185 [-0.026047102672358356, -0.014727358395854633] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_20 | Patch first, rank 1 − raw | 24 | -0.04909558594226837 [-0.05882465286801259, -0.0393721998979648] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_21 | Patch first, rank 1 − raw | 24 | -0.06623050322135289 [-0.07723616305738688, -0.05588027915606896] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_22 | Patch first, rank 1 − raw | 24 | -0.06938815116882324 [-0.08011513110250235, -0.05972743146121502] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_23 | Patch first, rank 1 − raw | 24 | -0.025972639520963032 [-0.03360674474388361, -0.018659397400915625] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_24 | Patch first, rank 1 − raw | 24 | 0.03586421410242716 [0.023989935343464216, 0.047639863255123295] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | deepstack_24 | Patch first, rank 1 − raw | 24 | 0.20336546252171198 [0.19325596125175556, 0.21328697285304465] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_25 | Patch first, rank 1 − raw | 24 | -0.05080825835466385 [-0.0625227356950442, -0.03977591625104348] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | block_26 | Patch first, rank 1 − raw | 24 | 0.6758557725697756 [0.6513413706949602, 0.6995845632782827] | 9.999000099990002e-05 | 0.031596840315968405 |
| Qwen3-VL-8B | final_merger | Patch first, rank 1 − raw | 24 | -0.01462735484043757 [-0.016712262046833834, -0.012659778321782748] | 9.999000099990002e-05 | 0.031596840315968405 |

</details>


<a id="calibration"></a>

## 4. Official PixelPrune calibration and selector timing

Image column only: 22 DocVQA validation, 21 ChartQA val, 21 TextVQA validation. Excluded all OCRBench-1000, legacy, panel and extra-tail RGB hashes. Calibration targets the unweighted mean of per-image retention. The selector uses CPU pred_2d, max distance and anchoring.

### Frozen thresholds verified against the per-image trials

| Model | Budget % | Scored n | Tau | Mean K/N | ΣK/ΣN |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | 64 | 0.29687500703125 | 0.4994575668964475 | 0.4826548407992426 |
| Qwen3-VL-4B | 35 | 64 | 0.5781250042187499 | 0.35207291550874686 | 0.3299815636055608 |
| Qwen3-VL-4B | 25 | 64 | 0.695312503046875 | 0.25104961683650356 | 0.224644974836813 |
| InternVL3-8B | 50 | 64 | 0.17187500828125002 | 0.4958956577547886 | 0.5067394868827161 |
| InternVL3-8B | 35 | 64 | 0.45312500546875 | 0.35030057765043116 | 0.35488401813271603 |
| InternVL3-8B | 25 | 64 | 0.62500000375 | 0.2459864727015606 | 0.2455150462962963 |
| Qwen3-VL-8B | 50 | 64 | 0.29687500703125 | 0.4994575668964475 | 0.4826548407992426 |
| Qwen3-VL-8B | 35 | 64 | 0.5781250042187499 | 0.35207291550874686 | 0.3299815636055608 |
| Qwen3-VL-8B | 25 | 64 | 0.695312503046875 | 0.25104961683650356 | 0.224644974836813 |

### Qwen4 selector latency by threshold and stratum

| Tau | Stratum | Scored n | Cpu ms | Gpu ms | Gpu minus cpu ms | Exact masks | Equal k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | ChartQA | 8 | 2.705646250007021 | 0.9720553750156569 | -1.7335908749913642 | 8 | 8 |
| 0.0 | DocVQA_highN | 3 | 166.20071900001676 | 8.25583566665955 | -157.9448833333572 | 3 | 3 |
| 0.0 | DocVQA_other | 5 | 52.49682040000607 | 40.587724200031516 | -11.909096199974556 | 5 | 5 |
| 0.0 | OCRBench | 8 | 10.236274249976418 | 1.1396008750068631 | -9.096673374969555 | 8 | 8 |
| 0.0 | TextVQA | 8 | 4.803302250010688 | 0.9892453749813512 | -3.814056875029337 | 8 | 8 |
| 0.0 | all | 32 | 28.220251281251052 | 7.891041906255225 | -20.329209374995827 | 32 | 32 |
| 0.29687500703125 | ChartQA | 8 | 41.697633999987715 | 107.5615642500054 | 65.86393025001769 | 8 | 8 |
| 0.29687500703125 | DocVQA_highN | 3 | 736.882874999992 | 1926.6735366666126 | 1189.7906616666205 | 3 | 3 |
| 0.29687500703125 | DocVQA_other | 5 | 253.0292794000161 | 667.8262460000042 | 414.7969665999881 | 5 | 5 |
| 0.29687500703125 | OCRBench | 8 | 60.78488962502604 | 163.00499837501548 | 102.22010874998944 | 8 | 8 |
| 0.29687500703125 | TextVQA | 8 | 70.40906887499432 | 185.5556292499756 | 115.14656037498128 | 8 | 8 |
| 0.29687500703125 | all | 32 | 151.8414925625038 | 399.00404296874467 | 247.1625504062409 | 32 | 32 |

### Paired selector timing differences

Holm adjustment uses the **Selector device timing** family.

| Tau | Stratum | Paired contrast | Scored n | Δ Selector ms [95% CI] | Selector ms p | Selector ms Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | ChartQA | GPU − CPU | 8 | -1.7335908749913642 [-2.1831981968709613, -1.3677538312236948] | 9.999000099990002e-05 | 0.0011998800119988001 |
| 0.0 | DocVQA_highN | GPU − CPU | 3 | -157.9448833333572 [-306.524072000002, -81.30272899995816] | 9.999000099990002e-05 | 0.0011998800119988001 |
| 0.0 | DocVQA_other | GPU − CPU | 5 | -11.909096199974556 [-70.72753200000079, 59.734919999982594] | 0.7261273872612739 | 0.7261273872612739 |
| 0.0 | OCRBench | GPU − CPU | 8 | -9.096673374969555 [-23.851493668756518, -0.5902077030743422] | 0.0750924907509249 | 0.1501849815018498 |
| 0.0 | TextVQA | GPU − CPU | 8 | -3.814056875029337 [-4.86099821253525, -2.876479750028693] | 9.999000099990002e-05 | 0.0011998800119988001 |
| 0.0 | all | GPU − CPU | 32 | -20.329209374995827 [-35.934437408569586, -5.146324571098773] | 0.009799020097990201 | 0.039196080391960805 |
| 0.29687500703125 | ChartQA | GPU − CPU | 8 | 65.86393025001769 [56.59325749998345, 79.66558825006587] | 9.999000099990002e-05 | 0.0011998800119988001 |
| 0.29687500703125 | DocVQA_highN | GPU − CPU | 3 | 1189.7906616666205 [619.631922999929, 2306.052924000028] | 9.999000099990002e-05 | 0.0011998800119988001 |
| 0.29687500703125 | DocVQA_other | GPU − CPU | 5 | 414.7969665999881 [265.91726280000785, 563.6766703999683] | 9.999000099990002e-05 | 0.0011998800119988001 |
| 0.29687500703125 | OCRBench | GPU − CPU | 8 | 102.22010874998944 [29.95203699998683, 204.30587849996584] | 0.024797520247975203 | 0.07439256074392561 |
| 0.29687500703125 | TextVQA | GPU − CPU | 8 | 115.14656037498128 [97.49467437192614, 132.82822165312814] | 9.999000099990002e-05 | 0.0011998800119988001 |
| 0.29687500703125 | all | GPU − CPU | 32 | 247.1625504062409 [170.76176747498667, 342.89549727658857] | 9.999000099990002e-05 | 0.0011998800119988001 |


<a id="ocrbench"></a>

## 5. Official 1,000-prompt OCRBench confirmation

Official OCRBench v1 scores were re-evaluated from decoded answers, including the case-sensitive HME100k rule. Each CI resamples distinct RGB hashes with replacement, carrying every question attached to a sampled image. Accuracy is prompt-weighted within each draw. McNemar uses prompt discordances and assumes independent pairs. The JSON also gives the image-cluster bootstrap p-value.

The official benchmark includes its legacy-400 subset. The unseen panel also contains 32 of these official benchmark questions. Its Qwen4 matrix reuses 192 official observations.

### Official OCRBench

| Arm | Correct | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_L5_adapt_50 | 817 | 1000 | 0.817 | 287.928 | 894.868 | 11047.6 | 0.812163 | 0.548268 |
| full | 839 | 1000 | 0.839 | 474.566 | 1658.25 | 13144.4 | 1 | 1 |
| geoprune_pre_merger_adapt_50 | 826 | 1000 | 0.826 | 396.329 | 1277.44 | 11734.4 | 0.812163 | 0.548268 |
| naive_resize_50 | 789 | 1000 | 0.789 | 238.474 | 729.462 | 10813.2 | 0.502307 | 0.500693 |
| naive_resize_adapt_50 | 827 | 1000 | 0.827 | 240.513 | 745.244 | 10813.2 | 0.812691 | 0.547907 |
| pixelprune_adapt_50 | 830 | 1000 | 0.83 | 271.995 | 951.256 | 10701.6 | 0.822694 | 0.456999 |
| pixelprune_tau0 | 838 | 1000 | 0.838 | 289.861 | 1304.18 | 10991.5 | 0.909383 | 0.659827 |
| pixelprune_tau_50 | 785 | 1000 | 0.785 | 276.758 | 967.812 | 10701.6 | 0.667505 | 0.429367 |
| previt_grad_adapt_50 | 824 | 1000 | 0.824 | 247.583 | 762.062 | 10789 | 0.812163 | 0.548268 |

### Official OCRBench component means

| Arm | Preparation ms | Resize ms | Selector ms | ViT ms | LLM prefill ms | Model mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| clearexit_L5_adapt_50 | 30.2754 | 10.06 | 6.68598 | 133.86 | 121.487 | 257.491 |
| full | 30.3209 | 10.0461 | 0 | 236.307 | 204.997 | 444.008 |
| geoprune_pre_merger_adapt_50 | 30.2353 | 10.0043 | 5.96151 | 241.87 | 121.871 | 365.931 |
| naive_resize_50 | 25.7998 | 16.3224 | 0 | 89.6087 | 120.478 | 212.446 |
| naive_resize_adapt_50 | 26.1821 | 16.108 | 0 | 90.5564 | 121.171 | 214.102 |
| pixelprune_adapt_50 | 100.65 | 10.0931 | 70.2708 | 63.9844 | 104.645 | 171.122 |
| pixelprune_tau0 | 44.521 | 10.0588 | 14.16 | 105.367 | 136.889 | 245.114 |
| pixelprune_tau_50 | 105.406 | 10.0383 | 75.1457 | 63.9011 | 104.599 | 171.125 |
| previt_grad_adapt_50 | 30.3227 | 10.0566 | 0.918408 | 93.3466 | 121.606 | 217.098 |

### Official OCRBench image-cluster intervals

| Arm | Scored n | Score | Score ci95 | E2E mean ms | E2e ttft ms ci95 |
| --- | --- | --- | --- | --- | --- |
| clearexit_L5_adapt_50 | 1000 | 0.817 | [0.7927927927927928, 0.8407960199004975] | 287.928 | [234.89304504251965, 347.9207155964065] |
| full | 1000 | 0.839 | [0.8148892867488969, 0.8621360222142315] | 474.566 | [368.226093049209, 595.2608637616379] |
| geoprune_pre_merger_adapt_50 | 1000 | 0.826 | [0.802020202020202, 0.8501006552663001] | 396.329 | [309.1471790652963, 494.9739522556945] |
| naive_resize_50 | 1000 | 0.789 | [0.763409425399277, 0.8142570281124498] | 238.474 | [199.8918616782648, 282.1701666394799] |
| naive_resize_adapt_50 | 1000 | 0.827 | [0.8025666337611056, 0.850807561593852] | 240.513 | [201.8323669784872, 284.2500180962086] |
| pixelprune_adapt_50 | 1000 | 0.83 | [0.8062928940266982, 0.8528834145281529] | 271.995 | [237.67874601950263, 310.54283582245785] |
| pixelprune_tau0 | 1000 | 0.838 | [0.8147764206332564, 0.8604878297153643] | 289.861 | [249.9625042587943, 335.80419999245555] |
| pixelprune_tau_50 | 1000 | 0.785 | [0.7586547972304649, 0.810568295114656] | 276.758 | [242.65103306881477, 315.23953434672296] |
| previt_grad_adapt_50 | 1000 | 0.824 | [0.7995991479434196, 0.8478044366478661] | 247.583 | [206.19075594658102, 294.4363884636393] |

### Official category breakdown (correct / prompts)

| Subset | clearexit_L5_adapt_50 | full | geoprune_pre_merger_adapt_50 | naive_resize_50 | naive_resize_adapt_50 | pixelprune_adapt_50 | pixelprune_tau0 | pixelprune_tau_50 | previt_grad_adapt_50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Handwritten Mathematical Expression Recognition | 51/100 | 51/100 | 51/100 | 48/100 | 51/100 | 51/100 | 51/100 | 43/100 | 51/100 |
| Key Information Extraction | 163/200 | 168/200 | 166/200 | 151/200 | 160/200 | 170/200 | 171/200 | 172/200 | 163/200 |
| Doc-oriented VQA | 153/200 | 169/200 | 160/200 | 162/200 | 167/200 | 162/200 | 166/200 | 159/200 | 159/200 |
| Scene Text-centric VQA | 176/200 | 176/200 | 174/200 | 160/200 | 174/200 | 172/200 | 176/200 | 170/200 | 176/200 |
| Handwriting Recognition | 37/50 | 37/50 | 37/50 | 34/50 | 37/50 | 37/50 | 36/50 | 32/50 | 37/50 |
| Non-Semantic Text Recognition | 47/50 | 47/50 | 47/50 | 47/50 | 47/50 | 47/50 | 47/50 | 39/50 | 47/50 |
| Artistic Text Recognition | 48/50 | 49/50 | 49/50 | 49/50 | 49/50 | 49/50 | 49/50 | 46/50 | 49/50 |
| Digit String Recognition | 44/50 | 44/50 | 44/50 | 42/50 | 44/50 | 44/50 | 44/50 | 44/50 | 44/50 |
| Regular Text Recognition | 49/50 | 49/50 | 49/50 | 50/50 | 49/50 | 49/50 | 49/50 | 39/50 | 49/50 |
| Irregular Text Recognition | 49/50 | 49/50 | 49/50 | 46/50 | 49/50 | 49/50 | 49/50 | 41/50 | 49/50 |

### Legacy, fresh and image-disjoint questions (correct / prompts)

| Subset | clearexit_L5_adapt_50 | full | geoprune_pre_merger_adapt_50 | naive_resize_50 | naive_resize_adapt_50 | pixelprune_adapt_50 | pixelprune_tau0 | pixelprune_tau_50 | previt_grad_adapt_50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| in_legacy_400 | 333/400 | 341/400 | 333/400 | 328/400 | 337/400 | 335/400 | 341/400 | 315/400 | 334/400 |
| in_fresh_600 | 484/600 | 498/600 | 493/600 | 461/600 | 490/600 | 495/600 | 497/600 | 470/600 | 490/600 |
| image_disjoint_from_legacy_400 | 451/558 | 464/558 | 463/558 | 433/558 | 459/558 | 458/558 | 461/558 | 432/558 | 456/558 |

### Official OCRBench paired contrasts

Holm adjustment uses the **OCRBench primary** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive_resize_adapt_50 − naive_resize_50 | 1000 | 0.038 [0.021276057369282453, 0.05566801619433198] | 1.951909074364107e-05 | 0.00013663363520548748 | 58 / 20 | 2.0396882990073664 [1.672579412945629, 2.432139625268872] | 9.999000099990002e-05 | 0.0007999200079992001 |
| pixelprune_adapt_50 − pixelprune_tau_50 | 1000 | 0.045 [0.030119897063984092, 0.060544904137235116] | 6.108279451688681e-09 | 4.8866235613509446e-08 | 54 / 9 | -4.762320534995752 [-5.356297707548609, -4.188516545259302] | 9.999000099990002e-05 | 0.0007999200079992001 |
| naive_resize_adapt_50 − pixelprune_adapt_50 | 1000 | -0.003 [-0.017544287548138637, 0.010214765703495278] | 0.7492586247608415 | 1.0 | 18 / 21 | -31.48185619400249 [-48.11424595698657, -13.65406466112359] | 0.0007999200079992001 | 0.0015998400159984002 |
| naive_resize_adapt_50 − clearexit_L5_adapt_50 | 1000 | 0.01 [-0.004897399939830777, 0.02453400723673516] | 0.22032849417661104 | 0.8813139767064442 | 32 / 22 | -47.41474397501269 [-63.71051195098132, -33.1017123944126] | 9.999000099990002e-05 | 0.0007999200079992001 |
| naive_resize_adapt_50 − previt_grad_adapt_50 | 1000 | 0.003 [-0.010030342030106382, 0.016000400400400395] | 0.755228657504631 | 1.0 | 22 / 19 | -7.069752272002233 [-10.434831741374555, -4.212448660492614] | 0.00029997000299970003 | 0.0008999100089991002 |
| naive_resize_adapt_50 − geoprune_pre_merger_adapt_50 | 1000 | 0.001 [-0.012884363152264539, 0.014112903225806451] | 1.0 | 1.0 | 23 / 22 | -155.81517846100974 [-210.7583794105791, -107.13695045764337] | 9.999000099990002e-05 | 0.0007999200079992001 |
| naive_resize_adapt_50 − pixelprune_tau0 | 1000 | -0.011 [-0.023976023976023976, 0.0010183299389002036] | 0.0895310789346695 | 0.4476553946733475 | 12 / 23 | -49.34747853901798 [-78.33077820008711, -19.969540524505774] | 0.0012998700129987 | 0.0015998400159984002 |
| naive_resize_adapt_50 − full | 1000 | -0.012 [-0.023880597014925373, -0.0009999750249750253] | 0.050102459732443094 | 0.30061475839465857 | 10 / 22 | -234.05289873700633 [-310.97689057934315, -166.19805255458945] | 9.999000099990002e-05 | 0.0007999200079992001 |

### Exact native bypass against full at N ≤ 256

| Arm | Scored n | Prediction | First token id | Score | Kept tokens | Native k | Execution signature | Bypass flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive_resize_adapt_50 | 578 | 578 | 578 | 578 | 578 | 578 | 578 | — |
| pixelprune_adapt_50 | 578 | 578 | 578 | 578 | 578 | 578 | 578 | 578 |

### Mechanism strata

| Stratum | Arm | Correct | Scored n | Score | E2E mean ms | E2E p95 ms | Mean K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N≤256 | clearexit_L5_adapt_50 | 473 | 578 | 0.818339 | 99.2415 | 105.279 | 98.5156 |
| N≤256 | full | 473 | 578 | 0.818339 | 99.3546 | 105.71 | 98.5156 |
| N≤256 | geoprune_pre_merger_adapt_50 | 473 | 578 | 0.818339 | 99.5867 | 106.08 | 98.5156 |
| N≤256 | naive_resize_50 | 442 | 578 | 0.764706 | 98.6116 | 103.857 | 49.3737 |
| N≤256 | naive_resize_adapt_50 | 473 | 578 | 0.818339 | 99.4956 | 106.297 | 98.5156 |
| N≤256 | pixelprune_adapt_50 | 473 | 578 | 0.818339 | 99.4779 | 105.859 | 98.5156 |
| N≤256 | pixelprune_tau0 | 472 | 578 | 0.816609 | 101.424 | 108.88 | 97.0952 |
| N≤256 | pixelprune_tau_50 | 430 | 578 | 0.743945 | 108.506 | 123.857 | 77.7682 |
| N≤256 | previt_grad_adapt_50 | 473 | 578 | 0.818339 | 99.2823 | 105.463 | 98.5156 |
| N>256 | clearexit_L5_adapt_50 | 344 | 422 | 0.815166 | 546.366 | 1826.56 | 937.858 |
| N>256 | full | 366 | 422 | 0.867299 | 988.482 | 3503.26 | 1821.76 |
| N>256 | geoprune_pre_merger_adapt_50 | 353 | 422 | 0.836493 | 802.767 | 2720.47 | 937.858 |
| N>256 | naive_resize_50 | 347 | 422 | 0.822275 | 430.039 | 1435.63 | 912.076 |
| N>256 | naive_resize_adapt_50 | 354 | 422 | 0.838863 | 433.661 | 1452.34 | 937.152 |
| N>256 | pixelprune_adapt_50 | 357 | 422 | 0.845972 | 508.287 | 2111.86 | 759.273 |
| N>256 | pixelprune_tau0 | 366 | 422 | 0.867299 | 547.957 | 2051.13 | 1158.09 |
| N>256 | pixelprune_tau_50 | 355 | 422 | 0.841232 | 507.206 | 2049.24 | 733.623 |
| N>256 | previt_grad_adapt_50 | 351 | 422 | 0.831754 | 450.706 | 1515.59 | 937.858 |
| N>256, raw K<256 | clearexit_L5_adapt_50 | 101 | 123 | 0.821138 | 131.037 | 165.92 | 273.171 |
| N>256, raw K<256 | full | 108 | 123 | 0.878049 | 155.712 | 251.755 | 449.35 |
| N>256, raw K<256 | geoprune_pre_merger_adapt_50 | 105 | 123 | 0.853659 | 140.695 | 203.603 | 273.171 |
| N>256, raw K<256 | naive_resize_50 | 99 | 123 | 0.804878 | 113.425 | 139.006 | 227.13 |
| N>256, raw K<256 | naive_resize_adapt_50 | 104 | 123 | 0.845528 | 116.354 | 144.152 | 275.041 |
| N>256, raw K<256 | pixelprune_adapt_50 | 104 | 123 | 0.845528 | 152.002 | 182.107 | 256 |
| N>256, raw K<256 | pixelprune_tau0 | 107 | 123 | 0.869919 | 132.451 | 191.117 | 341.171 |
| N>256, raw K<256 | pixelprune_tau_50 | 102 | 123 | 0.829268 | 149.728 | 180.899 | 168 |
| N>256, raw K<256 | previt_grad_adapt_50 | 105 | 123 | 0.853659 | 116.047 | 146.588 | 273.171 |

### Mechanism contrasts within native size and raw-K strata

Holm adjustment uses the **OCRBench mechanism** family.

| Stratum | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N≤256 | naive_resize_adapt_50 − naive_resize_50 | 578 | 0.05363321799307959 [0.029209621993127148, 0.07939327766886055] | 8.837556327558754e-05 | 0.0007070045062047003 | 46 / 15 | 0.8839707439504948 [0.6598064610652249, 1.0963089334948375] | 9.999000099990002e-05 | 0.0008999100089991002 |
| N≤256 | pixelprune_adapt_50 − pixelprune_tau_50 | 578 | 0.07439446366782007 [0.05008635578583765, 0.09965635738831616] | 4.236709844063213e-09 | 3.813038859656892e-08 | 50 / 7 | -9.028551719739577 [-9.454181195980324, -8.626504240527419] | 9.999000099990002e-05 | 0.0008999100089991002 |
| N≤256 | naive_resize_adapt_50 − pixelprune_adapt_50 | 578 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 0.017720247419076768 [-0.17933130969605698, 0.2207716452718612] | 0.8554144585541446 | 0.8554144585541446 |
| N>256 | naive_resize_adapt_50 − naive_resize_50 | 422 | 0.016587677725118485 [-0.002421307506053269, 0.03755868544600939] | 0.143463134765625 | 0.875 | 12 / 5 | 3.6226379360283896 [2.819919722350687, 4.489989621351555] | 9.999000099990002e-05 | 0.0008999100089991002 |
| N>256 | pixelprune_adapt_50 − pixelprune_tau_50 | 422 | 0.004739336492890996 [-0.006696803092042185, 0.016666666666666666] | 0.6875 | 1.0 | 4 / 2 | 1.0810008507434212 [0.1663170610753336, 2.0164340137615504] | 0.020997900209979003 | 0.041995800419958006 |
| N>256 | naive_resize_adapt_50 − pixelprune_adapt_50 | 422 | -0.0071090047393364926 [-0.040380047505938245, 0.02531645569620253] | 0.7492586247608415 | 1.0 | 18 / 21 | -74.62582582230027 [-112.18328033372389, -33.24680453145808] | 0.0007999200079992001 | 0.0023997600239976003 |
| N>256, raw K<256 | naive_resize_adapt_50 − naive_resize_50 | 123 | 0.04065040650406504 [0.0, 0.08403361344537816] | 0.125 | 0.875 | 6 / 1 | 2.9289768780328327 [2.3479763312497814, 3.532454331636867] | 9.999000099990002e-05 | 0.0008999100089991002 |
| N>256, raw K<256 | pixelprune_adapt_50 − pixelprune_tau_50 | 123 | 0.016260162601626018 [-0.024, 0.056910569105691054] | 0.6875 | 1.0 | 4 / 2 | 2.2742316422847315 [1.7574689219123667, 2.817770443759033] | 9.999000099990002e-05 | 0.0008999100089991002 |
| N>256, raw K<256 | naive_resize_adapt_50 − pixelprune_adapt_50 | 123 | 0.0 [-0.04065040650406504, 0.04065040650406504] | 1.0 | 1.0 | 3 / 3 | -35.64761638213484 [-37.03695812986315, -34.200677526833104] | 9.999000099990002e-05 | 0.0008999100089991002 |


<a id="matrix"></a>

## 6. Unseen three-model, three-budget panel

The frozen panel stratifies DocVQA on native Qwen4 N, including for InternVL3. Equal-task macro gives each of four tasks ¼ weight and retains the panel mix within DocVQA. The natural-DocVQA estimate uses the 16/200 high-N prompts in the seeded, unselected night DocVQA sample as an estimate of prompt prevalence. We show the reweighted DocVQA score alone, the equal-task macro with that prevalence, and the result keeping the observed panel task weights. The archive gives a question count for the validation split and a unique-image tail census. It does not give the total number of eligible unique images.

The floor union counts K = min(N,256) or nominal_k < 256. Nominal K is the integer budget target before floor, snapping or grid rounding. Full and τ=0 have no budget target. The alternative union with the logged target_k is given separately, since that field can already include the floor or be null for threshold selection. The unattainable count uses the InternVL3 tile planner flag. Peak memory is the maximum successful first-token allocation. Preparation includes resize. Selector work can be inside preparation or ViT. The six components overlap.

### Qwen3-VL-4B on the scheduled panel

| Budget % | Arm | Scheduled | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | clearexit_L5_matched_25 | 160 | 160 | 0.822572 | 699.789 | 4861.62 | 11050.2 | 0.434817 | 0.267359 |
| 35 | clearexit_L5_matched_35 | 160 | 160 | 0.840372 | 816.984 | 5655.66 | 11050.2 | 0.491924 | 0.361614 |
| 50 | clearexit_L5_matched_50 | 160 | 160 | 0.881349 | 1019.57 | 7186.83 | 11050.2 | 0.594939 | 0.507918 |
| — | full | 160 | 160 | 0.877182 | 1927.83 | 14374.1 | 13148.6 | 1 | 1 |
| 25 | naive_resize_25 | 160 | 160 | 0.817173 | 392.509 | 2236.05 | 9651.79 | 0.252634 | 0.251593 |
| 35 | naive_resize_35 | 160 | 160 | 0.82775 | 539.597 | 3281.06 | 10121.4 | 0.350876 | 0.349994 |
| 50 | naive_resize_50 | 160 | 160 | 0.849715 | 793.33 | 5219.89 | 10812.5 | 0.501783 | 0.49995 |
| 25 | naive_resize_adapt_25 | 160 | 160 | 0.890089 | 396.541 | 2257.75 | 9651.79 | 0.434817 | 0.267359 |
| 35 | naive_resize_adapt_35 | 160 | 160 | 0.875667 | 545.721 | 3282.64 | 10121.4 | 0.491924 | 0.361614 |
| 50 | naive_resize_adapt_50 | 160 | 160 | 0.865072 | 798.786 | 5209.49 | 10829.4 | 0.594939 | 0.507918 |
| 25 | pixelprune_adapt_25 | 160 | 160 | 0.609826 | 705.823 | 2809.92 | 10703.8 | 0.433149 | 0.228403 |
| 35 | pixelprune_adapt_35 | 160 | 160 | 0.777926 | 756.797 | 2890.92 | 10703.8 | 0.468718 | 0.275481 |
| 50 | pixelprune_adapt_50 | 160 | 160 | 0.869235 | 831.246 | 3000.73 | 10703.8 | 0.538985 | 0.336475 |
| — | pixelprune_tau0 | 160 | 160 | 0.887985 | 967.342 | 2976.33 | 10703.8 | 0.777109 | 0.571686 |
| 25 | pixelprune_tau_25 | 160 | 160 | 0.498367 | 704.024 | 2796.66 | 10703.8 | 0.244634 | 0.202354 |
| 35 | pixelprune_tau_35 | 160 | 160 | 0.687747 | 758.277 | 2919.15 | 10703.8 | 0.330154 | 0.26127 |
| 50 | pixelprune_tau_50 | 160 | 160 | 0.850485 | 832.041 | 2973.97 | 10703.8 | 0.468654 | 0.329743 |
| 25 | previt_grad_matched_25 | 160 | 160 | 0.810016 | 457.703 | 2860.74 | 10704.2 | 0.434817 | 0.267359 |
| 35 | previt_grad_matched_35 | 160 | 160 | 0.859627 | 594.069 | 3815.11 | 10704.2 | 0.491924 | 0.361614 |
| 50 | previt_grad_matched_50 | 160 | 160 | 0.873953 | 831.523 | 5655.64 | 10796 | 0.594939 | 0.507918 |

### Qwen3-VL-4B on the scheduled panel component means

| Arm | Preparation ms | Resize ms | Selector ms | ViT ms | LLM prefill ms | Model mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| clearexit_L5_matched_25 | 122.946 | 42.6907 | 16.9275 | 392.811 | 180.855 | 576.652 |
| clearexit_L5_matched_35 | 122.15 | 42.5526 | 16.9538 | 450.787 | 240.84 | 694.638 |
| clearexit_L5_matched_50 | 122.159 | 42.5602 | 16.9521 | 558.931 | 335.262 | 897.217 |
| full | 122.317 | 42.725 | 0 | 1077.39 | 722.873 | 1805.22 |
| naive_resize_25 | 75.1671 | 59.2168 | 0 | 136.451 | 178.01 | 317.085 |
| naive_resize_35 | 86.0877 | 64.6539 | 0 | 212.933 | 237.409 | 453.249 |
| naive_resize_50 | 100.344 | 70.4478 | 0 | 358.683 | 330.667 | 692.717 |
| naive_resize_adapt_25 | 76.325 | 59.492 | 0 | 137.983 | 179.322 | 319.955 |
| naive_resize_adapt_35 | 86.9878 | 65.1193 | 0 | 215.639 | 239.912 | 458.469 |
| naive_resize_adapt_50 | 100.746 | 70.7114 | 0 | 361.586 | 332.769 | 697.769 |
| pixelprune_adapt_25 | 415.814 | 42.551 | 293.872 | 129.238 | 155.389 | 289.768 |
| pixelprune_adapt_35 | 416.722 | 42.6352 | 294.336 | 155.22 | 180.926 | 339.82 |
| pixelprune_adapt_50 | 418.053 | 42.5997 | 296.163 | 192.483 | 216.746 | 412.937 |
| pixelprune_tau0 | 185.054 | 42.5953 | 62.8304 | 403.606 | 373.145 | 782.019 |
| pixelprune_tau_25 | 416.627 | 42.5235 | 294.693 | 128.64 | 154.748 | 287.152 |
| pixelprune_tau_35 | 418.9 | 42.5716 | 296.357 | 154.721 | 180.647 | 339.124 |
| pixelprune_tau_50 | 419.349 | 42.5783 | 297.321 | 192.128 | 216.535 | 412.439 |
| previt_grad_matched_25 | 122.849 | 42.6435 | 2.22674 | 152.342 | 179.371 | 334.665 |
| previt_grad_matched_35 | 122.641 | 42.5861 | 2.27868 | 227.981 | 240.273 | 471.233 |
| previt_grad_matched_50 | 121.995 | 42.6768 | 2.26149 | 372.871 | 333.441 | 709.328 |

### Qwen3-VL-4B on the scheduled panel floor and tile counts

| Arm | Scored n | K = min(N,256) | Nominal <256 | Floor union | target_k <256 | K at floor or target_k <256 | Unattainable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_L5_matched_25 | 160 | 27 | 75 | 77 | 23 | 27 | — |
| clearexit_L5_matched_35 | 160 | 24 | 59 | 59 | 23 | 24 | — |
| clearexit_L5_matched_50 | 160 | 24 | 44 | 44 | 23 | 24 | — |
| full | 160 | 24 | 0 | 24 | 23 | 24 | — |
| naive_resize_25 | 160 | 2 | 75 | 77 | 75 | 77 | — |
| naive_resize_35 | 160 | 0 | 59 | 59 | 59 | 59 | — |
| naive_resize_50 | 160 | 0 | 44 | 44 | 44 | 44 | — |
| naive_resize_adapt_25 | 160 | 27 | 75 | 77 | 23 | 27 | — |
| naive_resize_adapt_35 | 160 | 24 | 59 | 59 | 23 | 24 | — |
| naive_resize_adapt_50 | 160 | 24 | 44 | 44 | 23 | 24 | — |
| pixelprune_adapt_25 | 160 | 97 | 75 | 102 | 23 | 97 | — |
| pixelprune_adapt_35 | 160 | 74 | 59 | 78 | 23 | 74 | — |
| pixelprune_adapt_50 | 160 | 53 | 44 | 54 | 23 | 53 | — |
| pixelprune_tau0 | 160 | 17 | 0 | 17 | 0 | 17 | — |
| pixelprune_tau_25 | 160 | 1 | 75 | 76 | 0 | 1 | — |
| pixelprune_tau_35 | 160 | 0 | 59 | 59 | 0 | 0 | — |
| pixelprune_tau_50 | 160 | 4 | 44 | 44 | 0 | 4 | — |
| previt_grad_matched_25 | 160 | 27 | 75 | 77 | 23 | 27 | — |
| previt_grad_matched_35 | 160 | 24 | 59 | 59 | 23 | 24 | — |
| previt_grad_matched_50 | 160 | 24 | 44 | 44 | 23 | 24 | — |

### InternVL3-8B on the scheduled panel

| Budget % | Arm | Scheduled | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | clearexit_matched_25 | 160 | 160 | 0.638801 | 429.384 | 800.954 | 15504.1 | 0.260265 | 0.264834 |
| 35 | clearexit_matched_35 | 160 | 160 | 0.708593 | 485.261 | 804.156 | 15554.4 | 0.33769 | 0.336665 |
| 50 | clearexit_matched_50 | 160 | 160 | 0.83518 | 640.596 | 1112.15 | 15554.8 | 0.541289 | 0.530918 |
| — | full | 160 | 160 | 0.881851 | 1060.08 | 1658.35 | 15884.5 | 1 | 1 |
| 25 | internvl_resize_25 | 160 | 160 | 0.760443 | 330.733 | 671.793 | 15445.1 | 0.260265 | 0.264834 |
| 35 | internvl_resize_35 | 160 | 160 | 0.806986 | 395.876 | 704.274 | 15554.5 | 0.33769 | 0.336665 |
| 50 | internvl_resize_50 | 160 | 160 | 0.859932 | 575.995 | 1021.23 | 15554.9 | 0.541289 | 0.530918 |
| 25 | internvl_resize_adapt_25 | 160 | 160 | 0.760443 | 330.687 | 671.876 | 15445.1 | 0.260265 | 0.264834 |
| 35 | internvl_resize_adapt_35 | 160 | 160 | 0.806986 | 396.036 | 706.162 | 15554.5 | 0.33769 | 0.336665 |
| 50 | internvl_resize_adapt_50 | 160 | 160 | 0.859932 | 575.403 | 1018.36 | 15554.9 | 0.541289 | 0.530918 |
| 25 | pixelprune_tile_adapt_25 | 160 | 160 | 0.613146 | 633.662 | 1065.13 | 15704.9 | 0.268164 | 0.259542 |
| 35 | pixelprune_tile_adapt_35 | 160 | 160 | 0.772604 | 699.602 | 1119.35 | 15762.9 | 0.350442 | 0.343355 |
| 50 | pixelprune_tile_adapt_50 | 160 | 160 | 0.845281 | 794.149 | 1295.88 | 15818.8 | 0.47585 | 0.469072 |
| — | pixelprune_tile_tau0 | 160 | 160 | 0.869713 | 836.38 | 1386.76 | 15857.7 | 0.759535 | 0.741451 |
| 25 | pixelprune_tile_tau_25 | 160 | 160 | 0.602729 | 623.587 | 1068.56 | 15704.9 | 0.236903 | 0.242361 |
| 35 | pixelprune_tile_tau_35 | 160 | 160 | 0.760104 | 696.497 | 1121.07 | 15762.9 | 0.337948 | 0.339419 |
| 50 | pixelprune_tile_tau_50 | 160 | 160 | 0.839031 | 794.099 | 1303.38 | 15818.8 | 0.470929 | 0.468513 |
| 25 | previt_grad_matched_25 | 160 | 160 | 0.536742 | 358.532 | 706.568 | 15453.6 | 0.260265 | 0.264834 |
| 35 | previt_grad_matched_35 | 160 | 160 | 0.627367 | 418.956 | 716.99 | 15554.4 | 0.33769 | 0.336665 |
| 50 | previt_grad_matched_50 | 160 | 160 | 0.770738 | 592.982 | 1048.79 | 15554.8 | 0.541289 | 0.530918 |

### InternVL3-8B on the scheduled panel component means

| Arm | Preparation ms | Resize ms | Selector ms | ViT ms | LLM prefill ms | Model mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| clearexit_matched_25 | 74.5347 | 40.0377 | 23.6944 | 125.658 | 228.033 | 354.622 |
| clearexit_matched_35 | 74.3707 | 40.0301 | 24.6257 | 131.95 | 277.766 | 410.661 |
| clearexit_matched_50 | 74.3931 | 40.0631 | 23.4144 | 145.835 | 419.08 | 565.959 |
| full | 74.366 | 40.0169 | 0 | 199.849 | 783.535 | 985.387 |
| internvl_resize_25 | 52.1299 | 29.9782 | 0 | 45.7052 | 231.679 | 278.309 |
| internvl_resize_35 | 55.5369 | 32.1868 | 0 | 57.3137 | 281.726 | 340.043 |
| internvl_resize_50 | 61.3763 | 35.0213 | 0 | 91.1983 | 421.811 | 514.303 |
| internvl_resize_adapt_25 | 52.2417 | 30.0317 | 0 | 45.0871 | 232.139 | 278.154 |
| internvl_resize_adapt_35 | 55.5406 | 32.2687 | 0 | 57.1889 | 281.832 | 340.197 |
| internvl_resize_adapt_50 | 61.6442 | 35.1464 | 0 | 90.93 | 421.207 | 513.438 |
| pixelprune_tile_adapt_25 | 286.022 | 39.9242 | 211.892 | 130.557 | 215.934 | 347.403 |
| pixelprune_tile_adapt_35 | 287.489 | 40.0386 | 213.114 | 139.589 | 271.376 | 411.874 |
| pixelprune_tile_adapt_50 | 289.073 | 40.1027 | 214.591 | 143.328 | 360.59 | 504.838 |
| pixelprune_tile_tau0 | 90.4316 | 40.0285 | 16.211 | 170.698 | 573.95 | 745.699 |
| pixelprune_tile_tau_25 | 287.88 | 40.0764 | 213.454 | 129.521 | 205.03 | 335.476 |
| pixelprune_tile_tau_35 | 288.801 | 39.9808 | 214.462 | 138.05 | 268.487 | 407.463 |
| pixelprune_tile_tau_50 | 289.616 | 39.9822 | 215.302 | 143.259 | 360.064 | 504.245 |
| previt_grad_matched_25 | 74.4337 | 40.0458 | 2.50922 | 56.5785 | 226.333 | 283.874 |
| previt_grad_matched_35 | 74.3841 | 40.0064 | 2.34477 | 65.8156 | 277.533 | 344.339 |
| previt_grad_matched_50 | 74.3325 | 40.0663 | 2.36437 | 97.8341 | 419.474 | 518.407 |

### InternVL3-8B on the scheduled panel floor and tile counts

| Arm | Scored n | K = min(N,256) | Nominal <256 | Floor union | target_k <256 | K at floor or target_k <256 | Unattainable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_matched_25 | 160 | 75 | 9 | 75 | 0 | 75 | 0 |
| clearexit_matched_35 | 160 | 42 | 3 | 42 | 0 | 42 | 0 |
| clearexit_matched_50 | 160 | 10 | 3 | 10 | 0 | 10 | 0 |
| full | 160 | 3 | 0 | 3 | 0 | 3 | 0 |
| internvl_resize_25 | 160 | 75 | 9 | 75 | 9 | 75 | 158 |
| internvl_resize_35 | 160 | 42 | 3 | 42 | 3 | 42 | 160 |
| internvl_resize_50 | 160 | 10 | 3 | 10 | 3 | 10 | 153 |
| internvl_resize_adapt_25 | 160 | 75 | 9 | 75 | 0 | 75 | 149 |
| internvl_resize_adapt_35 | 160 | 42 | 3 | 42 | 0 | 42 | 157 |
| internvl_resize_adapt_50 | 160 | 10 | 3 | 10 | 0 | 10 | 150 |
| pixelprune_tile_adapt_25 | 160 | 57 | 9 | 59 | 0 | 57 | 0 |
| pixelprune_tile_adapt_35 | 160 | 19 | 3 | 19 | 0 | 19 | 0 |
| pixelprune_tile_adapt_50 | 160 | 5 | 3 | 5 | 0 | 5 | 0 |
| pixelprune_tile_tau0 | 160 | 2 | 0 | 2 | 0 | 2 | 0 |
| pixelprune_tile_tau_25 | 160 | 0 | 9 | 9 | 0 | 0 | 0 |
| pixelprune_tile_tau_35 | 160 | 0 | 3 | 3 | 0 | 0 | 0 |
| pixelprune_tile_tau_50 | 160 | 0 | 3 | 3 | 0 | 0 | 0 |
| previt_grad_matched_25 | 160 | 75 | 9 | 75 | 0 | 75 | 0 |
| previt_grad_matched_35 | 160 | 42 | 3 | 42 | 0 | 42 | 0 |
| previt_grad_matched_50 | 160 | 10 | 3 | 10 | 0 | 10 | 0 |

### Qwen3-VL-8B on the scheduled panel

| Budget % | Arm | Scheduled | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | clearexit_L8_matched_25 | 160 | 160 | 0.864097 | 1125.58 | 7796.95 | 19581.9 | 0.434817 | 0.267359 |
| 35 | clearexit_L8_matched_35 | 160 | 160 | 0.89128 | 1302.94 | 8949.5 | 19581.9 | 0.491924 | 0.361614 |
| 50 | clearexit_L8_matched_50 | 160 | 160 | 0.915906 | 1607.19 | 11008.6 | 19581.9 | 0.594939 | 0.507918 |
| — | full | 160 | 151 | 0.906175 | 1807.24 | 5679.69 | 20076 | 1 | 1 |
| 25 | naive_resize_25 | 160 | 160 | 0.823115 | 565.368 | 3166.09 | 18117.7 | 0.252634 | 0.251593 |
| 35 | naive_resize_35 | 160 | 160 | 0.866933 | 795.5 | 4687.72 | 18670.4 | 0.350876 | 0.349994 |
| 50 | naive_resize_50 | 160 | 160 | 0.887911 | 1199.13 | 7542.65 | 19484 | 0.501783 | 0.49995 |
| 25 | naive_resize_adapt_25 | 160 | 160 | 0.896032 | 590.365 | 3239.41 | 18117.7 | 0.434817 | 0.267359 |
| 35 | naive_resize_adapt_35 | 160 | 160 | 0.888362 | 813.109 | 4691.29 | 18670.4 | 0.491924 | 0.361614 |
| 50 | naive_resize_adapt_50 | 160 | 160 | 0.892596 | 1212.37 | 7578.1 | 19503.9 | 0.594939 | 0.507918 |
| 25 | pixelprune_adapt_25 | 160 | 160 | 0.665468 | 859.297 | 3133.35 | 19168 | 0.433149 | 0.228403 |
| 35 | pixelprune_adapt_35 | 160 | 160 | 0.800425 | 941.176 | 3226.9 | 19168.1 | 0.468718 | 0.275481 |
| 50 | pixelprune_adapt_50 | 160 | 160 | 0.897937 | 1057.76 | 3342.2 | 19168.1 | 0.538985 | 0.336475 |
| — | pixelprune_tau0 | 160 | 160 | 0.898328 | 1375.97 | 4125.11 | 19168.1 | 0.777109 | 0.571686 |
| 25 | pixelprune_tau_25 | 160 | 160 | 0.502447 | 837.414 | 3217.16 | 19168 | 0.244634 | 0.202354 |
| 35 | pixelprune_tau_35 | 160 | 160 | 0.736139 | 926.095 | 3226.46 | 19168.1 | 0.330154 | 0.26127 |
| 50 | pixelprune_tau_50 | 160 | 160 | 0.885437 | 1048.67 | 3312.65 | 19168.1 | 0.468654 | 0.329743 |
| 25 | previt_grad_matched_25 | 160 | 160 | 0.842645 | 639.443 | 3693.62 | 19168.5 | 0.434817 | 0.267359 |
| 35 | previt_grad_matched_35 | 160 | 160 | 0.880343 | 849.95 | 5098.81 | 19168.5 | 0.491924 | 0.361614 |
| 50 | previt_grad_matched_50 | 160 | 160 | 0.904057 | 1235.51 | 7840.22 | 19366.5 | 0.594939 | 0.507918 |

### Qwen3-VL-8B on the scheduled panel component means

| Arm | Preparation ms | Resize ms | Selector ms | ViT ms | LLM prefill ms | Model mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| clearexit_L8_matched_25 | 107.56 | 40.8769 | 22.6931 | 693.471 | 321.298 | 1017.8 |
| clearexit_L8_matched_35 | 107.584 | 40.7439 | 23.7588 | 770.896 | 421.172 | 1195.14 |
| clearexit_L8_matched_50 | 107.977 | 40.8507 | 21.1372 | 912.517 | 583.312 | 1498.99 |
| full | 61.054 | 19.8652 | 0 | 885.288 | 855.657 | 1745.89 |
| naive_resize_25 | 73.5324 | 58.9498 | 0 | 192.79 | 295.936 | 491.553 |
| naive_resize_35 | 83.5877 | 64.2965 | 0 | 307.629 | 400.738 | 711.628 |
| naive_resize_50 | 97.6481 | 70.0553 | 0 | 527.417 | 569.889 | 1101.19 |
| naive_resize_adapt_25 | 74.6661 | 59.4315 | 0 | 196.15 | 316.389 | 515.414 |
| naive_resize_adapt_35 | 84.442 | 64.6938 | 0 | 311.474 | 413.623 | 728.371 |
| naive_resize_adapt_50 | 97.9019 | 69.8715 | 0 | 529.731 | 580.507 | 1114.18 |
| pixelprune_adapt_25 | 395.777 | 40.5678 | 288.325 | 178.958 | 280.518 | 463.242 |
| pixelprune_adapt_35 | 396.308 | 40.9083 | 287.997 | 216.505 | 324.303 | 544.591 |
| pixelprune_adapt_50 | 396.981 | 40.5737 | 289.183 | 272.435 | 384.198 | 660.494 |
| pixelprune_tau0 | 148.29 | 40.8487 | 39.9112 | 586.796 | 636.518 | 1227.39 |
| pixelprune_tau_25 | 399.895 | 40.9535 | 291.203 | 177.168 | 256.321 | 437.255 |
| pixelprune_tau_35 | 397.863 | 40.6711 | 290.368 | 215.617 | 308.526 | 527.965 |
| pixelprune_tau_50 | 397.377 | 40.5278 | 290.128 | 271.526 | 375.649 | 651.011 |
| previt_grad_matched_25 | 107.501 | 40.7094 | 2.34468 | 211.93 | 316.767 | 531.726 |
| previt_grad_matched_35 | 107.405 | 40.8044 | 2.2437 | 325.199 | 414.045 | 742.328 |
| previt_grad_matched_50 | 107.572 | 40.833 | 2.26668 | 542.581 | 582.003 | 1127.71 |

### Qwen3-VL-8B on the scheduled panel floor and tile counts

| Arm | Scored n | K = min(N,256) | Nominal <256 | Floor union | target_k <256 | K at floor or target_k <256 | Unattainable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_L8_matched_25 | 160 | 27 | 75 | 77 | 23 | 27 | — |
| clearexit_L8_matched_35 | 160 | 24 | 59 | 59 | 23 | 24 | — |
| clearexit_L8_matched_50 | 160 | 24 | 44 | 44 | 23 | 24 | — |
| full | 151 | 24 | 0 | 24 | 23 | 24 | — |
| naive_resize_25 | 160 | 2 | 75 | 77 | 75 | 77 | — |
| naive_resize_35 | 160 | 0 | 59 | 59 | 59 | 59 | — |
| naive_resize_50 | 160 | 0 | 44 | 44 | 44 | 44 | — |
| naive_resize_adapt_25 | 160 | 27 | 75 | 77 | 23 | 27 | — |
| naive_resize_adapt_35 | 160 | 24 | 59 | 59 | 23 | 24 | — |
| naive_resize_adapt_50 | 160 | 24 | 44 | 44 | 23 | 24 | — |
| pixelprune_adapt_25 | 160 | 97 | 75 | 102 | 23 | 97 | — |
| pixelprune_adapt_35 | 160 | 74 | 59 | 78 | 23 | 74 | — |
| pixelprune_adapt_50 | 160 | 53 | 44 | 54 | 23 | 53 | — |
| pixelprune_tau0 | 160 | 17 | 0 | 17 | 0 | 17 | — |
| pixelprune_tau_25 | 160 | 1 | 75 | 76 | 0 | 1 | — |
| pixelprune_tau_35 | 160 | 0 | 59 | 59 | 0 | 0 | — |
| pixelprune_tau_50 | 160 | 4 | 44 | 44 | 0 | 4 | — |
| previt_grad_matched_25 | 160 | 27 | 75 | 77 | 23 | 27 | — |
| previt_grad_matched_35 | 160 | 24 | 59 | 59 | 23 | 24 | — |
| previt_grad_matched_50 | 160 | 24 | 44 | 44 | 23 | 24 | — |

Each unbudgeted full or τ=0 control appears once per model. Qwen8 full-arm summaries use successful requests. The following common-page table conditions every arm on the same full completers. OOMs have no score or E2E TTFT.

### Qwen8 conditional on full completion

| Budget % | Arm | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | clearexit_L8_matched_25 | 151 | 0.855997 | 722.392 | 2083.77 | 18463.7 | 0.445753 | 0.273618 |
| 35 | clearexit_L8_matched_35 | 151 | 0.8848 | 842.345 | 2485.19 | 18463.7 | 0.500341 | 0.365869 |
| 50 | clearexit_L8_matched_50 | 151 | 0.910894 | 1037.04 | 3087.61 | 18463.7 | 0.600505 | 0.5104 |
| — | full | 151 | 0.906175 | 1807.24 | 5679.69 | 20076 | 1 | 1 |
| 25 | naive_resize_25 | 151 | 0.812572 | 405.649 | 1051.53 | 17580.5 | 0.252711 | 0.251693 |
| 35 | naive_resize_35 | 151 | 0.865625 | 559.632 | 1565.77 | 17910.5 | 0.350932 | 0.350014 |
| 50 | naive_resize_50 | 151 | 0.88123 | 817.153 | 2344.06 | 18413.7 | 0.501859 | 0.499735 |
| 25 | naive_resize_adapt_25 | 151 | 0.889835 | 431.2 | 1080.48 | 17580.5 | 0.445753 | 0.273618 |
| 35 | naive_resize_adapt_35 | 151 | 0.881708 | 576.9 | 1595.66 | 17911.6 | 0.500341 | 0.365869 |
| 50 | naive_resize_adapt_50 | 151 | 0.886194 | 829.537 | 2355.54 | 18413.7 | 0.600505 | 0.5104 |
| 25 | pixelprune_adapt_25 | 151 | 0.645529 | 693.418 | 2021.3 | 18212.2 | 0.451604 | 0.269422 |
| 35 | pixelprune_adapt_35 | 151 | 0.78853 | 775.67 | 2247.31 | 18212.2 | 0.488895 | 0.33228 |
| 50 | pixelprune_adapt_50 | 151 | 0.891854 | 895.417 | 2567.2 | 18212.2 | 0.563055 | 0.415169 |
| — | pixelprune_tau0 | 151 | 0.905513 | 1297.6 | 3943.65 | 18971.4 | 0.815099 | 0.740486 |
| 25 | pixelprune_tau_25 | 151 | 0.472792 | 668.309 | 1996.81 | 18212.2 | 0.251853 | 0.233195 |
| 35 | pixelprune_tau_35 | 151 | 0.720412 | 760.417 | 2243.52 | 18212.2 | 0.342072 | 0.312518 |
| 50 | pixelprune_tau_50 | 151 | 0.878609 | 887.285 | 2553.16 | 18212.2 | 0.488532 | 0.405806 |
| 25 | previt_grad_matched_25 | 151 | 0.833266 | 455.955 | 1157.08 | 18212.4 | 0.445753 | 0.273618 |
| 35 | previt_grad_matched_35 | 151 | 0.879834 | 593.877 | 1643.81 | 18212.4 | 0.500341 | 0.365869 |
| 50 | previt_grad_matched_50 | 151 | 0.904961 | 835.619 | 2387.52 | 18330.8 | 0.600505 | 0.5104 |

### Qwen8 conditional on full completion component means

| Arm | Preparation ms | Resize ms | Selector ms | ViT ms | LLM prefill ms | Model mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| clearexit_L8_matched_25 | 60.761 | 19.7848 | 21.3785 | 401.517 | 257.099 | 661.414 |
| clearexit_L8_matched_35 | 60.8592 | 19.7638 | 22.5376 | 446.878 | 331.553 | 781.268 |
| clearexit_L8_matched_50 | 60.6884 | 19.7456 | 19.7687 | 524.582 | 448.657 | 976.137 |
| full | 61.054 | 19.8652 | 0 | 885.288 | 855.657 | 1745.89 |
| naive_resize_25 | 47.2349 | 35.5867 | 0 | 124.157 | 231.396 | 358.138 |
| naive_resize_35 | 54.874 | 39.7207 | 0 | 190.79 | 310.761 | 504.475 |
| naive_resize_50 | 63.5843 | 43.1227 | 0 | 314.341 | 435.542 | 753.278 |
| naive_resize_adapt_25 | 48.4946 | 36.0389 | 0 | 127.562 | 252.231 | 382.423 |
| naive_resize_adapt_35 | 55.7342 | 40.0399 | 0 | 194.344 | 323.604 | 520.875 |
| naive_resize_adapt_50 | 63.7045 | 42.9614 | 0 | 315.857 | 446.249 | 765.542 |
| pixelprune_adapt_25 | 278.49 | 19.7833 | 217.65 | 153.047 | 258.205 | 414.652 |
| pixelprune_adapt_35 | 278.804 | 19.7907 | 217.953 | 190.322 | 302.848 | 496.591 |
| pixelprune_adapt_50 | 279.927 | 19.7679 | 219.106 | 247.654 | 364.056 | 615.205 |
| pixelprune_tau0 | 85.3089 | 19.7928 | 24.3479 | 578.94 | 629.331 | 1212.01 |
| pixelprune_tau_25 | 281.206 | 19.8223 | 220.195 | 150.982 | 232.454 | 386.841 |
| pixelprune_tau_35 | 281.106 | 19.7509 | 220.167 | 189.404 | 286.184 | 479.045 |
| pixelprune_tau_50 | 281.6 | 19.7517 | 220.913 | 246.74 | 355.191 | 605.411 |
| previt_grad_matched_25 | 60.7345 | 19.7489 | 1.97278 | 139.524 | 252.687 | 395.007 |
| previt_grad_matched_35 | 60.7781 | 19.809 | 1.86639 | 205.186 | 324.852 | 532.884 |
| previt_grad_matched_50 | 60.6593 | 19.7561 | 1.88853 | 325.546 | 446.318 | 774.736 |

### Qwen8 conditional on full completion floor counts

| Arm | Scored n | K = min(N,256) | Nominal <256 | Floor union | target_k <256 | K at floor or target_k <256 | Unattainable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_L8_matched_25 | 151 | 27 | 75 | 77 | 23 | 27 | — |
| clearexit_L8_matched_35 | 151 | 24 | 59 | 59 | 23 | 24 | — |
| clearexit_L8_matched_50 | 151 | 24 | 44 | 44 | 23 | 24 | — |
| full | 151 | 24 | 0 | 24 | 23 | 24 | — |
| naive_resize_25 | 151 | 2 | 75 | 77 | 75 | 77 | — |
| naive_resize_35 | 151 | 0 | 59 | 59 | 59 | 59 | — |
| naive_resize_50 | 151 | 0 | 44 | 44 | 44 | 44 | — |
| naive_resize_adapt_25 | 151 | 27 | 75 | 77 | 23 | 27 | — |
| naive_resize_adapt_35 | 151 | 24 | 59 | 59 | 23 | 24 | — |
| naive_resize_adapt_50 | 151 | 24 | 44 | 44 | 23 | 24 | — |
| pixelprune_adapt_25 | 151 | 97 | 75 | 102 | 23 | 97 | — |
| pixelprune_adapt_35 | 151 | 74 | 59 | 78 | 23 | 74 | — |
| pixelprune_adapt_50 | 151 | 53 | 44 | 54 | 23 | 53 | — |
| pixelprune_tau0 | 151 | 17 | 0 | 17 | 0 | 17 | — |
| pixelprune_tau_25 | 151 | 1 | 75 | 76 | 0 | 1 | — |
| pixelprune_tau_35 | 151 | 0 | 59 | 59 | 0 | 0 | — |
| pixelprune_tau_50 | 151 | 4 | 44 | 44 | 0 | 4 | — |
| previt_grad_matched_25 | 151 | 27 | 75 | 77 | 23 | 27 | — |
| previt_grad_matched_35 | 151 | 24 | 59 | 59 | 23 | 24 | — |
| previt_grad_matched_50 | 151 | 24 | 44 | 44 | 23 | 24 | — |

### Qwen8 paired differences against full

Holm adjustment uses the **Qwen8 full-completer comparisons** family.

| Budget % | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | clearexit_L8_matched_25 − full | 151 | -0.05017766929298746 [-0.0988542430132014, -0.004705501422226872] | 0.0372962703729627 | 0.4731526847315269 | -1084.8498276953262 [-1200.247778995132, -977.3950187867435] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 35 | clearexit_L8_matched_35 − full | 151 | -0.021374521198160704 [-0.05323558795557068, 0.008050368535629831] | 0.16598340165983402 | 1.0 | -964.8967529006671 [-1068.520151052254, -868.8635643810526] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 50 | clearexit_L8_matched_50 − full | 151 | 0.004718543046357616 [-0.0048841059602649, 0.019867549668874173] | 0.5634436556344365 | 1.0 | -770.1981410792716 [-854.8161472532973, -691.6855377032828] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 25 | naive_resize_25 − full | 151 | -0.09360278440917319 [-0.14515141431848677, -0.04369504785980732] | 9.999000099990002e-05 | 0.0018998100189981002 | -1401.5928477880718 [-1551.1464498852192, -1262.5426724727995] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 35 | naive_resize_35 − full | 151 | -0.04055030164582303 [-0.0800612325550941, -0.004599497483098335] | 0.036396360363963605 | 0.4731526847315269 | -1247.6100670530334 [-1382.488771939324, -1122.851566249376] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 50 | naive_resize_50 − full | 151 | -0.024944812362030905 [-0.056683912803531994, 0.004415011037527593] | 0.1121887811218878 | 1.0 | -990.0891711125505 [-1100.5432162108154, -887.6177249589672] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 25 | naive_resize_adapt_25 − full | 151 | -0.0163400912524403 [-0.043624638533457195, 0.008191057299695785] | 0.20717928207179281 | 1.0 | -1376.0421914702365 [-1525.3468528121698, -1237.0977285276965] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 35 | naive_resize_adapt_35 − full | 151 | -0.024467047151972506 [-0.053827034243677525, 6.385792529018481e-05] | 0.07389261073892611 | 0.8128187181281872 | -1230.3420999005116 [-1364.8892274516688, -1105.6132739414281] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 50 | naive_resize_adapt_50 − full | 151 | -0.019980528135282605 [-0.05212795201799325, 0.009647619121995915] | 0.203979602039796 | 1.0 | -977.7048908277324 [-1088.2008693051907, -875.4444661969308] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 25 | pixelprune_adapt_25 − full | 151 | -0.2606458035752932 [-0.3244430377007315, -0.19952111197679956] | 9.999000099990002e-05 | 0.0018998100189981002 | -1113.8236511984685 [-1259.9874128317772, -979.7296751413553] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 35 | pixelprune_adapt_35 − full | 151 | -0.11764543565770677 [-0.17089038761199843, -0.06993503278794963] | 9.999000099990002e-05 | 0.0018998100189981002 | -1031.5720225232465 [-1172.7018240228197, -901.9952002656081] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 50 | pixelprune_adapt_50 − full | 151 | -0.014321192052980132 [-0.04401421081677704, 0.012831125827814571] | 0.3261673832616738 | 1.0 | -911.825406185354 [-1057.012336110707, -777.1233623449964] | 9.999000099990002e-05 | 0.0018998100189981002 |
| — | pixelprune_tau0 − full | 151 | -0.0006622516556291396 [-0.020529801324503313, 0.019205298013245033] | 0.8856114388561144 | 1.0 | -509.63937081450547 [-696.3151053979769, -344.47378680112274] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 25 | pixelprune_tau_25 − full | 151 | -0.4333831104185603 [-0.5078889105310999, -0.3604120676968359] | 9.999000099990002e-05 | 0.0018998100189981002 | -1138.932772854311 [-1285.0274898794864, -1004.9760952707434] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 35 | pixelprune_tau_35 − full | 151 | -0.18576274880813254 [-0.24862361335262584, -0.1250817959634185] | 9.999000099990002e-05 | 0.0018998100189981002 | -1046.8254975628902 [-1187.8263942045678, -918.4301157449687] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 50 | pixelprune_tau_50 − full | 151 | -0.02756622516556291 [-0.0631346578366446, 0.0042218543046357625] | 0.11298870112988701 | 1.0 | -919.9574895893052 [-1065.846251644311, -785.3915892706614] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 25 | previt_grad_matched_25 − full | 151 | -0.07290915230321889 [-0.11964856685881803, -0.029171026916032884] | 0.0022997700229977 | 0.0321967803219678 | -1351.286960576147 [-1498.2595800177887, -1214.3550120123639] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 35 | previt_grad_matched_35 − full | 151 | -0.026341408615379244 [-0.06184590106361629, 0.0052279271261419] | 0.12058794120587941 | 1.0 | -1213.364980271588 [-1346.3450044952954, -1090.1624578693845] | 9.999000099990002e-05 | 0.0018998100189981002 |
| 50 | previt_grad_matched_50 − full | 151 | -0.0012141280353200876 [-0.023178807947019868, 0.019867549668874173] | 0.907009299070093 | 1.0 | -971.6230144305088 [-1080.7440568807742, -870.5153428746761] | 9.999000099990002e-05 | 0.0018998100189981002 |

### Qwen3-VL-4B within the five sampling strata

| Stratum | Arm | Scheduled | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN | Floor union | Unattainable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DocVQA_highN | clearexit_L5_matched_25 | 48 | 48 | 0.864668 | 1718.1 | 4925.39 | 11050.2 | 0.252787 | 0.252367 | 0 | — |
| DocVQA_other | clearexit_L5_matched_25 | 32 | 32 | 0.805441 | 544.756 | 629.438 | 9102.87 | 0.273987 | 0.256745 | 3 | — |
| OCRBench | clearexit_L5_matched_25 | 32 | 32 | 0.84375 | 174.483 | 610.812 | 9262.08 | 0.760465 | 0.352035 | 26 | — |
| ChartQA | clearexit_L5_matched_25 | 24 | 24 | 0.791667 | 128.254 | 138.172 | 8631.88 | 0.651829 | 0.582273 | 24 | — |
| TextVQA | clearexit_L5_matched_25 | 24 | 24 | 0.763889 | 141.826 | 159.212 | 8635.67 | 0.362105 | 0.354955 | 24 | — |
| DocVQA_highN | clearexit_L5_matched_35 | 48 | 48 | 0.882259 | 2027.49 | 5759.91 | 11050.2 | 0.351921 | 0.351595 | 0 | — |
| DocVQA_other | clearexit_L5_matched_35 | 32 | 32 | 0.774306 | 649.111 | 760.068 | 9102.87 | 0.369206 | 0.356192 | 1 | — |
| OCRBench | clearexit_L5_matched_35 | 32 | 32 | 0.875 | 190.4 | 735.988 | 9262.08 | 0.78137 | 0.43012 | 23 | — |
| ChartQA | clearexit_L5_matched_35 | 24 | 24 | 0.791667 | 129.261 | 137.759 | 8631.88 | 0.655996 | 0.592532 | 23 | — |
| TextVQA | clearexit_L5_matched_35 | 24 | 24 | 0.847222 | 142.976 | 179.588 | 8635.67 | 0.385558 | 0.383333 | 12 | — |
| DocVQA_highN | clearexit_L5_matched_50 | 48 | 48 | 0.921625 | 2578.72 | 7285.44 | 11050.2 | 0.503179 | 0.50262 | 0 | — |
| DocVQA_other | clearexit_L5_matched_50 | 32 | 32 | 0.857639 | 792.584 | 945.723 | 9102.87 | 0.51411 | 0.505488 | 1 | — |
| OCRBench | clearexit_L5_matched_50 | 32 | 32 | 0.90625 | 218.828 | 899.355 | 9262.08 | 0.823472 | 0.556692 | 22 | — |
| ChartQA | clearexit_L5_matched_50 | 24 | 24 | 0.791667 | 131.295 | 137.874 | 8631.88 | 0.665995 | 0.613254 | 21 | — |
| TextVQA | clearexit_L5_matched_50 | 24 | 24 | 0.888889 | 159.887 | 220.091 | 8635.67 | 0.510468 | 0.509741 | 0 | — |
| DocVQA_highN | full | 48 | 48 | 0.921625 | 5030.55 | 14464.2 | 13148.6 | 1 | 1 | 0 | — |
| DocVQA_other | full | 32 | 32 | 0.857639 | 1465.86 | 1758.75 | 9619.89 | 1 | 1 | 0 | — |
| OCRBench | full | 32 | 32 | 0.875 | 333.195 | 1687.6 | 9906.99 | 1 | 1 | 20 | — |
| ChartQA | full | 24 | 24 | 0.791667 | 149 | 188.611 | 8766.55 | 1 | 1 | 4 | — |
| TextVQA | full | 24 | 24 | 0.902778 | 243.347 | 328.97 | 8773 | 1 | 1 | 0 | — |
| DocVQA_highN | naive_resize_25 | 48 | 48 | 0.936872 | 877.401 | 2283.16 | 9651.79 | 0.251443 | 0.251378 | 0 | — |
| DocVQA_other | naive_resize_25 | 32 | 32 | 0.857639 | 346.398 | 396.276 | 8769.06 | 0.252285 | 0.252151 | 3 | — |
| OCRBench | naive_resize_25 | 32 | 32 | 0.75 | 136.249 | 389.626 | 8836.56 | 0.254849 | 0.251534 | 26 | — |
| ChartQA | naive_resize_25 | 24 | 24 | 0.666667 | 105.376 | 108.414 | 8552.12 | 0.253927 | 0.254309 | 24 | — |
| TextVQA | naive_resize_25 | 24 | 24 | 0.763889 | 113.019 | 118.587 | 8552.84 | 0.251233 | 0.251182 | 24 | — |
| DocVQA_highN | naive_resize_35 | 48 | 48 | 0.90963 | 1264.77 | 3316.79 | 10121.4 | 0.349676 | 0.349827 | 0 | — |
| DocVQA_other | naive_resize_35 | 32 | 32 | 0.857639 | 473.401 | 548.636 | 8877.42 | 0.350474 | 0.350607 | 1 | — |
| OCRBench | naive_resize_35 | 32 | 32 | 0.75 | 157.088 | 540.035 | 8976.46 | 0.353298 | 0.349989 | 23 | — |
| ChartQA | naive_resize_35 | 24 | 24 | 0.75 | 107.291 | 110.692 | 8580.22 | 0.353227 | 0.352483 | 23 | — |
| TextVQA | naive_resize_35 | 24 | 24 | 0.805556 | 119.821 | 141.668 | 8582.94 | 0.348232 | 0.348311 | 12 | — |
| DocVQA_highN | naive_resize_50 | 48 | 48 | 0.926399 | 1955.33 | 5261.79 | 10812.5 | 0.499218 | 0.499751 | 0 | — |
| DocVQA_other | naive_resize_50 | 32 | 32 | 0.921478 | 651.828 | 778.505 | 9050.28 | 0.499299 | 0.499162 | 1 | — |
| OCRBench | naive_resize_50 | 32 | 32 | 0.8125 | 192.329 | 752.831 | 9189.45 | 0.503954 | 0.502024 | 22 | — |
| ChartQA | naive_resize_50 | 24 | 24 | 0.708333 | 112.805 | 113.942 | 8624.37 | 0.506581 | 0.506463 | 21 | — |
| TextVQA | naive_resize_50 | 24 | 24 | 0.791667 | 139.869 | 190.624 | 8624.51 | 0.502532 | 0.502534 | 0 | — |
| DocVQA_highN | naive_resize_adapt_25 | 48 | 48 | 0.936872 | 882.437 | 2274.98 | 9651.79 | 0.252787 | 0.252367 | 0 | — |
| DocVQA_other | naive_resize_adapt_25 | 32 | 32 | 0.920139 | 347.718 | 396.597 | 8769.06 | 0.273987 | 0.256745 | 3 | — |
| OCRBench | naive_resize_adapt_25 | 32 | 32 | 0.875 | 138.594 | 392.809 | 8836.56 | 0.760465 | 0.352035 | 26 | — |
| ChartQA | naive_resize_adapt_25 | 24 | 24 | 0.833333 | 112.152 | 116.007 | 8557.23 | 0.651829 | 0.582273 | 24 | — |
| TextVQA | naive_resize_adapt_25 | 24 | 24 | 0.833333 | 118.163 | 120.643 | 8557.22 | 0.362105 | 0.354955 | 24 | — |
| DocVQA_highN | naive_resize_adapt_35 | 48 | 48 | 0.90963 | 1277.13 | 3351.65 | 10121.4 | 0.351921 | 0.351595 | 0 | — |
| DocVQA_other | naive_resize_adapt_35 | 32 | 32 | 0.857639 | 477.855 | 550.939 | 8886.88 | 0.369206 | 0.356192 | 1 | — |
| OCRBench | naive_resize_adapt_35 | 32 | 32 | 0.875 | 159.823 | 547.115 | 8983.34 | 0.78137 | 0.43012 | 23 | — |
| ChartQA | naive_resize_adapt_35 | 24 | 24 | 0.833333 | 112.855 | 116.98 | 8583.08 | 0.655996 | 0.592532 | 23 | — |
| TextVQA | naive_resize_adapt_35 | 24 | 24 | 0.875 | 120.788 | 143.033 | 8588.39 | 0.385558 | 0.383333 | 12 | — |
| DocVQA_highN | naive_resize_adapt_50 | 48 | 48 | 0.922927 | 1965.96 | 5312.08 | 10829.4 | 0.503179 | 0.50262 | 0 | — |
| DocVQA_other | naive_resize_adapt_50 | 32 | 32 | 0.899306 | 659.473 | 780.388 | 9053.44 | 0.51411 | 0.505488 | 1 | — |
| OCRBench | naive_resize_adapt_50 | 32 | 32 | 0.84375 | 193.918 | 754.613 | 9197.77 | 0.823472 | 0.556692 | 22 | — |
| ChartQA | naive_resize_adapt_50 | 24 | 24 | 0.833333 | 115.384 | 116.892 | 8629.52 | 0.665995 | 0.613254 | 21 | — |
| TextVQA | naive_resize_adapt_50 | 24 | 24 | 0.763889 | 140.084 | 190.408 | 8624.51 | 0.510468 | 0.509741 | 0 | — |
| DocVQA_highN | pixelprune_adapt_25 | 48 | 48 | 0.690507 | 1579.26 | 3342.19 | 10703.8 | 0.217261 | 0.191302 | 13 | — |
| DocVQA_other | pixelprune_adapt_25 | 32 | 32 | 0.575868 | 708.143 | 1199.09 | 9323.78 | 0.28023 | 0.266674 | 14 | — |
| OCRBench | pixelprune_adapt_25 | 32 | 32 | 0.71875 | 201.842 | 658.746 | 9156.08 | 0.771866 | 0.352035 | 28 | — |
| ChartQA | pixelprune_adapt_25 | 24 | 24 | 0.583333 | 144.366 | 159.759 | 8610.6 | 0.644365 | 0.574066 | 24 | — |
| TextVQA | pixelprune_adapt_25 | 24 | 24 | 0.375 | 189.28 | 237.59 | 8636.61 | 0.405975 | 0.402027 | 23 | — |
| DocVQA_highN | pixelprune_adapt_35 | 48 | 48 | 0.837498 | 1703.16 | 3374.59 | 10703.8 | 0.281089 | 0.239655 | 5 | — |
| DocVQA_other | pixelprune_adapt_35 | 32 | 32 | 0.779216 | 767.884 | 1219.21 | 9339.82 | 0.328142 | 0.320857 | 8 | — |
| OCRBench | pixelprune_adapt_35 | 32 | 32 | 0.84375 | 206.091 | 687.588 | 9156.09 | 0.778678 | 0.371621 | 25 | — |
| ChartQA | pixelprune_adapt_35 | 24 | 24 | 0.708333 | 144.239 | 159.137 | 8610.6 | 0.644365 | 0.574066 | 24 | — |
| TextVQA | pixelprune_adapt_35 | 24 | 24 | 0.638889 | 196.128 | 250.614 | 8669.64 | 0.442484 | 0.441329 | 16 | — |
| DocVQA_highN | pixelprune_adapt_50 | 48 | 48 | 0.94097 | 1854.35 | 3442.44 | 10703.8 | 0.352569 | 0.287764 | 0 | — |
| DocVQA_other | pixelprune_adapt_50 | 32 | 32 | 0.882639 | 876.891 | 1325.19 | 9364.12 | 0.433371 | 0.414414 | 1 | — |
| OCRBench | pixelprune_adapt_50 | 32 | 32 | 0.90625 | 222.735 | 783.091 | 9156.1 | 0.819487 | 0.452448 | 23 | — |
| ChartQA | pixelprune_adapt_50 | 24 | 24 | 0.75 | 144.464 | 159.025 | 8610.6 | 0.644782 | 0.575092 | 23 | — |
| TextVQA | pixelprune_adapt_50 | 24 | 24 | 0.777778 | 222.315 | 289.103 | 8688.75 | 0.572835 | 0.574155 | 7 | — |
| DocVQA_highN | pixelprune_tau0 | 48 | 48 | 0.94097 | 2157.69 | 3938.01 | 10703.8 | 0.653556 | 0.499453 | 0 | — |
| DocVQA_other | pixelprune_tau0 | 32 | 32 | 0.851389 | 1052.03 | 1821.25 | 9511.39 | 0.726027 | 0.698899 | 0 | — |
| OCRBench | pixelprune_tau0 | 32 | 32 | 0.875 | 266.905 | 755.518 | 9771.03 | 0.899264 | 0.733449 | 17 | — |
| ChartQA | pixelprune_tau0 | 24 | 24 | 0.833333 | 125.441 | 142.505 | 8706 | 0.712527 | 0.692552 | 0 | — |
| TextVQA | pixelprune_tau0 | 24 | 24 | 0.902778 | 249.55 | 336.056 | 8745.06 | 0.994033 | 0.994482 | 0 | — |
| DocVQA_highN | pixelprune_tau_25 | 48 | 48 | 0.700924 | 1573.29 | 3351.4 | 10703.8 | 0.206981 | 0.184736 | 0 | — |
| DocVQA_other | pixelprune_tau_25 | 32 | 32 | 0.534201 | 706.306 | 1203.02 | 9323.78 | 0.220998 | 0.24125 | 3 | — |
| OCRBench | pixelprune_tau_25 | 32 | 32 | 0.34375 | 206.8 | 656.274 | 9156.08 | 0.285847 | 0.248705 | 26 | — |
| ChartQA | pixelprune_tau_25 | 24 | 24 | 0.375 | 142.399 | 154.221 | 8610.6 | 0.29771 | 0.232048 | 24 | — |
| TextVQA | pixelprune_tau_25 | 24 | 24 | 0.375 | 187.035 | 238.222 | 8636.61 | 0.243428 | 0.248592 | 23 | — |
| DocVQA_highN | pixelprune_tau_35 | 48 | 48 | 0.837498 | 1706.09 | 3395.23 | 10703.8 | 0.278023 | 0.237878 | 0 | — |
| DocVQA_other | pixelprune_tau_35 | 32 | 32 | 0.734573 | 766.54 | 1216.75 | 9339.82 | 0.293677 | 0.312466 | 1 | — |
| OCRBench | pixelprune_tau_35 | 32 | 32 | 0.53125 | 211.501 | 688.07 | 9156.09 | 0.410899 | 0.306333 | 23 | — |
| ChartQA | pixelprune_tau_35 | 24 | 24 | 0.625 | 143.394 | 158.003 | 8610.6 | 0.35903 | 0.291855 | 23 | — |
| TextVQA | pixelprune_tau_35 | 24 | 24 | 0.597222 | 195.544 | 252.615 | 8669.64 | 0.346514 | 0.351577 | 12 | — |
| DocVQA_highN | pixelprune_tau_50 | 48 | 48 | 0.94097 | 1851.73 | 3429.42 | 10703.8 | 0.352569 | 0.287764 | 0 | — |
| DocVQA_other | pixelprune_tau_50 | 32 | 32 | 0.882639 | 878.718 | 1316.36 | 9364.12 | 0.433371 | 0.414414 | 1 | — |
| OCRBench | pixelprune_tau_50 | 32 | 32 | 0.84375 | 229.218 | 792.03 | 9156.1 | 0.66273 | 0.420022 | 22 | — |
| ChartQA | pixelprune_tau_50 | 24 | 24 | 0.708333 | 144.03 | 157.928 | 8610.6 | 0.414218 | 0.339762 | 21 | — |
| TextVQA | pixelprune_tau_50 | 24 | 24 | 0.777778 | 222.193 | 290.357 | 8688.75 | 0.543535 | 0.548029 | 0 | — |
| DocVQA_highN | previt_grad_matched_25 | 48 | 48 | 0.877799 | 1059.03 | 2915.49 | 10704.2 | 0.252787 | 0.252367 | 0 | — |
| DocVQA_other | previt_grad_matched_25 | 32 | 32 | 0.691716 | 381.477 | 438.072 | 9018.39 | 0.273987 | 0.256745 | 3 | — |
| OCRBench | previt_grad_matched_25 | 32 | 32 | 0.84375 | 144.223 | 421.32 | 9156.23 | 0.760465 | 0.352035 | 26 | — |
| ChartQA | previt_grad_matched_25 | 24 | 24 | 0.75 | 112.549 | 117.192 | 8610.63 | 0.651829 | 0.582273 | 24 | — |
| TextVQA | previt_grad_matched_25 | 24 | 24 | 0.847222 | 119.811 | 124.54 | 8613.92 | 0.362105 | 0.354955 | 24 | — |
| DocVQA_highN | previt_grad_matched_35 | 48 | 48 | 0.909834 | 1420.38 | 3892.48 | 10704.2 | 0.351921 | 0.351595 | 0 | — |
| DocVQA_other | previt_grad_matched_35 | 32 | 32 | 0.766716 | 500.176 | 582.694 | 9018.39 | 0.369206 | 0.356192 | 1 | — |
| OCRBench | previt_grad_matched_35 | 32 | 32 | 0.90625 | 162.756 | 565.087 | 9156.23 | 0.78137 | 0.43012 | 23 | — |
| ChartQA | previt_grad_matched_35 | 24 | 24 | 0.791667 | 113.714 | 118.872 | 8610.63 | 0.655996 | 0.592532 | 23 | — |
| TextVQA | previt_grad_matched_35 | 24 | 24 | 0.888889 | 122.071 | 145.324 | 8613.92 | 0.385558 | 0.383333 | 12 | — |
| DocVQA_highN | previt_grad_matched_50 | 48 | 48 | 0.900791 | 2068.65 | 5713.23 | 10796 | 0.503179 | 0.50262 | 0 | — |
| DocVQA_other | previt_grad_matched_50 | 32 | 32 | 0.862326 | 667.467 | 787.905 | 9045.29 | 0.51411 | 0.505488 | 1 | — |
| OCRBench | previt_grad_matched_50 | 32 | 32 | 0.90625 | 194.88 | 759.408 | 9187.46 | 0.823472 | 0.556692 | 22 | — |
| ChartQA | previt_grad_matched_50 | 24 | 24 | 0.791667 | 116.342 | 120.762 | 8626.52 | 0.665995 | 0.613254 | 21 | — |
| TextVQA | previt_grad_matched_50 | 24 | 24 | 0.875 | 140.048 | 191.11 | 8622.87 | 0.510468 | 0.509741 | 0 | — |

### InternVL3-8B within the five sampling strata

| Stratum | Arm | Scheduled | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN | Floor union | Unattainable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DocVQA_highN | clearexit_matched_25 | 48 | 48 | 0.620533 | 558.498 | 951.132 | 15504.1 | 0.268583 | 0.283636 | 12 | 0 |
| DocVQA_other | clearexit_matched_25 | 32 | 32 | 0.773624 | 538.872 | 643.872 | 15504.1 | 0.308076 | 0.317136 | 5 | 0 |
| OCRBench | clearexit_matched_25 | 32 | 32 | 0.625 | 321.439 | 619.225 | 15504.1 | 0.275059 | 0.22963 | 20 | 0 |
| ChartQA | clearexit_matched_25 | 24 | 24 | 0.541667 | 226.371 | 237.712 | 15504.1 | 0.183761 | 0.146341 | 24 | 0 |
| TextVQA | clearexit_matched_25 | 24 | 24 | 0.611111 | 372.108 | 626.317 | 15504.1 | 0.236661 | 0.256637 | 14 | 0 |
| DocVQA_highN | clearexit_matched_35 | 48 | 48 | 0.679561 | 595.744 | 946.3 | 15504.1 | 0.324752 | 0.323636 | 4 | 0 |
| DocVQA_other | clearexit_matched_35 | 32 | 32 | 0.825707 | 572.984 | 645.324 | 15553.9 | 0.352857 | 0.352941 | 1 | 0 |
| OCRBench | clearexit_matched_35 | 32 | 32 | 0.6875 | 421.406 | 777.351 | 15554.4 | 0.398946 | 0.381481 | 11 | 0 |
| ChartQA | clearexit_matched_35 | 24 | 24 | 0.666667 | 277.202 | 394.66 | 15551.6 | 0.262515 | 0.243902 | 18 | 0 |
| TextVQA | clearexit_matched_35 | 24 | 24 | 0.680556 | 440.529 | 619.303 | 15504.1 | 0.336844 | 0.353982 | 8 | 0 |
| DocVQA_highN | clearexit_matched_50 | 48 | 48 | 0.831676 | 777.782 | 1121.53 | 15553.5 | 0.523012 | 0.523636 | 0 | 0 |
| DocVQA_other | clearexit_matched_50 | 32 | 32 | 0.938802 | 744.98 | 819.719 | 15553.9 | 0.51151 | 0.521739 | 1 | 0 |
| OCRBench | clearexit_matched_50 | 32 | 32 | 0.8125 | 498.074 | 804.348 | 15554.8 | 0.529578 | 0.496296 | 5 | 0 |
| ChartQA | clearexit_matched_50 | 24 | 24 | 0.791667 | 483.137 | 546.886 | 15551.6 | 0.643468 | 0.634146 | 2 | 0 |
| TextVQA | clearexit_matched_50 | 24 | 24 | 0.777778 | 574.533 | 790.727 | 15551.2 | 0.530983 | 0.530973 | 2 | 0 |
| DocVQA_highN | full | 48 | 48 | 0.911725 | 1270.23 | 1674.95 | 15883.2 | 1 | 1 | 0 | 0 |
| DocVQA_other | full | 32 | 32 | 0.90625 | 1281.24 | 1380.23 | 15883.5 | 1 | 1 | 0 | 0 |
| OCRBench | full | 32 | 32 | 0.84375 | 869.272 | 1358.21 | 15884.5 | 1 | 1 | 2 | 0 |
| ChartQA | full | 24 | 24 | 0.791667 | 689.43 | 720.299 | 15881.3 | 1 | 1 | 1 | 0 |
| TextVQA | full | 24 | 24 | 0.930556 | 969.94 | 1371.92 | 15882.6 | 1 | 1 | 0 | 0 |
| DocVQA_highN | internvl_resize_25 | 48 | 48 | 0.723996 | 444.847 | 838.383 | 15443 | 0.268583 | 0.283636 | 12 | 48 |
| DocVQA_other | internvl_resize_25 | 32 | 32 | 0.820387 | 427.737 | 538.17 | 15442.8 | 0.308076 | 0.317136 | 5 | 32 |
| OCRBench | internvl_resize_25 | 32 | 32 | 0.78125 | 237.99 | 506.52 | 15445.1 | 0.275059 | 0.22963 | 20 | 30 |
| ChartQA | internvl_resize_25 | 24 | 24 | 0.666667 | 149.833 | 157.647 | 15225 | 0.183761 | 0.146341 | 24 | 24 |
| TextVQA | internvl_resize_25 | 24 | 24 | 0.819444 | 277.72 | 522.723 | 15443.2 | 0.236661 | 0.256637 | 14 | 24 |
| DocVQA_highN | internvl_resize_35 | 48 | 48 | 0.773983 | 487.083 | 841.215 | 15443 | 0.324752 | 0.323636 | 4 | 48 |
| DocVQA_other | internvl_resize_35 | 32 | 32 | 0.884375 | 467.283 | 542.148 | 15554 | 0.352857 | 0.352941 | 1 | 32 |
| OCRBench | internvl_resize_35 | 32 | 32 | 0.78125 | 353.571 | 702.582 | 15554.5 | 0.398946 | 0.381481 | 11 | 32 |
| ChartQA | internvl_resize_35 | 24 | 24 | 0.75 | 210.431 | 344.838 | 15551.7 | 0.262515 | 0.243902 | 18 | 24 |
| TextVQA | internvl_resize_35 | 24 | 24 | 0.861111 | 360.107 | 515.973 | 15443.2 | 0.336844 | 0.353982 | 8 | 24 |
| DocVQA_highN | internvl_resize_50 | 48 | 48 | 0.873383 | 701.101 | 1034.39 | 15553.6 | 0.523012 | 0.523636 | 0 | 46 |
| DocVQA_other | internvl_resize_50 | 32 | 32 | 0.90625 | 663.775 | 738.477 | 15554 | 0.51151 | 0.521739 | 1 | 31 |
| OCRBench | internvl_resize_50 | 32 | 32 | 0.8125 | 441.337 | 722.061 | 15554.9 | 0.529578 | 0.496296 | 5 | 30 |
| ChartQA | internvl_resize_50 | 24 | 24 | 0.833333 | 448.425 | 522.769 | 15551.7 | 0.643468 | 0.634146 | 2 | 24 |
| TextVQA | internvl_resize_50 | 24 | 24 | 0.861111 | 515.859 | 710.297 | 15551.3 | 0.530983 | 0.530973 | 2 | 22 |
| DocVQA_highN | internvl_resize_adapt_25 | 48 | 48 | 0.723996 | 443.519 | 838.748 | 15443 | 0.268583 | 0.283636 | 12 | 48 |
| DocVQA_other | internvl_resize_adapt_25 | 32 | 32 | 0.820387 | 428.627 | 540.126 | 15442.8 | 0.308076 | 0.317136 | 5 | 32 |
| OCRBench | internvl_resize_adapt_25 | 32 | 32 | 0.78125 | 237.895 | 522.77 | 15445.1 | 0.275059 | 0.22963 | 20 | 25 |
| ChartQA | internvl_resize_adapt_25 | 24 | 24 | 0.666667 | 149.023 | 157.155 | 15225 | 0.183761 | 0.146341 | 24 | 22 |
| TextVQA | internvl_resize_adapt_25 | 24 | 24 | 0.819444 | 279.824 | 527.356 | 15443.2 | 0.236661 | 0.256637 | 14 | 22 |
| DocVQA_highN | internvl_resize_adapt_35 | 48 | 48 | 0.773983 | 486.829 | 839.431 | 15443 | 0.324752 | 0.323636 | 4 | 48 |
| DocVQA_other | internvl_resize_adapt_35 | 32 | 32 | 0.884375 | 468.922 | 543.251 | 15554 | 0.352857 | 0.352941 | 1 | 32 |
| OCRBench | internvl_resize_adapt_35 | 32 | 32 | 0.78125 | 353.487 | 701.691 | 15554.5 | 0.398946 | 0.381481 | 11 | 30 |
| ChartQA | internvl_resize_adapt_35 | 24 | 24 | 0.75 | 209.306 | 324.672 | 15551.7 | 0.262515 | 0.243902 | 18 | 23 |
| TextVQA | internvl_resize_adapt_35 | 24 | 24 | 0.861111 | 360.731 | 527.212 | 15443.2 | 0.336844 | 0.353982 | 8 | 24 |
| DocVQA_highN | internvl_resize_adapt_50 | 48 | 48 | 0.873383 | 700.026 | 1038.82 | 15553.6 | 0.523012 | 0.523636 | 0 | 46 |
| DocVQA_other | internvl_resize_adapt_50 | 32 | 32 | 0.90625 | 664.761 | 735.552 | 15554 | 0.51151 | 0.521739 | 1 | 31 |
| OCRBench | internvl_resize_adapt_50 | 32 | 32 | 0.8125 | 441.85 | 720.338 | 15554.9 | 0.529578 | 0.496296 | 5 | 28 |
| ChartQA | internvl_resize_adapt_50 | 24 | 24 | 0.833333 | 443.819 | 527.027 | 15551.7 | 0.643468 | 0.634146 | 2 | 23 |
| TextVQA | internvl_resize_adapt_50 | 24 | 24 | 0.861111 | 516.67 | 718.085 | 15551.3 | 0.530983 | 0.530973 | 2 | 22 |
| DocVQA_highN | pixelprune_tile_adapt_25 | 48 | 48 | 0.78132 | 804.233 | 1101.83 | 15578.5 | 0.290735 | 0.288473 | 10 | 0 |
| DocVQA_other | pixelprune_tile_adapt_25 | 32 | 32 | 0.58125 | 766.898 | 1096.53 | 15704.9 | 0.278365 | 0.286455 | 9 | 0 |
| OCRBench | pixelprune_tile_adapt_25 | 32 | 32 | 0.5 | 483.239 | 917.152 | 15592.7 | 0.269093 | 0.219444 | 17 | 0 |
| ChartQA | pixelprune_tile_adapt_25 | 24 | 24 | 0.666667 | 401.993 | 504.834 | 15379.1 | 0.235089 | 0.202506 | 12 | 0 |
| TextVQA | pixelprune_tile_adapt_25 | 24 | 24 | 0.416667 | 547.104 | 883.251 | 15576.3 | 0.241255 | 0.231869 | 11 | 0 |
| DocVQA_highN | pixelprune_tile_adapt_35 | 48 | 48 | 0.859199 | 867.55 | 1119.88 | 15596.7 | 0.365589 | 0.358707 | 3 | 0 |
| DocVQA_other | pixelprune_tile_adapt_35 | 32 | 32 | 0.886719 | 870.67 | 1141.11 | 15762.9 | 0.389058 | 0.393173 | 1 | 0 |
| OCRBench | pixelprune_tile_adapt_35 | 32 | 32 | 0.65625 | 532.976 | 925.949 | 15629.8 | 0.332679 | 0.290987 | 10 | 0 |
| ChartQA | pixelprune_tile_adapt_35 | 24 | 24 | 0.75 | 427.072 | 516.863 | 15417.1 | 0.29139 | 0.258956 | 2 | 0 |
| TextVQA | pixelprune_tile_adapt_35 | 24 | 24 | 0.625 | 630.315 | 1057.47 | 15685.5 | 0.351399 | 0.343612 | 3 | 0 |
| DocVQA_highN | pixelprune_tile_adapt_50 | 48 | 48 | 0.900937 | 947.608 | 1302.64 | 15777.5 | 0.457096 | 0.447038 | 2 | 0 |
| DocVQA_other | pixelprune_tile_adapt_50 | 32 | 32 | 0.875 | 957.79 | 1317.65 | 15818.8 | 0.493784 | 0.493656 | 0 | 0 |
| OCRBench | pixelprune_tile_adapt_50 | 32 | 32 | 0.75 | 659.456 | 1238.44 | 15801 | 0.515477 | 0.488252 | 2 | 0 |
| ChartQA | pixelprune_tile_adapt_50 | 24 | 24 | 0.833333 | 456.958 | 544.795 | 15445.4 | 0.348643 | 0.317812 | 1 | 0 |
| TextVQA | pixelprune_tile_adapt_50 | 24 | 24 | 0.833333 | 785.822 | 1397.51 | 15791.5 | 0.563818 | 0.567011 | 0 | 0 |
| DocVQA_highN | pixelprune_tile_tau0 | 48 | 48 | 0.912931 | 938.826 | 1384.73 | 15856.4 | 0.700968 | 0.669545 | 0 | 0 |
| DocVQA_other | pixelprune_tile_tau0 | 32 | 32 | 0.90625 | 994.223 | 1393.47 | 15857.7 | 0.75031 | 0.734345 | 0 | 0 |
| OCRBench | pixelprune_tile_tau0 | 32 | 32 | 0.8125 | 747.158 | 1357.83 | 15855 | 0.865811 | 0.835764 | 2 | 0 |
| ChartQA | pixelprune_tile_tau0 | 24 | 24 | 0.791667 | 405.603 | 568.735 | 15476 | 0.514993 | 0.496856 | 0 | 0 |
| TextVQA | pixelprune_tile_tau0 | 24 | 24 | 0.888889 | 970.769 | 1390.82 | 15856.7 | 0.991812 | 0.993553 | 0 | 0 |
| DocVQA_highN | pixelprune_tile_tau_25 | 48 | 48 | 0.767432 | 800.44 | 1103.11 | 15578.5 | 0.278933 | 0.277614 | 0 | 0 |
| DocVQA_other | pixelprune_tile_tau_25 | 32 | 32 | 0.58125 | 756.658 | 1098.51 | 15704.9 | 0.259411 | 0.272069 | 0 | 0 |
| OCRBench | pixelprune_tile_tau_25 | 32 | 32 | 0.46875 | 464.214 | 933.702 | 15592.7 | 0.183532 | 0.182393 | 5 | 0 |
| ChartQA | pixelprune_tile_tau_25 | 24 | 24 | 0.666667 | 395.588 | 505.259 | 15379.1 | 0.214767 | 0.191263 | 2 | 0 |
| TextVQA | pixelprune_tile_tau_25 | 24 | 24 | 0.416667 | 532.947 | 884.185 | 15576.3 | 0.216129 | 0.213893 | 2 | 0 |
| DocVQA_highN | pixelprune_tile_tau_35 | 48 | 48 | 0.859199 | 865.855 | 1163.98 | 15596.7 | 0.363842 | 0.357443 | 0 | 0 |
| DocVQA_other | pixelprune_tile_tau_35 | 32 | 32 | 0.886719 | 865.118 | 1152.15 | 15762.9 | 0.388901 | 0.393083 | 0 | 0 |
| OCRBench | pixelprune_tile_tau_35 | 32 | 32 | 0.625 | 525.06 | 932.731 | 15629.8 | 0.285292 | 0.274349 | 2 | 0 |
| ChartQA | pixelprune_tile_tau_35 | 24 | 24 | 0.75 | 428.001 | 523.62 | 15417.1 | 0.281438 | 0.257336 | 1 | 0 |
| TextVQA | pixelprune_tile_tau_35 | 24 | 24 | 0.583333 | 630.032 | 1041.58 | 15685.5 | 0.344941 | 0.340017 | 0 | 0 |
| DocVQA_highN | pixelprune_tile_tau_50 | 48 | 48 | 0.900937 | 944.733 | 1300.08 | 15777.5 | 0.456805 | 0.446818 | 0 | 0 |
| DocVQA_other | pixelprune_tile_tau_50 | 32 | 32 | 0.875 | 958.528 | 1318.14 | 15818.8 | 0.493784 | 0.493656 | 0 | 0 |
| OCRBench | pixelprune_tile_tau_50 | 32 | 32 | 0.71875 | 661.106 | 1251.89 | 15801 | 0.498631 | 0.486256 | 2 | 0 |
| ChartQA | pixelprune_tile_tau_50 | 24 | 24 | 0.833333 | 460.528 | 540.889 | 15445.4 | 0.338877 | 0.316382 | 1 | 0 |
| TextVQA | pixelprune_tile_tau_50 | 24 | 24 | 0.833333 | 784.489 | 1382.67 | 15791.5 | 0.563818 | 0.567011 | 0 | 0 |
| DocVQA_highN | previt_grad_matched_25 | 48 | 48 | 0.536314 | 479.105 | 870.608 | 15451.5 | 0.268583 | 0.283636 | 12 | 0 |
| DocVQA_other | previt_grad_matched_25 | 32 | 32 | 0.670905 | 455.849 | 560.103 | 15451.3 | 0.308076 | 0.317136 | 5 | 0 |
| OCRBench | previt_grad_matched_25 | 32 | 32 | 0.3125 | 258.076 | 529.286 | 15453.6 | 0.275059 | 0.22963 | 20 | 0 |
| ChartQA | previt_grad_matched_25 | 24 | 24 | 0.541667 | 175.151 | 184.623 | 15277.5 | 0.183761 | 0.146341 | 24 | 0 |
| TextVQA | previt_grad_matched_25 | 24 | 24 | 0.652778 | 304.952 | 543.917 | 15451.6 | 0.236661 | 0.256637 | 14 | 0 |
| DocVQA_highN | previt_grad_matched_35 | 48 | 48 | 0.616175 | 515.61 | 866.504 | 15451.5 | 0.324752 | 0.323636 | 4 | 0 |
| DocVQA_other | previt_grad_matched_35 | 32 | 32 | 0.764655 | 493.429 | 561.481 | 15553.9 | 0.352857 | 0.352941 | 1 | 0 |
| OCRBench | previt_grad_matched_35 | 32 | 32 | 0.53125 | 369.104 | 712.476 | 15554.4 | 0.398946 | 0.381481 | 11 | 0 |
| ChartQA | previt_grad_matched_35 | 24 | 24 | 0.583333 | 231.095 | 347.621 | 15551.6 | 0.262515 | 0.243902 | 18 | 0 |
| TextVQA | previt_grad_matched_35 | 24 | 24 | 0.638889 | 380.682 | 542.97 | 15451.6 | 0.336844 | 0.353982 | 8 | 0 |
| DocVQA_highN | previt_grad_matched_50 | 48 | 48 | 0.784194 | 722.853 | 1062.98 | 15553.5 | 0.523012 | 0.523636 | 0 | 0 |
| DocVQA_other | previt_grad_matched_50 | 32 | 32 | 0.875316 | 685.812 | 753.558 | 15553.9 | 0.51151 | 0.521739 | 1 | 0 |
| OCRBench | previt_grad_matched_50 | 32 | 32 | 0.71875 | 454.164 | 737.066 | 15554.8 | 0.529578 | 0.496296 | 5 | 0 |
| ChartQA | previt_grad_matched_50 | 24 | 24 | 0.708333 | 456.946 | 529.053 | 15551.6 | 0.643468 | 0.634146 | 2 | 0 |
| TextVQA | previt_grad_matched_50 | 24 | 24 | 0.736111 | 530.591 | 738.508 | 15551.2 | 0.530983 | 0.530973 | 2 | 0 |

### Qwen3-VL-8B within the five sampling strata

| Stratum | Arm | Scheduled | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN | Floor union | Unattainable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DocVQA_highN | clearexit_L8_matched_25 | 48 | 48 | 0.880094 | 2779.48 | 7916.24 | 19581.9 | 0.252787 | 0.252367 | 0 | — |
| DocVQA_other | clearexit_L8_matched_25 | 32 | 32 | 0.864931 | 854.228 | 1026.36 | 17427.4 | 0.273987 | 0.256745 | 3 | — |
| OCRBench | clearexit_L8_matched_25 | 32 | 32 | 0.84375 | 261.532 | 972.773 | 17603.6 | 0.760465 | 0.352035 | 26 | — |
| ChartQA | clearexit_L8_matched_25 | 24 | 24 | 0.833333 | 217.26 | 261.702 | 16906.3 | 0.651829 | 0.582273 | 24 | — |
| TextVQA | clearexit_L8_matched_25 | 24 | 24 | 0.888889 | 239.981 | 268.627 | 16910.5 | 0.362105 | 0.354955 | 24 | — |
| DocVQA_highN | clearexit_L8_matched_35 | 48 | 48 | 0.920356 | 3241.76 | 9049.45 | 19581.9 | 0.351921 | 0.351595 | 0 | — |
| DocVQA_other | clearexit_L8_matched_35 | 32 | 32 | 0.888368 | 1024.58 | 1236.59 | 17427.4 | 0.369206 | 0.356192 | 1 | — |
| OCRBench | clearexit_L8_matched_35 | 32 | 32 | 0.875 | 286.805 | 1152.28 | 17603.6 | 0.78137 | 0.43012 | 23 | — |
| ChartQA | clearexit_L8_matched_35 | 24 | 24 | 0.833333 | 209.265 | 234.625 | 16906.3 | 0.655996 | 0.592532 | 23 | — |
| TextVQA | clearexit_L8_matched_35 | 24 | 24 | 0.916667 | 244.987 | 308.776 | 16910.5 | 0.385558 | 0.383333 | 12 | — |
| DocVQA_highN | clearexit_L8_matched_50 | 48 | 48 | 0.95383 | 4027.02 | 11245.1 | 19581.9 | 0.503179 | 0.50262 | 0 | — |
| DocVQA_other | clearexit_L8_matched_50 | 32 | 32 | 0.888368 | 1290.57 | 1529.66 | 17427.4 | 0.51411 | 0.505488 | 1 | — |
| OCRBench | clearexit_L8_matched_50 | 32 | 32 | 0.9375 | 333.259 | 1461.5 | 17603.6 | 0.823472 | 0.556692 | 22 | — |
| ChartQA | clearexit_L8_matched_50 | 24 | 24 | 0.833333 | 213.365 | 232.076 | 16906.3 | 0.665995 | 0.613254 | 21 | — |
| TextVQA | clearexit_L8_matched_50 | 24 | 24 | 0.930556 | 282.068 | 374.487 | 16910.5 | 0.510468 | 0.509741 | 0 | — |
| DocVQA_highN | full | 48 | 39 | 0.941572 | 4321.25 | 8398.77 | 20076 | 1 | 1 | 0 | — |
| DocVQA_other | full | 32 | 32 | 0.899306 | 2259.99 | 2708.75 | 18080.1 | 1 | 1 | 0 | — |
| OCRBench | full | 32 | 32 | 0.9375 | 502.577 | 2578.19 | 18418.2 | 1 | 1 | 20 | — |
| ChartQA | full | 24 | 24 | 0.791667 | 265.001 | 341.694 | 17075.6 | 1 | 1 | 4 | — |
| TextVQA | full | 24 | 24 | 0.930556 | 400.106 | 542.998 | 17083.3 | 1 | 1 | 0 | — |
| DocVQA_highN | naive_resize_25 | 48 | 48 | 0.969384 | 1290.13 | 3258.46 | 18117.7 | 0.251443 | 0.251378 | 0 | — |
| DocVQA_other | naive_resize_25 | 32 | 32 | 0.848999 | 501.066 | 594.072 | 17078.6 | 0.252285 | 0.252151 | 3 | — |
| OCRBench | naive_resize_25 | 32 | 32 | 0.8125 | 180.448 | 556.725 | 17158.1 | 0.254849 | 0.251534 | 26 | — |
| ChartQA | naive_resize_25 | 24 | 24 | 0.583333 | 128.097 | 133.5 | 16823.2 | 0.253927 | 0.254309 | 24 | — |
| TextVQA | naive_resize_25 | 24 | 24 | 0.75 | 152.085 | 192.503 | 16824.1 | 0.251233 | 0.251182 | 24 | — |
| DocVQA_highN | naive_resize_35 | 48 | 48 | 0.940142 | 1875.45 | 4794.67 | 18670.4 | 0.349676 | 0.349827 | 0 | — |
| DocVQA_other | naive_resize_35 | 32 | 32 | 0.893204 | 695.129 | 825.376 | 17206.1 | 0.350474 | 0.350607 | 1 | — |
| OCRBench | naive_resize_35 | 32 | 32 | 0.84375 | 218.285 | 781.55 | 17322.8 | 0.353298 | 0.349989 | 23 | — |
| ChartQA | naive_resize_35 | 24 | 24 | 0.75 | 138.911 | 147.472 | 16856.3 | 0.353227 | 0.352483 | 23 | — |
| TextVQA | naive_resize_35 | 24 | 24 | 0.833333 | 195.643 | 246.627 | 16859.5 | 0.348232 | 0.348311 | 12 | — |
| DocVQA_highN | naive_resize_50 | 48 | 48 | 0.973361 | 2914.33 | 7616.54 | 19484 | 0.499218 | 0.499751 | 0 | — |
| DocVQA_other | naive_resize_50 | 32 | 32 | 0.896181 | 1027.64 | 1230.03 | 17409.6 | 0.499299 | 0.499162 | 1 | — |
| OCRBench | naive_resize_50 | 32 | 32 | 0.8125 | 289.453 | 1190.77 | 17573.5 | 0.503954 | 0.502024 | 22 | — |
| ChartQA | naive_resize_50 | 24 | 24 | 0.791667 | 161.993 | 203.525 | 16908.3 | 0.506581 | 0.506463 | 21 | — |
| TextVQA | naive_resize_50 | 24 | 24 | 0.902778 | 247.412 | 319.481 | 16908.5 | 0.502532 | 0.502534 | 0 | — |
| DocVQA_highN | naive_resize_adapt_25 | 48 | 48 | 0.969384 | 1302.07 | 3267.41 | 18117.7 | 0.252787 | 0.252367 | 0 | — |
| DocVQA_other | naive_resize_adapt_25 | 32 | 32 | 0.880249 | 511.135 | 597.538 | 17078.6 | 0.273987 | 0.256745 | 3 | — |
| OCRBench | naive_resize_adapt_25 | 32 | 32 | 0.9375 | 200.638 | 573.467 | 17158.1 | 0.760465 | 0.352035 | 26 | — |
| ChartQA | naive_resize_adapt_25 | 24 | 24 | 0.75 | 184.413 | 206.517 | 16829.1 | 0.651829 | 0.582273 | 24 | — |
| TextVQA | naive_resize_adapt_25 | 24 | 24 | 0.861111 | 198.187 | 204.884 | 16829.2 | 0.362105 | 0.354955 | 24 | — |
| DocVQA_highN | naive_resize_adapt_35 | 48 | 48 | 0.960975 | 1890.21 | 4794 | 18670.4 | 0.351921 | 0.351595 | 0 | — |
| DocVQA_other | naive_resize_adapt_35 | 32 | 32 | 0.885764 | 705.59 | 836.036 | 17217.3 | 0.369206 | 0.356192 | 1 | — |
| OCRBench | naive_resize_adapt_35 | 32 | 32 | 0.90625 | 231.055 | 793.223 | 17330.9 | 0.78137 | 0.43012 | 23 | — |
| ChartQA | naive_resize_adapt_35 | 24 | 24 | 0.75 | 186.12 | 205.916 | 16859.7 | 0.655996 | 0.592532 | 23 | — |
| TextVQA | naive_resize_adapt_35 | 24 | 24 | 0.861111 | 205.331 | 247.641 | 16865.9 | 0.385558 | 0.383333 | 12 | — |
| DocVQA_highN | naive_resize_adapt_50 | 48 | 48 | 0.982033 | 2934.81 | 7655.5 | 19503.9 | 0.503179 | 0.50262 | 0 | — |
| DocVQA_other | naive_resize_adapt_50 | 32 | 32 | 0.896181 | 1040.91 | 1231.06 | 17413.3 | 0.51411 | 0.505488 | 1 | — |
| OCRBench | naive_resize_adapt_50 | 32 | 32 | 0.90625 | 287.853 | 1179.67 | 17583.3 | 0.823472 | 0.556692 | 22 | — |
| ChartQA | naive_resize_adapt_50 | 24 | 24 | 0.75 | 192.112 | 216.027 | 16914.3 | 0.665995 | 0.613254 | 21 | — |
| TextVQA | naive_resize_adapt_50 | 24 | 24 | 0.833333 | 249.072 | 325.085 | 16908.5 | 0.510468 | 0.509741 | 0 | — |
| DocVQA_highN | pixelprune_adapt_25 | 48 | 48 | 0.691301 | 1842.88 | 3674.29 | 19168 | 0.217261 | 0.191302 | 13 | — |
| DocVQA_other | pixelprune_adapt_25 | 32 | 32 | 0.57164 | 904.799 | 1724.87 | 17704.5 | 0.28023 | 0.266674 | 14 | — |
| OCRBench | pixelprune_adapt_25 | 32 | 32 | 0.84375 | 262.02 | 798.15 | 17476.9 | 0.771866 | 0.352035 | 28 | — |
| ChartQA | pixelprune_adapt_25 | 24 | 24 | 0.708333 | 212.207 | 237.032 | 16880.8 | 0.644365 | 0.574066 | 24 | — |
| TextVQA | pixelprune_adapt_25 | 24 | 24 | 0.458333 | 274.927 | 355.916 | 16917 | 0.405975 | 0.402027 | 23 | — |
| DocVQA_highN | pixelprune_adapt_35 | 48 | 48 | 0.874142 | 2049.14 | 3828.97 | 19168.1 | 0.281089 | 0.239655 | 5 | — |
| DocVQA_other | pixelprune_adapt_35 | 32 | 32 | 0.795078 | 992.017 | 1706.79 | 17723.2 | 0.328142 | 0.320857 | 8 | — |
| OCRBench | pixelprune_adapt_35 | 32 | 32 | 0.84375 | 266.517 | 863.436 | 17476.9 | 0.778678 | 0.371621 | 25 | — |
| ChartQA | pixelprune_adapt_35 | 24 | 24 | 0.791667 | 211.595 | 234.49 | 16880.8 | 0.644365 | 0.574066 | 24 | — |
| TextVQA | pixelprune_adapt_35 | 24 | 24 | 0.611111 | 286.592 | 381.093 | 16955.4 | 0.442484 | 0.441329 | 16 | — |
| DocVQA_highN | pixelprune_adapt_50 | 48 | 48 | 0.951225 | 2274.64 | 3921.15 | 19168.1 | 0.352569 | 0.287764 | 0 | — |
| DocVQA_other | pixelprune_adapt_50 | 32 | 32 | 0.896181 | 1175.54 | 1849.3 | 17751.4 | 0.433371 | 0.414414 | 1 | — |
| OCRBench | pixelprune_adapt_50 | 32 | 32 | 0.9375 | 293.45 | 1002.26 | 17476.9 | 0.819487 | 0.452448 | 23 | — |
| ChartQA | pixelprune_adapt_50 | 24 | 24 | 0.833333 | 211.768 | 238.636 | 16880.8 | 0.644782 | 0.575092 | 23 | — |
| TextVQA | pixelprune_adapt_50 | 24 | 24 | 0.805556 | 332.028 | 440.575 | 16977.6 | 0.572835 | 0.574155 | 7 | — |
| DocVQA_highN | pixelprune_tau0 | 48 | 48 | 0.910861 | 2989.51 | 5749.72 | 19168.1 | 0.653556 | 0.499453 | 0 | — |
| DocVQA_other | pixelprune_tau0 | 32 | 32 | 0.896181 | 1565.07 | 2733.23 | 17921.2 | 0.726027 | 0.698899 | 0 | — |
| OCRBench | pixelprune_tau0 | 32 | 32 | 0.90625 | 378.084 | 993.061 | 18219 | 0.899264 | 0.733449 | 17 | — |
| ChartQA | pixelprune_tau0 | 24 | 24 | 0.833333 | 201.676 | 261.117 | 16997 | 0.712527 | 0.692552 | 0 | — |
| TextVQA | pixelprune_tau0 | 24 | 24 | 0.930556 | 401.576 | 543.359 | 17042.3 | 0.994033 | 0.994482 | 0 | — |
| DocVQA_highN | pixelprune_tau_25 | 48 | 48 | 0.691301 | 1837.25 | 3658.19 | 19168 | 0.206981 | 0.184736 | 0 | — |
| DocVQA_other | pixelprune_tau_25 | 32 | 32 | 0.506536 | 883.897 | 1706.72 | 17704.5 | 0.220998 | 0.24125 | 3 | — |
| OCRBench | pixelprune_tau_25 | 32 | 32 | 0.375 | 250.102 | 795.74 | 17476.9 | 0.285847 | 0.248705 | 26 | — |
| ChartQA | pixelprune_tau_25 | 24 | 24 | 0.416667 | 163.053 | 180.338 | 16880.8 | 0.29771 | 0.232048 | 24 | — |
| TextVQA | pixelprune_tau_25 | 24 | 24 | 0.375 | 233.21 | 353.657 | 16917 | 0.243428 | 0.248592 | 23 | — |
| DocVQA_highN | pixelprune_tau_35 | 48 | 48 | 0.874142 | 2043.97 | 3834.82 | 19168.1 | 0.278023 | 0.237878 | 0 | — |
| DocVQA_other | pixelprune_tau_35 | 32 | 32 | 0.723649 | 982.394 | 1713.81 | 17723.2 | 0.293677 | 0.312466 | 1 | — |
| OCRBench | pixelprune_tau_35 | 32 | 32 | 0.59375 | 261.991 | 868.301 | 17476.9 | 0.410899 | 0.306333 | 23 | — |
| ChartQA | pixelprune_tau_35 | 24 | 24 | 0.791667 | 167.658 | 188.311 | 16880.8 | 0.35903 | 0.291855 | 23 | — |
| TextVQA | pixelprune_tau_35 | 24 | 24 | 0.611111 | 259.194 | 377.281 | 16955.4 | 0.346514 | 0.351577 | 12 | — |
| DocVQA_highN | pixelprune_tau_50 | 48 | 48 | 0.951225 | 2271.74 | 3928.89 | 19168.1 | 0.352569 | 0.287764 | 0 | — |
| DocVQA_other | pixelprune_tau_50 | 32 | 32 | 0.896181 | 1174.06 | 1863.21 | 17751.4 | 0.433371 | 0.414414 | 1 | — |
| OCRBench | pixelprune_tau_50 | 32 | 32 | 0.90625 | 291.604 | 1010.33 | 17476.9 | 0.66273 | 0.420022 | 22 | — |
| ChartQA | pixelprune_tau_50 | 24 | 24 | 0.791667 | 172.477 | 196.894 | 16880.8 | 0.414218 | 0.339762 | 21 | — |
| TextVQA | pixelprune_tau_50 | 24 | 24 | 0.805556 | 320.934 | 434.222 | 16977.6 | 0.543535 | 0.548029 | 0 | — |
| DocVQA_highN | previt_grad_matched_25 | 48 | 48 | 0.911389 | 1436.25 | 3725.71 | 19168.5 | 0.252787 | 0.252367 | 0 | — |
| DocVQA_other | previt_grad_matched_25 | 32 | 32 | 0.741973 | 544.099 | 636.152 | 17326.4 | 0.273987 | 0.256745 | 3 | — |
| OCRBench | previt_grad_matched_25 | 32 | 32 | 0.84375 | 205.607 | 604.028 | 17477 | 0.760465 | 0.352035 | 26 | — |
| ChartQA | previt_grad_matched_25 | 24 | 24 | 0.833333 | 187.366 | 208.29 | 16880.9 | 0.651829 | 0.582273 | 24 | — |
| TextVQA | previt_grad_matched_25 | 24 | 24 | 0.847222 | 203.486 | 211.501 | 16884.5 | 0.362105 | 0.354955 | 24 | — |
| DocVQA_highN | previt_grad_matched_35 | 48 | 48 | 0.920356 | 1992.29 | 5188.98 | 19168.5 | 0.351921 | 0.351595 | 0 | — |
| DocVQA_other | previt_grad_matched_35 | 32 | 32 | 0.823264 | 728.42 | 864.668 | 17326.4 | 0.369206 | 0.356192 | 1 | — |
| OCRBench | previt_grad_matched_35 | 32 | 32 | 0.90625 | 233.637 | 806.959 | 17477 | 0.78137 | 0.43012 | 23 | — |
| ChartQA | previt_grad_matched_35 | 24 | 24 | 0.833333 | 189.262 | 206.613 | 16880.9 | 0.655996 | 0.592532 | 23 | — |
| TextVQA | previt_grad_matched_35 | 24 | 24 | 0.888889 | 209.744 | 254.66 | 16884.5 | 0.385558 | 0.383333 | 12 | — |
| DocVQA_highN | previt_grad_matched_50 | 48 | 48 | 0.931694 | 3003 | 7975.02 | 19366.5 | 0.503179 | 0.50262 | 0 | — |
| DocVQA_other | previt_grad_matched_50 | 32 | 32 | 0.872743 | 1050.09 | 1239.61 | 17379.8 | 0.51411 | 0.505488 | 1 | — |
| OCRBench | previt_grad_matched_50 | 32 | 32 | 0.9375 | 289.689 | 1188.66 | 17541.2 | 0.823472 | 0.556692 | 22 | — |
| ChartQA | previt_grad_matched_50 | 24 | 24 | 0.833333 | 193.837 | 207.584 | 16904.7 | 0.665995 | 0.613254 | 21 | — |
| TextVQA | previt_grad_matched_50 | 24 | 24 | 0.916667 | 250.519 | 322.009 | 16900.4 | 0.510468 | 0.509741 | 0 | — |

### Alternative task and resolution weights

| Model | Arm | Scored n | Equal-task score | Natural DocVQA score | Equal-task, natural DocVQA | Panel task weights, natural DocVQA |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | clearexit_L5_matched_25 | 160 | 0.810071 | 0.810179 | 0.802371 | 0.807173 |
| Qwen3-VL-4B | clearexit_L5_matched_35 | 160 | 0.838242 | 0.782942 | 0.824208 | 0.812304 |
| Qwen3-VL-4B | clearexit_L5_matched_50 | 160 | 0.870709 | 0.862758 | 0.862391 | 0.864712 |
| Qwen3-VL-4B | full | 160 | 0.866369 | 0.862758 | 0.858051 | 0.860546 |
| Qwen3-VL-4B | naive_resize_25 | 160 | 0.771434 | 0.863978 | 0.761133 | 0.796572 |
| Qwen3-VL-4B | naive_resize_35 | 160 | 0.798597 | 0.861798 | 0.791838 | 0.814232 |
| Qwen3-VL-4B | naive_resize_50 | 160 | 0.809233 | 0.921872 | 0.808593 | 0.848436 |
| Qwen3-VL-4B | naive_resize_adapt_25 | 160 | 0.867961 | 0.921478 | 0.865786 | 0.885739 |
| Qwen3-VL-4B | naive_resize_adapt_35 | 160 | 0.868042 | 0.861798 | 0.861283 | 0.862149 |
| Qwen3-VL-4B | naive_resize_adapt_50 | 160 | 0.838613 | 0.901195 | 0.835542 | 0.858931 |
| Qwen3-VL-4B | pixelprune_adapt_25 | 160 | 0.580434 | 0.585039 | 0.565531 | 0.58002 |
| Qwen3-VL-4B | pixelprune_adapt_35 | 160 | 0.751289 | 0.783879 | 0.743713 | 0.762773 |
| Qwen3-VL-4B | pixelprune_adapt_50 | 160 | 0.837916 | 0.887305 | 0.830333 | 0.854069 |
| Qwen3-VL-4B | pixelprune_tau0 | 160 | 0.879062 | 0.858555 | 0.867417 | 0.864694 |
| Qwen3-VL-4B | pixelprune_tau_25 | 160 | 0.431996 | 0.547539 | 0.410322 | 0.45502 |
| Qwen3-VL-4B | pixelprune_tau_35 | 160 | 0.63745 | 0.742807 | 0.62407 | 0.660987 |
| Qwen3-VL-4B | pixelprune_tau_50 | 160 | 0.811875 | 0.887305 | 0.804292 | 0.835319 |
| Qwen3-VL-4B | previt_grad_matched_25 | 160 | 0.811085 | 0.706603 | 0.786894 | 0.761635 |
| Qwen3-VL-4B | previt_grad_matched_35 | 160 | 0.859848 | 0.778166 | 0.841243 | 0.822416 |
| Qwen3-VL-4B | previt_grad_matched_50 | 160 | 0.864581 | 0.865404 | 0.85958 | 0.863952 |
| InternVL3-8B | clearexit_matched_25 | 160 | 0.614887 | 0.761376 | 0.634789 | 0.678605 |
| InternVL3-8B | clearexit_matched_35 | 160 | 0.693185 | 0.814015 | 0.712184 | 0.746591 |
| InternVL3-8B | clearexit_matched_50 | 160 | 0.814118 | 0.930232 | 0.828044 | 0.863033 |
| InternVL3-8B | full | 160 | 0.868877 | 0.906688 | 0.868165 | 0.880427 |
| InternVL3-8B | internvl_resize_25 | 160 | 0.757478 | 0.812676 | 0.770009 | 0.785504 |
| InternVL3-8B | internvl_resize_35 | 160 | 0.802625 | 0.875544 | 0.816976 | 0.835688 |
| InternVL3-8B | internvl_resize_50 | 160 | 0.848369 | 0.903621 | 0.852641 | 0.868477 |
| InternVL3-8B | internvl_resize_adapt_25 | 160 | 0.757478 | 0.812676 | 0.770009 | 0.785504 |
| InternVL3-8B | internvl_resize_adapt_35 | 160 | 0.802625 | 0.875544 | 0.816976 | 0.835688 |
| InternVL3-8B | internvl_resize_adapt_50 | 160 | 0.848369 | 0.903621 | 0.852641 | 0.868477 |
| InternVL3-8B | pixelprune_tile_adapt_25 | 160 | 0.571156 | 0.597256 | 0.545147 | 0.561128 |
| InternVL3-8B | pixelprune_tile_adapt_35 | 160 | 0.725364 | 0.884517 | 0.728942 | 0.779759 |
| InternVL3-8B | pixelprune_tile_adapt_50 | 160 | 0.826807 | 0.877075 | 0.823435 | 0.838537 |
| InternVL3-8B | pixelprune_tile_tau0 | 160 | 0.850829 | 0.906784 | 0.84996 | 0.867976 |
| InternVL3-8B | pixelprune_tile_tau_25 | 160 | 0.561261 | 0.596145 | 0.537057 | 0.554322 |
| InternVL3-8B | pixelprune_tile_tau_35 | 160 | 0.707135 | 0.884517 | 0.710713 | 0.767259 |
| InternVL3-8B | pixelprune_tile_tau_50 | 160 | 0.818995 | 0.877075 | 0.815623 | 0.832287 |
| InternVL3-8B | previt_grad_matched_25 | 160 | 0.524274 | 0.660138 | 0.541771 | 0.571736 |
| InternVL3-8B | previt_grad_matched_35 | 160 | 0.60726 | 0.752777 | 0.626562 | 0.665972 |
| InternVL3-8B | previt_grad_matched_50 | 160 | 0.745959 | 0.868026 | 0.757805 | 0.79443 |
| Qwen3-VL-8B | clearexit_L8_matched_25 | 160 | 0.86 | 0.866144 | 0.858029 | 0.860155 |
| Qwen3-VL-8B | clearexit_L8_matched_35 | 160 | 0.88314 | 0.890927 | 0.878982 | 0.882964 |
| Qwen3-VL-8B | clearexit_L8_matched_50 | 160 | 0.907258 | 0.893605 | 0.898748 | 0.898886 |
| Qwen3-VL-8B | full | 151 | 0.895561 | 0.902687 | 0.890602 | 0.896848 |
| Qwen3-VL-8B | naive_resize_25 | 160 | 0.766766 | 0.85863 | 0.751116 | 0.791815 |
| Qwen3-VL-8B | naive_resize_35 | 160 | 0.837112 | 0.896959 | 0.831011 | 0.85473 |
| Qwen3-VL-8B | naive_resize_50 | 160 | 0.862358 | 0.902355 | 0.852325 | 0.867844 |
| Qwen3-VL-8B | naive_resize_adapt_25 | 160 | 0.870585 | 0.88738 | 0.858998 | 0.872857 |
| Qwen3-VL-8B | naive_resize_adapt_35 | 160 | 0.862063 | 0.891781 | 0.852285 | 0.868807 |
| Qwen3-VL-8B | naive_resize_adapt_50 | 160 | 0.859319 | 0.903049 | 0.848158 | 0.870274 |
| Qwen3-VL-8B | pixelprune_adapt_25 | 160 | 0.663463 | 0.581213 | 0.647907 | 0.634356 |
| Qwen3-VL-8B | pixelprune_adapt_35 | 160 | 0.772261 | 0.801403 | 0.761983 | 0.779868 |
| Qwen3-VL-8B | pixelprune_adapt_50 | 160 | 0.876399 | 0.900584 | 0.869243 | 0.883625 |
| Qwen3-VL-8B | pixelprune_tau0 | 160 | 0.893782 | 0.897355 | 0.891873 | 0.894511 |
| Qwen3-VL-8B | pixelprune_tau_25 | 160 | 0.446015 | 0.521317 | 0.421996 | 0.454409 |
| Qwen3-VL-8B | pixelprune_tau_35 | 160 | 0.702618 | 0.735688 | 0.683054 | 0.697011 |
| Qwen3-VL-8B | pixelprune_tau_50 | 160 | 0.85817 | 0.900584 | 0.851014 | 0.871125 |
| Qwen3-VL-8B | previt_grad_matched_25 | 160 | 0.841982 | 0.755527 | 0.819958 | 0.798597 |
| Qwen3-VL-8B | previt_grad_matched_35 | 160 | 0.877498 | 0.831031 | 0.864876 | 0.855099 |
| Qwen3-VL-8B | previt_grad_matched_50 | 160 | 0.898903 | 0.877459 | 0.89124 | 0.88873 |

### Alternative task and resolution weights mean E2E ms

| Model | Arm | Equal task macro e2e ms | Natural doc only e2e ms | Equal task natural doc e2e ms | Panel task mix natural doc e2e ms |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | clearexit_L5_matched_25 | 423.331 | 638.624 | 270.797 | 394.72 |
| Qwen3-VL-4B | clearexit_L5_matched_35 | 484.694 | 759.381 | 305.505 | 458.606 |
| Qwen3-VL-4B | clearexit_L5_matched_50 | 593.568 | 935.475 | 361.371 | 555.18 |
| Qwen3-VL-4B | full | 1082.56 | 1751.04 | 619.145 | 1001.01 |
| Qwen3-VL-4B | naive_resize_25 | 254.911 | 388.878 | 185.88 | 254.448 |
| Qwen3-VL-4B | naive_resize_35 | 333.106 | 536.711 | 230.228 | 333.84 |
| Qwen3-VL-4B | naive_resize_50 | 469.733 | 756.108 | 300.278 | 454.421 |
| Qwen3-VL-4B | naive_resize_adapt_25 | 259.364 | 390.496 | 189.851 | 257.514 |
| Qwen3-VL-4B | naive_resize_adapt_35 | 337.722 | 541.797 | 233.816 | 337.91 |
| Qwen3-VL-4B | naive_resize_adapt_50 | 473.188 | 763.992 | 303.344 | 459.1 |
| Qwen3-VL-4B | pixelprune_adapt_25 | 441.576 | 777.833 | 328.33 | 479.332 |
| Qwen3-VL-4B | pixelprune_adapt_35 | 468.876 | 842.706 | 347.291 | 513.626 |
| Qwen3-VL-4B | pixelprune_adapt_50 | 513.22 | 955.087 | 386.15 | 577.108 |
| Qwen3-VL-4B | pixelprune_tau0 | 589.33 | 1140.48 | 445.594 | 679.87 |
| Qwen3-VL-4B | pixelprune_tau_25 | 440.683 | 775.665 | 327.975 | 478.608 |
| Qwen3-VL-4B | pixelprune_tau_35 | 470.178 | 841.705 | 348.036 | 513.993 |
| Qwen3-VL-4B | pixelprune_tau_50 | 514.492 | 956.559 | 388 | 579.057 |
| Qwen3-VL-4B | previt_grad_matched_25 | 291.148 | 435.682 | 203.066 | 281.539 |
| Qwen3-VL-4B | previt_grad_matched_35 | 362.711 | 573.793 | 243.084 | 354.815 |
| Qwen3-VL-4B | previt_grad_matched_50 | 489.862 | 779.562 | 307.708 | 467.215 |
| InternVL3-8B | clearexit_matched_25 | 367.641 | 540.442 | 365.09 | 424.281 |
| InternVL3-8B | clearexit_matched_35 | 431.444 | 574.804 | 428.485 | 479.343 |
| InternVL3-8B | clearexit_matched_50 | 580.101 | 747.604 | 575.837 | 632.067 |
| InternVL3-8B | full | 950.819 | 1280.36 | 952.25 | 1062.94 |
| InternVL3-8B | internvl_resize_25 | 275.887 | 429.106 | 273.662 | 326.284 |
| InternVL3-8B | internvl_resize_35 | 350.818 | 468.867 | 348.244 | 390.728 |
| InternVL3-8B | internvl_resize_50 | 522.948 | 666.761 | 518.096 | 566.291 |
| InternVL3-8B | internvl_resize_adapt_25 | 276.076 | 429.818 | 274.14 | 326.815 |
| InternVL3-8B | internvl_resize_adapt_35 | 350.798 | 470.354 | 348.47 | 391.38 |
| InternVL3-8B | internvl_resize_adapt_50 | 522.065 | 667.582 | 517.48 | 566.234 |
| InternVL3-8B | pixelprune_tile_adapt_25 | 555.409 | 769.885 | 550.555 | 623.955 |
| InternVL3-8B | pixelprune_tile_adapt_35 | 614.79 | 870.421 | 615.196 | 700.413 |
| InternVL3-8B | pixelprune_tile_adapt_50 | 713.479 | 956.976 | 714.803 | 796.796 |
| InternVL3-8B | pixelprune_tile_tau0 | 771.129 | 989.792 | 778.33 | 850.783 |
| InternVL3-8B | pixelprune_tile_tau_25 | 543.919 | 760.16 | 538.227 | 612.203 |
| InternVL3-8B | pixelprune_tile_tau_35 | 612.163 | 865.177 | 612.067 | 696.305 |
| InternVL3-8B | pixelprune_tile_tau_50 | 714.093 | 957.424 | 715.887 | 797.686 |
| InternVL3-8B | previt_grad_matched_25 | 301.995 | 457.709 | 298.972 | 352.485 |
| InternVL3-8B | previt_grad_matched_35 | 371.905 | 495.204 | 369.021 | 413.189 |
| InternVL3-8B | previt_grad_matched_50 | 537.434 | 688.775 | 532.619 | 583.351 |
| Qwen3-VL-8B | clearexit_L8_matched_25 | 682.038 | 1008.25 | 431.755 | 625.017 |
| Qwen3-VL-8B | clearexit_L8_matched_35 | 773.986 | 1201.96 | 485.753 | 726.477 |
| Qwen3-VL-8B | clearexit_L8_matched_50 | 940.284 | 1509.49 | 584.545 | 895.71 |
| Qwen3-VL-8B | full | 1139.98 | 2424.89 | 898.143 | 1352.4 |
| Qwen3-VL-8B | naive_resize_25 | 358.783 | 564.191 | 256.205 | 360.212 |
| Qwen3-VL-8B | naive_resize_35 | 489.04 | 789.555 | 335.598 | 488.617 |
| Qwen3-VL-8B | naive_resize_50 | 714.628 | 1178.58 | 469.359 | 708.591 |
| Qwen3-VL-8B | naive_resize_adapt_25 | 392.233 | 574.41 | 289.412 | 384.722 |
| Qwen3-VL-8B | naive_resize_adapt_35 | 509.717 | 800.36 | 355.717 | 505.109 |
| Qwen3-VL-8B | naive_resize_adapt_50 | 726.572 | 1192.42 | 480.366 | 719.961 |
| Qwen3-VL-8B | pixelprune_adapt_25 | 554.2 | 979.845 | 432.25 | 615.397 |
| Qwen3-VL-8B | pixelprune_adapt_35 | 597.748 | 1076.59 | 460.323 | 666.325 |
| Qwen3-VL-8B | pixelprune_adapt_50 | 668.061 | 1263.47 | 525.178 | 771.992 |
| Qwen3-VL-8B | pixelprune_tau0 | 850.267 | 1679.03 | 665.09 | 1005.62 |
| Qwen3-VL-8B | pixelprune_tau_25 | 525.568 | 960.165 | 401.632 | 589.542 |
| Qwen3-VL-8B | pixelprune_tau_35 | 577.045 | 1067.32 | 439.041 | 650.086 |
| Qwen3-VL-8B | pixelprune_tau_50 | 654.421 | 1261.87 | 511.722 | 763.27 |
| Qwen3-VL-8B | previt_grad_matched_25 | 418.962 | 615.471 | 302.982 | 407.484 |
| Qwen3-VL-8B | previt_grad_matched_35 | 529.847 | 829.53 | 365.543 | 521.343 |
| Qwen3-VL-8B | previt_grad_matched_50 | 738.97 | 1206.32 | 485.092 | 727.753 |

Weighted intervals in the JSON hold the estimated DocVQA prevalence fixed. Each stratum keeps its own pages, scores and clocks in the bootstrap.

### What changed between adaptive resize at 50% and 25%

| Model | Stratum | Scored n | Score50 | Score25 | Delta | Contribution to panel | Floor50 | Floor25 | Newly floor bound | K changed | Predictions changed | Score up | Score down | Score tied |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | all | 160 | 0.865072 | 0.890089 | 0.025016884157509155 | 0.025016884157509155 | 44 | 77 | 33 | 116 | 16 | 6 | 7 | 147 |
| Qwen3-VL-4B | DocVQA_highN | 48 | 0.922927 | 0.936872 | 0.013945169413919413 | 0.004183550824175824 | 0 | 0 | 0 | 48 | 5 | 1 | 3 | 44 |
| Qwen3-VL-4B | ChartQA | 24 | 0.833333 | 0.833333 | 0.0 | 0.0 | 21 | 24 | 3 | 3 | 1 | 0 | 0 | 24 |
| Qwen3-VL-4B | OCRBench | 32 | 0.84375 | 0.875 | 0.03125 | 0.00625 | 22 | 26 | 4 | 10 | 1 | 1 | 0 | 31 |
| Qwen3-VL-4B | TextVQA | 24 | 0.763889 | 0.833333 | 0.06944444444444445 | 0.010416666666666668 | 0 | 24 | 24 | 24 | 4 | 3 | 1 | 20 |
| Qwen3-VL-4B | DocVQA_other | 32 | 0.899306 | 0.920139 | 0.020833333333333336 | 0.0041666666666666675 | 1 | 3 | 2 | 31 | 5 | 1 | 3 | 28 |
| InternVL3-8B | all | 160 | 0.859932 | 0.760443 | -0.09948867536613998 | -0.09948867536613998 | 10 | 75 | 65 | 143 | 47 | 6 | 27 | 127 |
| InternVL3-8B | DocVQA_highN | 48 | 0.873383 | 0.723996 | -0.14938685439506977 | -0.04481605631852093 | 0 | 12 | 12 | 46 | 18 | 2 | 13 | 33 |
| InternVL3-8B | ChartQA | 24 | 0.833333 | 0.666667 | -0.16666666666666666 | -0.025 | 2 | 24 | 22 | 22 | 8 | 0 | 4 | 20 |
| InternVL3-8B | OCRBench | 32 | 0.8125 | 0.78125 | -0.03125 | -0.00625 | 5 | 20 | 15 | 25 | 7 | 1 | 2 | 29 |
| InternVL3-8B | TextVQA | 24 | 0.861111 | 0.819444 | -0.041666666666666664 | -0.00625 | 2 | 14 | 12 | 20 | 4 | 1 | 2 | 21 |
| InternVL3-8B | DocVQA_other | 32 | 0.90625 | 0.820387 | -0.08586309523809524 | -0.017172619047619048 | 1 | 5 | 4 | 30 | 10 | 2 | 6 | 24 |
| Qwen3-VL-8B | all | 160 | 0.892596 | 0.896032 | 0.0034356623081824257 | 0.0034356623081824257 | 44 | 77 | 33 | 116 | 20 | 5 | 5 | 150 |
| Qwen3-VL-8B | DocVQA_highN | 48 | 0.982033 | 0.969384 | -0.012649099495601066 | -0.0037947298486803198 | 0 | 0 | 0 | 48 | 6 | 2 | 2 | 44 |
| Qwen3-VL-8B | ChartQA | 24 | 0.75 | 0.75 | 0.0 | 0.0 | 21 | 24 | 3 | 3 | 1 | 0 | 0 | 24 |
| Qwen3-VL-8B | OCRBench | 32 | 0.90625 | 0.9375 | 0.03125 | 0.00625 | 22 | 26 | 4 | 10 | 3 | 1 | 0 | 31 |
| Qwen3-VL-8B | TextVQA | 24 | 0.833333 | 0.861111 | 0.02777777777777778 | 0.0041666666666666675 | 0 | 24 | 24 | 24 | 7 | 2 | 1 | 21 |
| Qwen3-VL-8B | DocVQA_other | 32 | 0.896181 | 0.880249 | -0.015931372549019607 | -0.0031862745098039215 | 1 | 3 | 2 | 31 | 3 | 0 | 2 | 30 |

### What changed between adaptive resize at 50% and 25% requested and realized movement

| Model | Stratum | Scored n | Request changed | K changed | Left floor | Score changed at same K | E2e delta ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | all | 160 | 116 | 116 | 0 | 0 | -402.246 |
| Qwen3-VL-4B | DocVQA_highN | 48 | 48 | 48 | 0 | 0 | -1083.52 |
| Qwen3-VL-4B | ChartQA | 24 | 3 | 3 | 0 | 0 | -3.23239 |
| Qwen3-VL-4B | OCRBench | 32 | 10 | 10 | 0 | 0 | -55.3243 |
| Qwen3-VL-4B | TextVQA | 24 | 24 | 24 | 0 | 0 | -21.9214 |
| Qwen3-VL-4B | DocVQA_other | 32 | 31 | 31 | 0 | 0 | -311.754 |
| InternVL3-8B | all | 160 | 157 | 143 | 0 | 0 | -244.716 |
| InternVL3-8B | DocVQA_highN | 48 | 48 | 46 | 0 | 0 | -256.506 |
| InternVL3-8B | ChartQA | 24 | 23 | 22 | 0 | 0 | -294.796 |
| InternVL3-8B | OCRBench | 32 | 30 | 25 | 0 | 0 | -203.955 |
| InternVL3-8B | TextVQA | 24 | 24 | 20 | 0 | 0 | -236.846 |
| InternVL3-8B | DocVQA_other | 32 | 32 | 30 | 0 | 0 | -236.134 |
| Qwen3-VL-8B | all | 160 | 116 | 116 | 0 | 0 | -622.01 |
| Qwen3-VL-8B | DocVQA_highN | 48 | 48 | 48 | 0 | 0 | -1632.74 |
| Qwen3-VL-8B | ChartQA | 24 | 3 | 3 | 0 | 0 | -7.69864 |
| Qwen3-VL-8B | OCRBench | 32 | 10 | 10 | 0 | 0 | -87.2156 |
| Qwen3-VL-8B | TextVQA | 24 | 24 | 24 | 0 | 0 | -50.8846 |
| Qwen3-VL-8B | DocVQA_other | 32 | 31 | 31 | 0 | 0 | -529.778 |

### Score changes by realized K and floor transition

| Model | Floor50 | Floor25 | K changed | Scored n | Score up | Score down | Net score sum | Score delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| InternVL3-8B | False | False | False | 7 | 0 | 0 | 0 | 0 |
| InternVL3-8B | False | False | True | 78 | 5 | 9 | -1.75235 | -0.0224661 |
| InternVL3-8B | False | True | True | 65 | 1 | 18 | -14.1658 | -0.217936 |
| InternVL3-8B | True | True | False | 10 | 0 | 0 | 0 | 0 |
| Qwen3-VL-4B | False | False | True | 83 | 2 | 6 | 1.33603 | 0.0160968 |
| Qwen3-VL-4B | False | True | True | 33 | 4 | 1 | 2.66667 | 0.0808081 |
| Qwen3-VL-4B | True | True | False | 44 | 0 | 0 | 0 | 0 |
| Qwen3-VL-8B | False | False | True | 83 | 2 | 4 | -1.11696 | -0.0134574 |
| Qwen3-VL-8B | False | True | True | 33 | 3 | 1 | 1.66667 | 0.0505051 |
| Qwen3-VL-8B | True | True | False | 44 | 0 | 0 | 0 | 0 |

Qwen3-VL-4B changes K on 116/160 prompts. Floor binding increases from 44 to 77. The contributions to its +2.502 pp panel change are DocVQA_highN +0.418, DocVQA_other +0.417, OCRBench +0.625, ChartQA +0.000, TextVQA +1.042 pp. All 24 newly floor-bound TextVQA prompts changed K.

Qwen3-VL-8B changes K on 116/160 prompts. Floor binding increases from 44 to 77. The contributions to its +0.344 pp panel change are DocVQA_highN -0.379, DocVQA_other -0.319, OCRBench +0.625, ChartQA +0.000, TextVQA +0.417 pp. All 24 newly floor-bound TextVQA prompts changed K.

### Paired 25% minus 50% resize changes

Holm adjustment uses the **Resize budget movement** family.

| Model | Stratum | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | all | 25% − 50% | 160 | 0.02501688415750916 [-0.004323474702380947, 0.05806538318452375] | 0.11298870112988701 | 1.0 | — | -402.24593855618025 [-488.74283065408923, -324.4034153228301] | 9.999000099990002e-05 | 0.0017998200179982003 |
| Qwen3-VL-4B | DocVQA_highN | 25% − 50% | 48 | 0.013945169413919413 [-0.013521634615384616, 0.061197916666666664] | 0.6167383261673832 | 1.0 | — | -1083.5238427497984 [-1370.7262033346049, -829.7756878587265] | 9.999000099990002e-05 | 0.0017998200179982003 |
| Qwen3-VL-4B | ChartQA | 25% − 50% | 24 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | -3.2323898334425394 [-10.252216304643486, 0.611941861347986] | 0.44915508449155084 | 0.44915508449155084 |
| Qwen3-VL-4B | OCRBench | 25% − 50% | 32 | 0.03125 [0.0, 0.09375] | 1.0 | 1.0 | 1 / 0 | -55.324346093712506 [-105.43772990787446, -15.864606795232222] | 0.015898410158984102 | 0.06359364063593641 |
| Qwen3-VL-4B | TextVQA | 25% − 50% | 24 | 0.06944444444444445 [-0.08333333333333333, 0.22222222222222224] | 0.42655734426557346 | 1.0 | — | -21.92138104184475 [-30.51919089922895, -14.68348250621053] | 9.999000099990002e-05 | 0.0017998200179982003 |
| Qwen3-VL-4B | DocVQA_other | 25% − 50% | 32 | 0.020833333333333336 [-0.02083333333333333, 0.090625] | 0.621037896210379 | 1.0 | — | -311.75425440602567 [-343.6732658045265, -273.37739201466394] | 9.999000099990002e-05 | 0.0017998200179982003 |
| InternVL3-8B | all | 25% − 50% | 160 | -0.09948867536613998 [-0.15414359929303212, -0.04603741511927658] | 0.0005999400059994001 | 0.010798920107989201 | — | -244.7157923374334 [-264.85017054237886, -224.01312835943315] | 9.999000099990002e-05 | 0.0017998200179982003 |
| InternVL3-8B | DocVQA_highN | 25% − 50% | 48 | -0.14938685439506977 [-0.24851214020948287, -0.05758951979400354] | 0.0028997100289971 | 0.049295070492950704 | — | -256.5062189166459 [-286.7070904159495, -224.8800488236924] | 9.999000099990002e-05 | 0.0017998200179982003 |
| InternVL3-8B | ChartQA | 25% − 50% | 24 | -0.16666666666666666 [-0.3333333333333333, -0.041666666666666664] | 0.125 | 1.0 | 0 / 4 | -294.7963097914605 [-341.2618485793776, -242.65954540821897] | 9.999000099990002e-05 | 0.0017998200179982003 |
| InternVL3-8B | OCRBench | 25% − 50% | 32 | -0.03125 [-0.125, 0.0625] | 1.0 | 1.0 | 1 / 2 | -203.9545659997657 [-266.3649103747787, -144.39966661299198] | 9.999000099990002e-05 | 0.0017998200179982003 |
| InternVL3-8B | TextVQA | 25% − 50% | 24 | -0.041666666666666664 [-0.16666666666666666, 0.08333333333333333] | 0.7639236076392361 | 1.0 | — | -236.84567612508545 [-288.3124233876022, -183.60335792808087] | 9.999000099990002e-05 | 0.0017998200179982003 |
| InternVL3-8B | DocVQA_other | 25% − 50% | 32 | -0.08586309523809524 [-0.22648809523809524, 0.046875] | 0.22287771222877711 | 1.0 | — | -236.1335778750231 [-276.31281645025325, -198.0298163007959] | 9.999000099990002e-05 | 0.0017998200179982003 |
| Qwen3-VL-8B | all | 25% − 50% | 160 | 0.0034356623081824257 [-0.02277957968042986, 0.030709673151231135] | 0.7949205079492051 | 1.0 | — | -622.0095858813352 [-745.4023110681482, -511.1228059566494] | 9.999000099990002e-05 | 0.0017998200179982003 |
| Qwen3-VL-8B | DocVQA_highN | 25% − 50% | 48 | -0.012649099495601066 [-0.0625, 0.022778724085720944] | 0.5973402659734026 | 1.0 | — | -1632.744637791537 [-2039.6183747343825, -1272.9785829105472] | 9.999000099990002e-05 | 0.0017998200179982003 |
| Qwen3-VL-8B | ChartQA | 25% − 50% | 24 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | -7.698641583904949 [-20.557839212411483, 0.07073028154422832] | 0.11288871112888711 | 0.22577742225777422 |
| Qwen3-VL-8B | OCRBench | 25% − 50% | 32 | 0.03125 [0.0, 0.09375] | 1.0 | 1.0 | 1 / 0 | -87.21558621903114 [-166.81025262006415, -23.797415283462453] | 0.016998300169983 | 0.06359364063593641 |
| Qwen3-VL-8B | TextVQA | 25% − 50% | 24 | 0.02777777777777778 [-0.09722222222222221, 0.1527777777777778] | 0.7617238276172382 | 1.0 | — | -50.88462599974264 [-65.31345217766025, -37.900167052187804] | 9.999000099990002e-05 | 0.0017998200179982003 |
| Qwen3-VL-8B | DocVQA_other | 25% − 50% | 32 | -0.015931372549019607 [-0.04227941176470588, 0.0] | 0.23357664233576642 | 1.0 | — | -529.7779358126036 [-583.5398894800761, -464.591716515254] | 9.999000099990002e-05 | 0.0017998200179982003 |

Density is the saved mean luminance range in 8×8 blocks of a 128×128 grayscale thumbnail. Each stratum uses its own median. Values equal to the median enter the sparse group. The interaction subtracts the sparse ClearExit-minus-resize difference from the dense difference, resampling pages separately within each group. The pooled interaction uses the frozen stratum frequencies.

### ClearExit minus resize in sparse and dense pages

| Model | Budget % | Stratum | Median density | Ties at median | Band | Scored n | Score delta | Score ci95 | E2e delta ms | E2e ci95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.00260417 | [-0.125, 0.12239583333333333] | 354.884 | [246.5033668998283, 524.9914376199342] |
| Qwen3-VL-4B | 50 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | 0 | [0.0, 0.0] | 870.628 | [564.1634565546894, 1192.5243187639533] |
| Qwen3-VL-4B | 50 | ChartQA | 0.185363 | 0 | dense | 12 | 0 | [0.0, 0.0] | 12.7411 | [6.693059466687146, 18.798818296232863] |
| Qwen3-VL-4B | 50 | ChartQA | 0.185363 | 0 | sparse | 12 | -0.0833333 | [-0.25, 0.0] | 19.0805 | [16.9789443079632, 21.114630211758367] |
| Qwen3-VL-4B | 50 | OCRBench | 0.237868 | 0 | dense | 16 | 0 | [0.0, 0.0] | 10.3763 | [3.2193522191164448, 19.547667601618453] |
| Qwen3-VL-4B | 50 | OCRBench | 0.237868 | 0 | sparse | 16 | 0.125 | [0.0, 0.3125] | 39.444 | [9.31181108760768, 78.03608983161183] |
| Qwen3-VL-4B | 50 | TextVQA | 0.289905 | 0 | dense | 12 | 0.0555556 | [-0.19444444444444442, 0.3055555555555556] | 19.689 | [17.404992225031418, 22.234776051160072] |
| Qwen3-VL-4B | 50 | TextVQA | 0.289905 | 0 | sparse | 12 | 0.194444 | [0.0, 0.3888888888888889] | 19.9161 | [16.415976298873147, 23.79119294749709] |
| Qwen3-VL-4B | 50 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.0625 | [-0.1875, 0.0] | 128.182 | [106.42948852524796, 146.6195894112829] |
| Qwen3-VL-4B | 50 | DocVQA_other | 0.222059 | 0 | sparse | 16 | -0.0208333 | [-0.062499999999999986, 0.0] | 138.041 | [117.50645128895485, 152.2551803049481] |
| Qwen3-VL-4B | 35 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.0510118 | [-0.13601736427823383, 0.0] | 444.946 | [310.5517447581576, 651.2458024860648] |
| Qwen3-VL-4B | 35 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.00373075 | [-0.06471424932065217, 0.06775362318840579] | 1055.77 | [686.9844423895217, 1442.8766057032333] |
| Qwen3-VL-4B | 35 | ChartQA | 0.185363 | 0 | dense | 12 | 0 | [0.0, 0.0] | 13.4617 | [7.525972808540852, 19.762231174907658] |
| Qwen3-VL-4B | 35 | ChartQA | 0.185363 | 0 | sparse | 12 | -0.0833333 | [-0.25, 0.0] | 19.3496 | [17.669310287652706, 20.956335730555036] |
| Qwen3-VL-4B | 35 | OCRBench | 0.237868 | 0 | dense | 16 | -0.0625 | [-0.1875, 0.0] | 11.3084 | [1.5328201894661222, 23.799139798515498] |
| Qwen3-VL-4B | 35 | OCRBench | 0.237868 | 0 | sparse | 16 | 0.0625 | [0.0, 0.1875] | 49.8457 | [10.06228704533072, 100.27199530808275] |
| Qwen3-VL-4B | 35 | TextVQA | 0.289905 | 0 | dense | 12 | -0.0833333 | [-0.3333333333333333, 0.16666666666666666] | 22.3457 | [19.02329106238767, 25.916225031265107] |
| Qwen3-VL-4B | 35 | TextVQA | 0.289905 | 0 | sparse | 12 | 0.0277778 | [-0.19444444444444442, 0.22222222222222224] | 22.0302 | [19.207675820261255, 25.750192564066765] |
| Qwen3-VL-4B | 35 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.125 | [-0.3125, 0.0] | 167.934 | [138.4231557847528, 192.69453690513103] |
| Qwen3-VL-4B | 35 | DocVQA_other | 0.222059 | 0 | sparse | 16 | -0.0416667 | [-0.125, 0.0] | 174.577 | [147.1804906221564, 193.40072235820998] |
| Qwen3-VL-4B | 25 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.00642569 | [-0.11924117982711731, 0.11857430763680764] | 500.751 | [352.7825686848483, 727.5954640261467] |
| Qwen3-VL-4B | 25 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.137983 | [-0.28804347826086957, -0.013888888888888886] | 1170.57 | [766.5477597558549, 1596.0203658009077] |
| Qwen3-VL-4B | 25 | ChartQA | 0.185363 | 0 | dense | 12 | 0 | [0.0, 0.0] | 13.9333 | [7.064225367107231, 21.382897393548696] |
| Qwen3-VL-4B | 25 | ChartQA | 0.185363 | 0 | sparse | 12 | -0.0833333 | [-0.25, 0.0] | 18.271 | [16.252828912515344, 20.32943121262178] |
| Qwen3-VL-4B | 25 | OCRBench | 0.237868 | 0 | dense | 16 | -0.0625 | [-0.1875, 0.0] | 14.0975 | [3.560252660700769, 27.87828097988978] |
| Qwen3-VL-4B | 25 | OCRBench | 0.237868 | 0 | sparse | 16 | 0 | [-0.1875, 0.1875] | 57.6816 | [12.522026538889008, 114.67721267374307] |
| Qwen3-VL-4B | 25 | TextVQA | 0.289905 | 0 | dense | 12 | -0.0833333 | [-0.4166666666666667, 0.25] | 23.8757 | [19.655429364346823, 28.203737974303063] |
| Qwen3-VL-4B | 25 | TextVQA | 0.289905 | 0 | sparse | 12 | -0.0555556 | [-0.2777777777777778, 0.13888888888888892] | 23.4507 | [19.9060709043124, 27.50132456057675] |
| Qwen3-VL-4B | 25 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.152312 | [-0.39285714285714285, 0.08406593406593407] | 192.475 | [158.16276065103807, 221.44974356848763] |
| Qwen3-VL-4B | 25 | DocVQA_other | 0.222059 | 0 | sparse | 16 | -0.0770833 | [-0.21666666666666667, 0.0] | 201.601 | [170.8371827220418, 222.80480424231683] |
| InternVL3-8B | 50 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.041747 | [-0.1895743591437632, 0.09955661263800798] | 72.8653 | [62.89201969397785, 82.10772768723777] |
| InternVL3-8B | 50 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.0416667 | [-0.20833333333333334, 0.08333333333333333] | 82.6475 | [76.2622003143349, 87.66689879403013] |
| InternVL3-8B | 50 | ChartQA | 0.185363 | 0 | dense | 12 | 0 | [0.0, 0.0] | 36.785 | [25.968744045943975, 47.59905793811564] |
| InternVL3-8B | 50 | ChartQA | 0.185363 | 0 | sparse | 12 | -0.0833333 | [-0.25, 0.0] | 41.8495 | [32.542009133332314, 51.37767267689999] |
| InternVL3-8B | 50 | OCRBench | 0.237868 | 0 | dense | 16 | 0 | [0.0, 0.0] | 61.9849 | [44.377800412820534, 78.74545509750135] |
| InternVL3-8B | 50 | OCRBench | 0.237868 | 0 | sparse | 16 | 0 | [-0.1875, 0.1875] | 50.464 | [37.035383418657375, 63.841788870081466] |
| InternVL3-8B | 50 | TextVQA | 0.289905 | 0 | dense | 12 | -0.0833333 | [-0.25, 0.0] | 56.7837 | [40.924057702102346, 73.05621436270636] |
| InternVL3-8B | 50 | TextVQA | 0.289905 | 0 | sparse | 12 | -0.0833333 | [-0.25, 0.0] | 58.9416 | [41.90338620331886, 75.92082562455289] |
| InternVL3-8B | 50 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.0286458 | [-0.07812499999999999, 0.0] | 80.6128 | [74.5714885699698, 86.0207214139848] |
| InternVL3-8B | 50 | DocVQA_other | 0.222059 | 0 | sparse | 16 | 0.09375 | [0.0, 0.25] | 79.8262 | [73.29484953561405, 85.42657269957772] |
| InternVL3-8B | 35 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.122792 | [-0.3061362168193563, 0.058712121212121215] | 106.065 | [93.22801167089854, 120.3790796382691] |
| InternVL3-8B | 35 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.0660518 | [-0.2563047290759555, 0.125] | 111.765 | [102.74625192411122, 119.99442778054004] |
| InternVL3-8B | 35 | ChartQA | 0.185363 | 0 | dense | 12 | -0.0833333 | [-0.25, 0.0] | 63.2946 | [50.01320910801421, 74.47178484485069] |
| InternVL3-8B | 35 | ChartQA | 0.185363 | 0 | sparse | 12 | -0.0833333 | [-0.25, 0.0] | 72.4971 | [66.84840281855031, 77.18791785622822] |
| InternVL3-8B | 35 | OCRBench | 0.237868 | 0 | dense | 16 | -0.0625 | [-0.1875, 0.0] | 69.7067 | [55.09863350017383, 83.0075136546867] |
| InternVL3-8B | 35 | OCRBench | 0.237868 | 0 | sparse | 16 | -0.125 | [-0.3125, 0.0] | 66.1306 | [50.10506864383615, 81.75653148217349] |
| InternVL3-8B | 35 | TextVQA | 0.289905 | 0 | dense | 12 | -0.166667 | [-0.4166666666666667, 0.0] | 76.7508 | [62.96310240593357, 90.23644205237814] |
| InternVL3-8B | 35 | TextVQA | 0.289905 | 0 | sparse | 12 | -0.194444 | [-0.5, 0.1111111111111111] | 82.8456 | [70.41219086501845, 94.52911292481001] |
| InternVL3-8B | 35 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.129836 | [-0.28125, -0.023065476190476192] | 99.3327 | [88.25799448767384, 108.99070593626448] |
| InternVL3-8B | 35 | DocVQA_other | 0.222059 | 0 | sparse | 16 | 0.0125 | [-0.21875, 0.25] | 108.791 | [96.50806446888396, 119.28426835903564] |
| InternVL3-8B | 25 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.0796717 | [-0.2796717171717172, 0.11666666666666665] | 110.576 | [104.2369792863667, 116.74965729107687] |
| InternVL3-8B | 25 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.127254 | [-0.3273310810810811, 0.078210075570617] | 119.382 | [113.23207851332502, 125.9940156706648] |
| InternVL3-8B | 25 | ChartQA | 0.185363 | 0 | dense | 12 | -0.166667 | [-0.4166666666666667, 0.0] | 73.2017 | [55.07057899580635, 90.89202540583301] |
| InternVL3-8B | 25 | ChartQA | 0.185363 | 0 | sparse | 12 | -0.0833333 | [-0.25, 0.0] | 81.4935 | [78.76680214452183, 84.44882402933445] |
| InternVL3-8B | 25 | OCRBench | 0.237868 | 0 | dense | 16 | -0.25 | [-0.5, -0.0625] | 88.074 | [66.01200369394178, 109.89542396245041] |
| InternVL3-8B | 25 | OCRBench | 0.237868 | 0 | sparse | 16 | -0.0625 | [-0.25, 0.125] | 79.0145 | [59.708194176110396, 99.08113382274166] |
| InternVL3-8B | 25 | TextVQA | 0.289905 | 0 | dense | 12 | -0.305556 | [-0.5555555555555556, -0.08333333333333333] | 89.8419 | [74.18303300759892, 104.41376489540062] |
| InternVL3-8B | 25 | TextVQA | 0.289905 | 0 | sparse | 12 | -0.111111 | [-0.3888888888888889, 0.16666666666666666] | 94.7255 | [79.44675658779563, 107.78889280774895] |
| InternVL3-8B | 25 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.046503 | [-0.22659040178571427, 0.1454706101190475] | 103.014 | [96.5828083098188, 108.17051590461801] |
| InternVL3-8B | 25 | DocVQA_other | 0.222059 | 0 | sparse | 16 | -0.0470238 | [-0.30357142857142855, 0.2125744047619037] | 117.476 | [109.09092156784936, 125.97359600027573] |
| Qwen3-VL-8B | 50 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.0416667 | [-0.125, 0.0] | 635.206 | [442.09537403451503, 932.5263272427776] |
| Qwen3-VL-8B | 50 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.0147406 | [-0.07286753144654089, 0.026041666666666668] | 1549.22 | [998.4631440030947, 2140.0909408977686] |
| Qwen3-VL-8B | 50 | ChartQA | 0.185363 | 0 | dense | 12 | 0 | [0.0, 0.0] | 17.8384 | [9.881510124830585, 26.67253702868491] |
| Qwen3-VL-8B | 50 | ChartQA | 0.185363 | 0 | sparse | 12 | 0.166667 | [0.0, 0.4166666666666667] | 24.6683 | [21.01334773333292, 28.02173169651496] |
| Qwen3-VL-8B | 50 | OCRBench | 0.237868 | 0 | dense | 16 | 0 | [0.0, 0.0] | 18.4999 | [4.855820192256033, 35.54496449093558] |
| Qwen3-VL-8B | 50 | OCRBench | 0.237868 | 0 | sparse | 16 | 0.0625 | [0.0, 0.1875] | 72.3121 | [15.204178377265977, 142.84641449239925] |
| Qwen3-VL-8B | 50 | TextVQA | 0.289905 | 0 | dense | 12 | 0 | [0.0, 0.0] | 32.5053 | [28.863376109378198, 36.75447149255433] |
| Qwen3-VL-8B | 50 | TextVQA | 0.289905 | 0 | sparse | 12 | 0.194444 | [-0.027777777777777776, 0.4444444444444445] | 33.4871 | [28.76439438903541, 38.22619676318482] |
| Qwen3-VL-8B | 50 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.015625 | [-0.046875, 0.0] | 239.673 | [193.2675427409265, 279.4143450487752] |
| Qwen3-VL-8B | 50 | DocVQA_other | 0.222059 | 0 | sparse | 16 | 0 | [0.0, 0.0] | 259.641 | [217.80247901540974, 288.38803861656004] |
| Qwen3-VL-8B | 35 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.0541958 | [-0.15005827505827507, 0.0] | 814.589 | [574.2259168563313, 1178.399244520593] |
| Qwen3-VL-8B | 35 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.0270415 | [-0.07999224699091133, 0.005208333333333333] | 1888.51 | [1234.3210855197203, 2575.499579199922] |
| Qwen3-VL-8B | 35 | ChartQA | 0.185363 | 0 | dense | 12 | 0 | [0.0, 0.0] | 20.1474 | [9.902934672966996, 30.975183472469322] |
| Qwen3-VL-8B | 35 | ChartQA | 0.185363 | 0 | sparse | 12 | 0.166667 | [0.0, 0.4166666666666667] | 26.1423 | [23.463965393644532, 28.703177116888885] |
| Qwen3-VL-8B | 35 | OCRBench | 0.237868 | 0 | dense | 16 | -0.0625 | [-0.1875, 0.0] | 21.1634 | [3.8001177290084343, 43.51667726459991] |
| Qwen3-VL-8B | 35 | OCRBench | 0.237868 | 0 | sparse | 16 | 0 | [0.0, 0.0] | 90.3358 | [16.39574339369574, 182.19188042328935] |
| Qwen3-VL-8B | 35 | TextVQA | 0.289905 | 0 | dense | 12 | -0.0277778 | [-0.25, 0.2222222222222222] | 37.683 | [32.72824220022509, 43.6539096906093] |
| Qwen3-VL-8B | 35 | TextVQA | 0.289905 | 0 | sparse | 12 | 0.138889 | [0.0, 0.3333333333333333] | 41.6295 | [36.53701512724865, 46.72336805549927] |
| Qwen3-VL-8B | 35 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.015625 | [-0.046875, 0.0] | 310.165 | [251.58221972414765, 359.91227467118847] |
| Qwen3-VL-8B | 35 | DocVQA_other | 0.222059 | 0 | sparse | 16 | 0.0208333 | [0.0, 0.062499999999999986] | 327.817 | [273.84918481914156, 367.1019044571608] |
| Qwen3-VL-8B | 25 | DocVQA_highN | 0.192846 | 0 | dense | 24 | -0.111835 | [-0.24027777777777778, -0.009056915306915306] | 884.52 | [632.0717780763687, 1271.4282881547167] |
| Qwen3-VL-8B | 25 | DocVQA_highN | 0.192846 | 0 | sparse | 24 | -0.0667463 | [-0.1663966049382716, 0.0026041666666666665] | 2070.31 | [1359.229735536358, 2816.270824194339] |
| Qwen3-VL-8B | 25 | ChartQA | 0.185363 | 0 | dense | 12 | 0 | [0.0, 0.0] | 22.4194 | [12.177995307865785, 34.04159593137213] |
| Qwen3-VL-8B | 25 | ChartQA | 0.185363 | 0 | sparse | 12 | 0.166667 | [0.0, 0.4166666666666667] | 43.2732 | [22.59379909861915, 80.03372395284411] |
| Qwen3-VL-8B | 25 | OCRBench | 0.237868 | 0 | dense | 16 | -0.0625 | [-0.1875, 0.0] | 21.7417 | [3.6985534200709935, 45.75826757040884] |
| Qwen3-VL-8B | 25 | OCRBench | 0.237868 | 0 | sparse | 16 | -0.125 | [-0.3125, 0.0] | 100.047 | [16.696409022824817, 202.9956604049545] |
| Qwen3-VL-8B | 25 | TextVQA | 0.289905 | 0 | dense | 12 | 0 | [-0.25, 0.25] | 41.8877 | [35.30336054711445, 49.20709697097815] |
| Qwen3-VL-8B | 25 | TextVQA | 0.289905 | 0 | sparse | 12 | 0.0555556 | [0.0, 0.16666666666666666] | 41.6999 | [35.20789362350267, 49.959200245806784] |
| Qwen3-VL-8B | 25 | DocVQA_other | 0.222059 | 0 | dense | 16 | -0.113971 | [-0.3639705882352941, 0.125] | 334.473 | [273.6077390871145, 385.8349340357307] |
| Qwen3-VL-8B | 25 | DocVQA_other | 0.222059 | 0 | sparse | 16 | 0.0833333 | [0.0, 0.22916666666666666] | 351.714 | [293.75515392022464, 392.61072778590744] |

### Density effect modification

Holm adjustment uses the **Matrix density interactions** family.

| Model | Budget % | Stratum | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | DocVQA_highN | Dense − sparse | 48 | -0.0026041666666666665 [-0.125, 0.12239583333333333] | 0.889011098890111 | 1.0 | -515.7434376251709 [-871.1330401500845, -171.73269381993362] | 0.0038996100389961006 | 0.18718128187181282 |
| Qwen3-VL-4B | 50 | ChartQA | Dense − sparse | 24 | 0.08333333333333333 [0.0, 0.25] | 0.6138386161383862 | 1.0 | -6.3393703329287145 [-12.636197066404975, 0.17301008123619227] | 0.05269473052694731 | 1.0 |
| Qwen3-VL-4B | 50 | OCRBench | Dense − sparse | 32 | -0.125 [-0.3125, 0.0] | 0.24927507249275072 | 1.0 | -29.067696312353064 [-68.55111292615561, 2.3768096721994425] | 0.1044895510448955 | 1.0 |
| Qwen3-VL-4B | 50 | TextVQA | Dense − sparse | 24 | -0.1388888888888889 [-0.44444444444444453, 0.16666666666666669] | 0.44145585441455854 | 1.0 | -0.22716116639761097 [-4.764603501301203, 4.092792691936134] | 0.9236076392360764 | 1.0 |
| Qwen3-VL-4B | 50 | DocVQA_other | Dense − sparse | 32 | -0.04166666666666667 [-0.1875, 0.04166666666666666] | 0.6318368163183682 | 1.0 | -9.85937775004686 [-36.488400740650206, 18.00809140965214] | 0.47405259474052597 | 1.0 |
| Qwen3-VL-4B | 50 | panel-weighted | Dense − sparse | 160 | -0.04244791666666667 [-0.11822916666666666, 0.03255208333333333] | 0.27107289271072893 | 1.0 | -163.49342582493023 [-270.32027548142736, -58.991583423320435] | 0.0025997400259974 | 0.1377862213778622 |
| Qwen3-VL-4B | 35 | DocVQA_highN | Dense − sparse | 48 | -0.047281038330630715 [-0.15356123882533526, 0.04170612373737374] | 0.3398660133986601 | 1.0 | -610.8229292087419 [-1040.5575576137967, -198.76123802354874] | 0.0044995500449955 | 0.206979302069793 |
| Qwen3-VL-4B | 35 | ChartQA | Dense − sparse | 24 | 0.08333333333333333 [0.0, 0.25] | 0.6138386161383862 | 1.0 | -5.887978666426838 [-11.963935689086233, 0.792343353583641] | 0.0690930906909309 | 1.0 |
| Qwen3-VL-4B | 35 | OCRBench | Dense − sparse | 32 | -0.125 [-0.3125, 0.0] | 0.26587341265873415 | 1.0 | -38.537219750026 [-89.93394999074127, 2.932205604540172] | 0.10238976102389762 | 1.0 |
| Qwen3-VL-4B | 35 | TextVQA | Dense − sparse | 24 | -0.11111111111111112 [-0.4722222222222222, 0.25] | 0.5872412758724127 | 1.0 | 0.31551833361239545 [-4.613952801851913, 4.994771112613229] | 0.8952104789521048 | 1.0 |
| Qwen3-VL-4B | 35 | DocVQA_other | Dense − sparse | 32 | -0.08333333333333333 [-0.2708333333333333, 0.08333333333333334] | 0.39366063393660633 | 1.0 | -6.643240312428134 [-42.49753844025577, 30.440966743748277] | 0.7186281371862814 | 1.0 |
| Qwen3-VL-4B | 35 | panel-weighted | Dense − sparse | 160 | -0.060017644832522546 [-0.14146428752407014, 0.021481287055335967] | 0.1531846815318468 | 1.0 | -193.11883982503556 [-321.8397239146879, -67.8006604776684] | 0.0026997300269973002 | 0.14038596140385962 |
| Qwen3-VL-4B | 25 | DocVQA_highN | Dense − sparse | 48 | 0.13155739942424727 [-0.03386001585220335, 0.31346228820243766] | 0.14258574142585742 | 1.0 | -669.8187309578241 [-1141.3315608327034, -215.9726848871867] | 0.004899510048995101 | 0.21557844215578442 |
| Qwen3-VL-4B | 25 | ChartQA | Dense − sparse | 24 | 0.08333333333333333 [0.0, 0.25] | 0.6138386161383862 | 1.0 | -4.337672499711212 [-11.500964010033007, 3.2984605462691743] | 0.25937406259374063 | 1.0 |
| Qwen3-VL-4B | 25 | OCRBench | Dense − sparse | 32 | -0.0625 [-0.25, 0.125] | 0.7606239376062394 | 1.0 | -43.584044187696236 [-101.45436992409172, 3.2450031717246186] | 0.10028997100289971 | 1.0 |
| Qwen3-VL-4B | 25 | TextVQA | Dense − sparse | 24 | -0.027777777777777783 [-0.4444444444444444, 0.3888888888888889] | 0.9493050694930507 | 1.0 | 0.4250276660968666 [-5.372794323087268, 5.951916286566452] | 0.8809119088091191 | 1.0 |
| Qwen3-VL-4B | 25 | DocVQA_other | Dense − sparse | 32 | -0.07522893772893774 [-0.33557864010989014, 0.19024896978021974] | 0.575042495750425 | 1.0 | -9.126059375319073 [-50.47009658680395, 33.076841065106066] | 0.6667333266673333 | 1.0 |
| Qwen3-VL-4B | 25 | panel-weighted | Dense − sparse | 160 | 0.020254765614819963 [-0.08532546065800142, 0.1294660855448899] | 0.7153284671532847 | 1.0 | -212.07453672499244 [-353.38548048211294, -74.06255525743038] | 0.0029997000299970002 | 0.14998500149985 |
| InternVL3-8B | 50 | DocVQA_highN | Dense − sparse | 48 | -8.038231148695812e-05 [-0.20303068842494712, 0.20478072879962417] | 0.9965003499650035 | 1.0 | -9.782257291514412 [-21.144494723910153, 1.418089366671889] | 0.0928907109289071 | 1.0 |
| InternVL3-8B | 50 | ChartQA | Dense − sparse | 24 | 0.08333333333333333 [0.0, 0.25] | 0.6123387661233877 | 1.0 | -5.064499999662075 [-19.312777989015707, 9.293415408421875] | 0.5007499250074993 | 1.0 |
| InternVL3-8B | 50 | OCRBench | Dense − sparse | 32 | 0.0 [-0.1875, 0.1875] | 1.0 | 1.0 | 11.520843938342296 [-10.75718324764523, 33.28031844014276] | 0.30786921307869214 | 1.0 |
| InternVL3-8B | 50 | TextVQA | Dense − sparse | 24 | 0.0 [-0.25, 0.25] | 1.0 | 1.0 | -2.1579274997141766 [-25.315937656212864, 21.312258600005396] | 0.8609139086091391 | 1.0 |
| InternVL3-8B | 50 | DocVQA_other | Dense − sparse | 32 | -0.12239583333333333 [-0.2786458333333333, -0.0078125] | 0.0690930906909309 | 1.0 | 0.7865525002443974 [-7.591335821408052, 9.42497908972939] | 0.8539146085391461 | 1.0 |
| InternVL3-8B | 50 | panel-weighted | Dense − sparse | 160 | -0.012003281360112753 [-0.0983533160456307, 0.07287115981765324] | 0.78002199780022 | 1.0 | -1.556562024643423 [-8.727370638034701, 5.724224063802692] | 0.6677332266773323 | 1.0 |
| InternVL3-8B | 35 | DocVQA_highN | Dense − sparse | 48 | -0.056740025734102084 [-0.3185213434851434, 0.21006284748112306] | 0.6675332466753324 | 1.0 | -5.700682708872293 [-21.150108326113088, 10.590357197476884] | 0.48105189481051897 | 1.0 |
| InternVL3-8B | 35 | ChartQA | Dense − sparse | 24 | 0.0 [-0.25, 0.25] | 1.0 | 1.0 | -9.2024830836029 [-23.19292750836818, 3.259363919994477] | 0.17268273172682733 | 1.0 |
| InternVL3-8B | 35 | OCRBench | Dense − sparse | 32 | 0.0625 [-0.125, 0.25] | 0.7469253074692531 | 1.0 | 3.5761336876021232 [-17.87434336245326, 24.581513442242905] | 0.7366263373662634 | 1.0 |
| InternVL3-8B | 35 | TextVQA | Dense − sparse | 24 | 0.02777777777777779 [-0.3611111111111111, 0.3888888888888889] | 0.9419058094190581 | 1.0 | -6.094809250498656 [-24.208942175168122, 11.855343332642095] | 0.5116488351164884 | 1.0 |
| InternVL3-8B | 35 | DocVQA_other | Dense − sparse | 32 | -0.14233630952380955 [-0.4169661458333333, 0.11547991071428564] | 0.28787121287871215 | 1.0 | -9.458352249794189 [-24.96854593393323, 6.23411938580318] | 0.23077692230776922 | 1.0 |
| InternVL3-8B | 35 | panel-weighted | Dense − sparse | 160 | -0.028822602958325862 [-0.15324047385511774, 0.09017629186850884] | 0.6461353864613538 | 1.0 | -5.1812423752153345 [-12.834998503753926, 2.919395728599167] | 0.19788021197880212 | 1.0 |
| InternVL3-8B | 25 | DocVQA_highN | Dense − sparse | 48 | 0.04758263615933836 [-0.23670204443968798, 0.3365724940353222] | 0.7422257774222578 | 1.0 | -8.806216374978248 [-17.820275628510746, -0.03533041727147801] | 0.052094790520947905 | 1.0 |
| InternVL3-8B | 25 | ChartQA | Dense − sparse | 24 | -0.08333333333333333 [-0.33333333333333337, 0.16666666666666669] | 0.7567243275672433 | 1.0 | -8.291853667439383 [-26.749787758512866, 9.760276513497947] | 0.36626337366263373 | 1.0 |
| InternVL3-8B | 25 | OCRBench | Dense − sparse | 32 | -0.1875 [-0.5, 0.125] | 0.3084691530846915 | 1.0 | 9.059497000407646 [-20.771396999722924, 39.31628520508922] | 0.5496450354964504 | 1.0 |
| InternVL3-8B | 25 | TextVQA | Dense − sparse | 24 | -0.19444444444444448 [-0.5833333333333334, 0.16666666666666669] | 0.33656634336566343 | 1.0 | -4.883552250248613 [-25.36256414850868, 15.996862742251027] | 0.6441355864413558 | 1.0 |
| InternVL3-8B | 25 | DocVQA_other | Dense − sparse | 32 | 0.0005208333333333315 [-0.3090085565476191, 0.31363839285714257] | 0.9975002499750025 | 1.0 | -14.461766937643006 [-24.977603246281888, -4.538383124125291] | 0.006899310068993101 | 0.28977102289771023 |
| InternVL3-8B | 25 | panel-weighted | Dense − sparse | 160 | -0.06478770915219849 [-0.2036923981500927, 0.0714211712222182] | 0.36096390360963904 | 1.0 | -5.698629787593746 [-13.730262029329197, 2.2357307002448534] | 0.1633836616338366 | 1.0 |
| Qwen3-VL-8B | 50 | DocVQA_highN | Dense − sparse | 48 | -0.02692610062893082 [-0.1328125, 0.05896226415094339] | 0.573042695730427 | 1.0 | -914.0122441247817 [-1553.9574722517957, -299.35625169680145] | 0.0044995500449955 | 0.206979302069793 |
| Qwen3-VL-8B | 50 | ChartQA | Dense − sparse | 24 | -0.16666666666666666 [-0.4166666666666667, 0.0] | 0.23257674232576742 | 1.0 | -6.829938583147548 [-15.575065507941115, 2.820204425480219] | 0.14578542145785423 | 1.0 |
| Qwen3-VL-8B | 50 | OCRBench | Dense − sparse | 32 | -0.0625 [-0.1875, 0.0] | 0.6231376862313769 | 1.0 | -53.81219200000942 [-125.99139217839763, 4.5953457900168315] | 0.1034896510348965 | 1.0 |
| Qwen3-VL-8B | 50 | TextVQA | Dense − sparse | 24 | -0.19444444444444445 [-0.4444444444444445, 0.027777777777777776] | 0.1352864713528647 | 1.0 | -0.9817667519200768 [-7.0317043573709235, 5.345801464534359] | 0.7555244475552445 | 1.0 |
| Qwen3-VL-8B | 50 | DocVQA_other | Dense − sparse | 32 | -0.015625 [-0.046875, 0.0] | 0.6185381461853815 | 1.0 | -19.968546499626427 [-76.37451558123871, 37.06665656082176] | 0.48855114488551143 | 1.0 |
| Qwen3-VL-8B | 50 | panel-weighted | Dense − sparse | 160 | -0.07786949685534593 [-0.1422035917845912, -0.021368907232704404] | 0.011498850114988501 | 0.620937906209379 | -290.1315767376218 [-481.7085066148826, -102.7305281498531] | 0.0026997300269973002 | 0.14038596140385962 |
| Qwen3-VL-8B | 35 | DocVQA_highN | Dense − sparse | 48 | -0.027154306406563224 [-0.1311885578189926, 0.056687162245148616] | 0.5751424857514249 | 1.0 | -1073.9237084177753 [-1835.0318460101068, -338.5732528540025] | 0.005099490050994901 | 0.21927807219278073 |
| Qwen3-VL-8B | 35 | ChartQA | Dense − sparse | 24 | -0.16666666666666666 [-0.4166666666666667, 0.0] | 0.23257674232576742 | 1.0 | -5.994956416088826 [-16.5433297316478, 5.359276463870323] | 0.28177182281771823 | 1.0 |
| Qwen3-VL-8B | 35 | OCRBench | Dense − sparse | 32 | -0.0625 [-0.1875, 0.0] | 0.6252374762523748 | 1.0 | -69.17238487494615 [-162.7456222760003, 6.640430724439734] | 0.10488951104889511 | 1.0 |
| Qwen3-VL-8B | 35 | TextVQA | Dense − sparse | 24 | -0.16666666666666669 [-0.4722222222222222, 0.1111111111111111] | 0.30596940305969406 | 1.0 | -3.9464800828075823 [-11.21136871095132, 3.857601119129102] | 0.3017698230176982 | 1.0 |
| Qwen3-VL-8B | 35 | DocVQA_other | Dense − sparse | 32 | -0.03645833333333333 [-0.09374999999999999, 0.0] | 0.23617638236176383 | 1.0 | -17.652099624342554 [-89.77359026077636, 55.85524108099092] | 0.6343365663433657 | 1.0 |
| Qwen3-VL-8B | 35 | panel-weighted | Dense − sparse | 160 | -0.07793795858863564 [-0.14655839800571113, -0.014763352589439564] | 0.0206979302069793 | 1.0 | -341.0332249000248 [-570.6960269248134, -118.62974207347649] | 0.0030996900309969004 | 0.1518848115188481 |
| Qwen3-VL-8B | 25 | DocVQA_highN | Dense − sparse | 48 | -0.045088349821139684 [-0.19380867886642344, 0.09489708507994281] | 0.5337466253374663 | 1.0 | -1185.7889225827876 [-2010.1878047359398, -396.06085105319085] | 0.0040995900409959 | 0.19268073192680732 |
| Qwen3-VL-8B | 25 | ChartQA | Dense − sparse | 24 | -0.16666666666666666 [-0.4166666666666667, 0.0] | 0.23257674232576742 | 1.0 | -20.853873334544918 [-61.325913308993066, 5.997157515325097] | 0.23497650234976503 | 1.0 |
| Qwen3-VL-8B | 25 | OCRBench | Dense − sparse | 32 | 0.0625 [-0.125, 0.25] | 0.7492250774922508 | 1.0 | -78.30522399956408 [-182.42048587563033, 6.16572507632611] | 0.102989701029897 | 1.0 |
| Qwen3-VL-8B | 25 | TextVQA | Dense − sparse | 24 | -0.05555555555555556 [-0.3055555555555556, 0.19444444444444445] | 0.7496250374962504 | 1.0 | 0.18776175056700595 [-10.48433024321487, 10.173941419986932] | 0.9714028597140286 | 1.0 |
| Qwen3-VL-8B | 25 | DocVQA_other | Dense − sparse | 32 | -0.19730392156862744 [-0.4877757352941176, 0.06372549019607844] | 0.16698330166983302 | 1.0 | -17.240828125636654 [-92.30786132790172, 60.35998574815265] | 0.654034596540346 | 1.0 |
| Qwen3-VL-8B | 25 | panel-weighted | Dense − sparse | 160 | -0.07382062259340073 [-0.16912370755776085, 0.016783984189474844] | 0.12138786121387861 | 1.0 | -377.9458039374731 [-626.2141771326134, -136.3324661496212] | 0.0021997800219978004 | 0.11878812118788122 |

### ClearExit minus adaptive resize within each density band

<details>
<summary>Show 90 paired contrasts</summary>

Holm adjustment uses the **Matrix within-density contrasts** family.

| Model | Budget % | Stratum | Band | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.0026041666666666665 [-0.125, 0.12239583333333333] | 0.889011098890111 | 1.0 | — | 354.8842802500758 [246.5033668998283, 524.9914376199342] | 0.00029997000299970003 | 0.008999100089991002 |
| Qwen3-VL-4B | 50 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | — | 870.6277178752467 [564.1634565546894, 1192.5243187639533] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 50 | ChartQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 12.741088333389902 [6.693059466687146, 18.798818296232863] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 50 | ChartQA | sparse | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 1.0 | 1.0 | 0 / 1 | 19.080458666318616 [16.9789443079632, 21.114630211758367] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 50 | OCRBench | dense | ClearExit − adaptive resize | 16 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 10.376270562659329 [3.2193522191164448, 19.547667601618453] | 0.014698530146985302 | 0.1780821917808219 |
| Qwen3-VL-4B | 50 | OCRBench | sparse | ClearExit − adaptive resize | 16 | 0.125 [0.0, 0.3125] | 0.5 | 1.0 | 2 / 0 | 39.44396687501239 [9.31181108760768, 78.03608983161183] | 0.022997700229977002 | 0.21997800219978003 |
| Qwen3-VL-4B | 50 | TextVQA | dense | ClearExit − adaptive resize | 12 | 0.05555555555555556 [-0.19444444444444442, 0.3055555555555556] | 0.7570242975702429 | 1.0 | — | 19.688962832939676 [17.404992225031418, 22.234776051160072] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 50 | TextVQA | sparse | ClearExit − adaptive resize | 12 | 0.19444444444444445 [0.0, 0.3888888888888889] | 0.0730926907309269 | 1.0 | — | 19.916123999337287 [16.415976298873147, 23.79119294749709] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 50 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.0625 [-0.1875, 0.0] | 0.6185381461853815 | 1.0 | — | 128.18165481274946 [106.42948852524796, 146.6195894112829] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 50 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | -0.02083333333333333 [-0.062499999999999986, 0.0] | 0.6208379162083791 | 1.0 | — | 138.04103256279632 [117.50645128895485, 152.2551803049481] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.05101179014222492 [-0.13601736427823383, 0.0] | 0.1357864213578642 | 1.0 | — | 444.94576133301206 [310.5517447581576, 651.2458024860648] | 0.00019998000199980003 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.0037307518115942038 [-0.06471424932065217, 0.06775362318840579] | 0.8907109289071092 | 1.0 | — | 1055.768690541754 [686.9844423895217, 1442.8766057032333] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | ChartQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 13.46167066670508 [7.525972808540852, 19.762231174907658] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | ChartQA | sparse | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 1.0 | 1.0 | 0 / 1 | 19.349649333131918 [17.669310287652706, 20.956335730555036] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | OCRBench | dense | ClearExit − adaptive resize | 16 | -0.0625 [-0.1875, 0.0] | 1.0 | 1.0 | 0 / 1 | 11.308434562636194 [1.5328201894661222, 23.799139798515498] | 0.039996000399960006 | 0.21997800219978003 |
| Qwen3-VL-4B | 35 | OCRBench | sparse | ClearExit − adaptive resize | 16 | 0.0625 [0.0, 0.1875] | 1.0 | 1.0 | 1 / 0 | 49.84565431266219 [10.06228704533072, 100.27199530808275] | 0.026197380261973803 | 0.21997800219978003 |
| Qwen3-VL-4B | 35 | TextVQA | dense | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.3333333333333333, 0.16666666666666666] | 0.7628237176282372 | 1.0 | — | 22.345705749936922 [19.02329106238767, 25.916225031265107] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | TextVQA | sparse | ClearExit − adaptive resize | 12 | 0.02777777777777779 [-0.19444444444444442, 0.22222222222222224] | 0.8816118388161184 | 1.0 | — | 22.030187416324527 [19.207675820261255, 25.750192564066765] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.125 [-0.3125, 0.0] | 0.24757524247575244 | 1.0 | — | 167.93420950034488 [138.4231557847528, 192.69453690513103] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 35 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | -0.04166666666666667 [-0.125, 0.0] | 0.6208379162083791 | 1.0 | — | 174.577449812773 [147.1804906221564, 193.40072235820998] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.006425692363192362 [-0.11924117982711731, 0.11857430763680764] | 0.8873112688731127 | 1.0 | — | 500.75082345855054 [352.7825686848483, 727.5954640261467] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.13798309178743962 [-0.28804347826086957, -0.013888888888888886] | 0.04329567043295671 | 1.0 | — | 1170.5695544163746 [766.5477597558549, 1596.0203658009077] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | ChartQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 13.933292000198586 [7.064225367107231, 21.382897393548696] | 0.00029997000299970003 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | ChartQA | sparse | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 1.0 | 1.0 | 0 / 1 | 18.270964499909798 [16.252828912515344, 20.32943121262178] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | OCRBench | dense | ClearExit − adaptive resize | 16 | -0.0625 [-0.1875, 0.0] | 1.0 | 1.0 | 0 / 1 | 14.097524749956847 [3.560252660700769, 27.87828097988978] | 0.021997800219978002 | 0.21997800219978003 |
| Qwen3-VL-4B | 25 | OCRBench | sparse | ClearExit − adaptive resize | 16 | 0.0 [-0.1875, 0.1875] | 1.0 | 1.0 | 1 / 1 | 57.68156893765308 [12.522026538889008, 114.67721267374307] | 0.024297570242975703 | 0.21997800219978003 |
| Qwen3-VL-4B | 25 | TextVQA | dense | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.4166666666666667, 0.25] | 0.8244175582441756 | 1.0 | — | 23.875747083138776 [19.655429364346823, 28.203737974303063] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | TextVQA | sparse | ClearExit − adaptive resize | 12 | -0.055555555555555546 [-0.2777777777777778, 0.13888888888888892] | 0.6771322867713229 | 1.0 | — | 23.45071941704191 [19.9060709043124, 27.50132456057675] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.15231227106227108 [-0.39285714285714285, 0.08406593406593407] | 0.2104789521047895 | 1.0 | — | 192.47480762476243 [158.16276065103807, 221.44974356848763] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-4B | 25 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | -0.07708333333333334 [-0.21666666666666667, 0.0] | 0.23327667233276672 | 1.0 | — | 201.6008670000815 [170.8371827220418, 222.80480424231683] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.04174704897815362 [-0.1895743591437632, 0.09955661263800798] | 0.5586441355864413 | 1.0 | — | 72.86526462500358 [62.89201969397785, 82.10772768723777] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.041666666666666664 [-0.20833333333333334, 0.08333333333333333] | 0.7605239476052394 | 1.0 | — | 82.64752191651799 [76.2622003143349, 87.66689879403013] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | ChartQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 36.78502841679195 [25.968744045943975, 47.59905793811564] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | ChartQA | sparse | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 1.0 | 1.0 | 0 / 1 | 41.84952841645403 [32.542009133332314, 51.37767267689999] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | OCRBench | dense | ClearExit − adaptive resize | 16 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 61.984882000501784 [44.377800412820534, 78.74545509750135] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | OCRBench | sparse | ClearExit − adaptive resize | 16 | 0.0 [-0.1875, 0.1875] | 1.0 | 1.0 | 1 / 1 | 50.46403806215949 [37.035383418657375, 63.841788870081466] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | TextVQA | dense | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 0.6148385161483851 | 1.0 | — | 56.78369675009284 [40.924057702102346, 73.05621436270636] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | TextVQA | sparse | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 0.6174382561743825 | 1.0 | — | 58.94162424980701 [41.90338620331886, 75.92082562455289] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.02864583333333333 [-0.07812499999999999, 0.0] | 0.2405759424057594 | 1.0 | — | 80.61278993739052 [74.5714885699698, 86.0207214139848] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 50 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | 0.09375 [0.0, 0.25] | 0.24757524247575244 | 1.0 | — | 79.82623743714612 [73.29484953561405, 85.42657269957772] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.12279187221047687 [-0.3061362168193563, 0.058712121212121215] | 0.18588141185881413 | 1.0 | — | 106.06468279146004 [93.22801167089854, 120.3790796382691] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.06605184647637478 [-0.2563047290759555, 0.125] | 0.48905109489051096 | 1.0 | — | 111.76536550033234 [102.74625192411122, 119.99442778054004] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | ChartQA | dense | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 1.0 | 1.0 | 0 / 1 | 63.29459616608801 [50.01320910801421, 74.47178484485069] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | ChartQA | sparse | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 1.0 | 1.0 | 0 / 1 | 72.49707924969091 [66.84840281855031, 77.18791785622822] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | OCRBench | dense | ClearExit − adaptive resize | 16 | -0.0625 [-0.1875, 0.0] | 1.0 | 1.0 | 0 / 1 | 69.70671143778873 [55.09863350017383, 83.0075136546867] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | OCRBench | sparse | ClearExit − adaptive resize | 16 | -0.125 [-0.3125, 0.0] | 0.5 | 1.0 | 0 / 2 | 66.1305777501866 [50.10506864383615, 81.75653148217349] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | TextVQA | dense | ClearExit − adaptive resize | 12 | -0.16666666666666666 [-0.4166666666666667, 0.0] | 0.2420757924207579 | 1.0 | — | 76.75080208309737 [62.96310240593357, 90.23644205237814] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | TextVQA | sparse | ClearExit − adaptive resize | 12 | -0.19444444444444445 [-0.5, 0.1111111111111111] | 0.2465753424657534 | 1.0 | — | 82.84561133359603 [70.41219086501845, 94.52911292481001] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.12983630952380953 [-0.28125, -0.023065476190476192] | 0.0435956404359564 | 1.0 | — | 99.33265762526844 [88.25799448767384, 108.99070593626448] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 35 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | 0.012499999999999997 [-0.21875, 0.25] | 0.9516048395160484 | 1.0 | — | 108.79100987506263 [96.50806446888396, 119.28426835903564] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.07967171717171717 [-0.2796717171717172, 0.11666666666666665] | 0.4323567643235676 | 1.0 | — | 110.5755892082622 [104.2369792863667, 116.74965729107687] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.12725435333105553 [-0.3273310810810811, 0.078210075570617] | 0.21077892210778923 | 1.0 | — | 119.38180558324045 [113.23207851332502, 125.9940156706648] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | ChartQA | dense | ClearExit − adaptive resize | 12 | -0.16666666666666666 [-0.4166666666666667, 0.0] | 0.5 | 1.0 | 0 / 2 | 73.20168241631109 [55.07057899580635, 90.89202540583301] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | ChartQA | sparse | ClearExit − adaptive resize | 12 | -0.08333333333333333 [-0.25, 0.0] | 1.0 | 1.0 | 0 / 1 | 81.49353608375047 [78.76680214452183, 84.44882402933445] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | OCRBench | dense | ClearExit − adaptive resize | 16 | -0.25 [-0.5, -0.0625] | 0.125 | 1.0 | 0 / 4 | 88.07399350007472 [66.01200369394178, 109.89542396245041] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | OCRBench | sparse | ClearExit − adaptive resize | 16 | -0.0625 [-0.25, 0.125] | 1.0 | 1.0 | 1 / 2 | 79.01449649966708 [59.708194176110396, 99.08113382274166] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | TextVQA | dense | ClearExit − adaptive resize | 12 | -0.3055555555555556 [-0.5555555555555556, -0.08333333333333333] | 0.021397860213978603 | 1.0 | — | 89.84194199956619 [74.18303300759892, 104.41376489540062] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | TextVQA | sparse | ClearExit − adaptive resize | 12 | -0.11111111111111112 [-0.3888888888888889, 0.16666666666666666] | 0.46855314468553144 | 1.0 | — | 94.7254942498148 [79.44675658779563, 107.78889280774895] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.04650297619047619 [-0.22659040178571427, 0.1454706101190475] | 0.6037396260373963 | 1.0 | — | 103.0141140000751 [96.5828083098188, 108.17051590461801] | 9.999000099990002e-05 | 0.008999100089991002 |
| InternVL3-8B | 25 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | -0.04702380952380952 [-0.30357142857142855, 0.2125744047619037] | 0.7152284771522848 | 1.0 | — | 117.4758809377181 [109.09092156784936, 125.97359600027573] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.041666666666666664 [-0.125, 0.0] | 0.6254374562543745 | 1.0 | — | 635.206066250627 [442.09537403451503, 932.5263272427776] | 0.00019998000199980003 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.014740566037735848 [-0.07286753144654089, 0.026041666666666668] | 0.6341365863413658 | 1.0 | — | 1549.2183103754087 [998.4631440030947, 2140.0909408977686] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | ChartQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 17.83835608315106 [9.881510124830585, 26.67253702868491] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | ChartQA | sparse | ClearExit − adaptive resize | 12 | 0.16666666666666666 [0.0, 0.4166666666666667] | 0.5 | 1.0 | 2 / 0 | 24.668294666298607 [21.01334773333292, 28.02173169651496] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | OCRBench | dense | ClearExit − adaptive resize | 16 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 18.499890500152105 [4.855820192256033, 35.54496449093558] | 0.0192980701929807 | 0.21227877212278773 |
| Qwen3-VL-8B | 50 | OCRBench | sparse | ClearExit − adaptive resize | 16 | 0.0625 [0.0, 0.1875] | 1.0 | 1.0 | 1 / 0 | 72.31208250016152 [15.204178377265977, 142.84641449239925] | 0.022797720227977204 | 0.21997800219978003 |
| Qwen3-VL-8B | 50 | TextVQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | — | 32.50531458267384 [28.863376109378198, 36.75447149255433] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | TextVQA | sparse | ClearExit − adaptive resize | 12 | 0.19444444444444445 [-0.027777777777777776, 0.4444444444444445] | 0.1352864713528647 | 1.0 | — | 33.48708133459392 [28.76439438903541, 38.22619676318482] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.015625 [-0.046875, 0.0] | 0.6185381461853815 | 1.0 | — | 239.67292387499128 [193.2675427409265, 279.4143450487752] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 50 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | — | 259.6414703746177 [217.80247901540974, 288.38803861656004] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.0541958041958042 [-0.15005827505827507, 0.0] | 0.24877512248775122 | 1.0 | — | 814.588945749089 [574.2259168563313, 1178.399244520593] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.027041497789240976 [-0.07999224699091133, 0.005208333333333333] | 0.258974102589741 | 1.0 | — | 1888.5126541668644 [1234.3210855197203, 2575.499579199922] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | ChartQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 20.147380917175422 [9.902934672966996, 30.975183472469322] | 0.00019998000199980003 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | ChartQA | sparse | ClearExit − adaptive resize | 12 | 0.16666666666666666 [0.0, 0.4166666666666667] | 0.5 | 1.0 | 2 / 0 | 26.142337333264248 [23.463965393644532, 28.703177116888885] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | OCRBench | dense | ClearExit − adaptive resize | 16 | -0.0625 [-0.1875, 0.0] | 1.0 | 1.0 | 0 / 1 | 21.163407000472034 [3.8001177290084343, 43.51667726459991] | 0.035596440355964404 | 0.21997800219978003 |
| Qwen3-VL-8B | 35 | OCRBench | sparse | ClearExit − adaptive resize | 16 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 90.33579187541818 [16.39574339369574, 182.19188042328935] | 0.0263973602639736 | 0.21997800219978003 |
| Qwen3-VL-8B | 35 | TextVQA | dense | ClearExit − adaptive resize | 12 | -0.02777777777777778 [-0.25, 0.2222222222222222] | 0.8833116688331167 | 1.0 | — | 37.682979333415766 [32.72824220022509, 43.6539096906093] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | TextVQA | sparse | ClearExit − adaptive resize | 12 | 0.1388888888888889 [0.0, 0.3333333333333333] | 0.20767923207679231 | 1.0 | — | 41.62945941622335 [36.53701512724865, 46.72336805549927] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.015625 [-0.046875, 0.0] | 0.6185381461853815 | 1.0 | — | 310.1652334374876 [251.58221972414765, 359.91227467118847] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 35 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | 0.02083333333333333 [0.0, 0.062499999999999986] | 0.6208379162083791 | 1.0 | — | 327.81733306183014 [273.84918481914156, 367.1019044571608] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 25 | DocVQA_highN | dense | ClearExit − adaptive resize | 24 | -0.11183469308469308 [-0.24027777777777778, -0.009056915306915306] | 0.0532946705329467 | 1.0 | — | 884.5202945838082 [632.0717780763687, 1271.4282881547167] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 25 | DocVQA_highN | sparse | ClearExit − adaptive resize | 24 | -0.0667463432635534 [-0.1663966049382716, 0.0026041666666666665] | 0.11538846115388461 | 1.0 | — | 2070.3092171665958 [1359.229735536358, 2816.270824194339] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 25 | ChartQA | dense | ClearExit − adaptive resize | 12 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 22.419358333384782 [12.177995307865785, 34.04159593137213] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 25 | ChartQA | sparse | ClearExit − adaptive resize | 12 | 0.16666666666666666 [0.0, 0.4166666666666667] | 0.5 | 1.0 | 2 / 0 | 43.2732316679297 [22.59379909861915, 80.03372395284411] | 0.0136986301369863 | 0.1780821917808219 |
| Qwen3-VL-8B | 25 | OCRBench | dense | ClearExit − adaptive resize | 16 | -0.0625 [-0.1875, 0.0] | 1.0 | 1.0 | 0 / 1 | 21.741653812796358 [3.6985534200709935, 45.75826757040884] | 0.0367963203679632 | 0.21997800219978003 |
| Qwen3-VL-8B | 25 | OCRBench | sparse | ClearExit − adaptive resize | 16 | -0.125 [-0.3125, 0.0] | 0.5 | 1.0 | 0 / 2 | 100.04687781236044 [16.696409022824817, 202.9956604049545] | 0.0273972602739726 | 0.21997800219978003 |
| Qwen3-VL-8B | 25 | TextVQA | dense | ClearExit − adaptive resize | 12 | 0.0 [-0.25, 0.25] | 1.0 | 1.0 | — | 41.887667999768986 [35.30336054711445, 49.20709697097815] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 25 | TextVQA | sparse | ClearExit − adaptive resize | 12 | 0.05555555555555556 [0.0, 0.16666666666666666] | 0.6254374562543745 | 1.0 | — | 41.69990624920198 [35.20789362350267, 49.959200245806784] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 25 | DocVQA_other | dense | ClearExit − adaptive resize | 16 | -0.11397058823529412 [-0.3639705882352941, 0.125] | 0.42395760423957607 | 1.0 | — | 334.47286018713385 [273.6077390871145, 385.8349340357307] | 9.999000099990002e-05 | 0.008999100089991002 |
| Qwen3-VL-8B | 25 | DocVQA_other | sparse | ClearExit − adaptive resize | 16 | 0.08333333333333333 [0.0, 0.22916666666666666] | 0.23687631236876314 | 1.0 | — | 351.7136883127705 [293.75515392022464, 392.61072778590744] | 9.999000099990002e-05 | 0.008999100089991002 |

</details>

### Paired method contrasts and changes relative to 50%

Holm adjustment uses the **Matrix primary** family.

| Model | Budget % | Comparison | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | level | ClearExit − adaptive resize | 160 | 0.016276041666666668 [-0.02291666666666666, 0.054166666666666675] | 0.4213578642135786 | 1.0 | 220.78808973751902 [167.37474997275513, 280.9385586298119] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 50 | level | PreViT − adaptive resize | 160 | 0.008880208333333334 [-0.02872395833333333, 0.04731770833333334] | 0.6335366463353664 | 1.0 | 32.73686961246938 [20.34148356479939, 46.81734146705593] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 50 | level | adaptive PixelPrune − adaptive resize | 160 | 0.004162946428571431 [-0.03586318824404761, 0.04461002604166667] | 0.8408159184081592 | 1.0 | 32.45995037502212 [-52.420875200982856, 109.74189659763195] | 0.4380561943805619 | 1.0 |
| Qwen3-VL-4B | 50 | level | adaptive resize − fixed resize | 160 | 0.015357142857142857 [-0.025267857142857144, 0.055982142857142855] | 0.46015398460153983 | 1.0 | 5.456172118738323 [3.0901949022225494, 7.8062033857737125] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 50 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.01875 [-0.0062499999999999995, 0.043750000000000004] | 0.25137486251374863 | 1.0 | -0.7941483000308835 [-2.480484147412696, 0.8626470719278245] | 0.35506449355064496 | 1.0 |
| Qwen3-VL-4B | 35 | level | ClearExit − adaptive resize | 160 | -0.035294714626406196 [-0.07793490409754421, 0.004717220180747695] | 0.09829017098290171 | 1.0 | 271.2627835875139 [206.93444700756316, 343.7002962883753] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 35 | 35% minus 50% | ClearExit − adaptive resize | 160 | -0.051570756293072874 [-0.09410931195446313, -0.011968580806365347] | 0.012898710128987101 | 0.5546445355464453 | 50.47469384999488 [39.2557340392225, 63.287719026032] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 35 | level | PreViT − adaptive resize | 160 | -0.016040173877300234 [-0.06216390543050699, 0.028172573279867764] | 0.48085191480851913 | 1.0 | 48.34827801248025 [33.48565569692511, 65.17798690821976] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 35 | 35% minus 50% | PreViT − adaptive resize | 160 | -0.024920382210633574 [-0.06884217412314814, 0.018080581209720975] | 0.25447455254474555 | 1.0 | 15.611408400010873 [12.638530229528797, 19.008661115858835] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 35 | level | adaptive PixelPrune − adaptive resize | 160 | -0.09774102850274725 [-0.15607287374084247, -0.04074286179315477] | 0.0013998600139986002 | 0.07699230076992301 | 211.07545111871104 [167.23678089188098, 255.95512078318387] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 35 | 35% minus 50% | adaptive PixelPrune − adaptive resize | 160 | -0.10190397493131868 [-0.15953236964858059, -0.04604162731799451] | 0.0007999200079992001 | 0.048795120487951205 | 178.61550074368893 [121.77582231435748, 241.85520539751167] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 35 | level | adaptive resize − fixed resize | 160 | 0.04791666666666667 [0.01875, 0.08125] | 0.004999500049995001 | 0.23497650234976503 | 6.12416399373501 [4.303362443678083, 8.079941321091155] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 35 | 35% minus 50% | adaptive resize − fixed resize | 160 | 0.032559523809523816 [-0.0011919642857142843, 0.06916666666666667] | 0.07139286071392861 | 1.0 | 0.6679918749966873 [-2.2565194967813795, 3.672067996445705] | 0.6537346265373463 | 1.0 |
| Qwen3-VL-4B | 35 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.09017857142857143 [0.04642857142857144, 0.13660714285714287] | 0.00019998000199980003 | 0.013198680131986803 | -1.480314931296789 [-3.2502741925954126, 0.1645914151083613] | 0.0872912708729127 | 1.0 |
| Qwen3-VL-4B | 35 | 35% minus 50% | adaptive PixelPrune − raw PixelPrune | 160 | 0.07142857142857142 [0.027678571428571434, 0.11785714285714285] | 0.0023997600239976003 | 0.12478752124787522 | -0.6861666312659054 [-3.2054027829965293, 1.7220572295548897] | 0.5894410558944105 | 1.0 |
| Qwen3-VL-4B | 25 | level | ClearExit − adaptive resize | 160 | -0.0675175447288219 [-0.1236062035507518, -0.01356570425159082] | 0.0156984301569843 | 0.6436356364363562 | 303.24833773750584 [232.45348001045429, 382.5912687893129] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 25 | 25% minus 50% | ClearExit − adaptive resize | 160 | -0.08379358639548858 [-0.14126671273699126, -0.029733969834513325] | 0.0035996400359964 | 0.17998200179982002 | 82.46024799998679 [64.96936386889963, 102.34156002862804] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 25 | level | PreViT − adaptive resize | 160 | -0.08007311415939133 [-0.13569404533985036, -0.02726827364777435] | 0.0046995300469953 | 0.22557744225577442 | 61.16215249376751 [43.94524216428621, 80.84759579692202] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 25 | 25% minus 50% | PreViT − adaptive resize | 160 | -0.08895332249272467 [-0.14323158086252513, -0.03676659815501529] | 0.0012998700129987 | 0.0727927207279272 | 28.42528288129813 [23.07146367991919, 34.62602094509052] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 25 | level | adaptive PixelPrune − adaptive resize | 160 | -0.2802636599511599 [-0.3492318089896214, -0.21447300442612943] | 9.999000099990002e-05 | 0.007499250074992501 | 309.28255592494907 [261.26797084800756, 361.370315452787] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 25 | 25% minus 50% | adaptive PixelPrune − adaptive resize | 160 | -0.28442660637973144 [-0.35434303695436514, -0.2189174059447497] | 9.999000099990002e-05 | 0.007499250074992501 | 276.82260554992695 [188.60579977496735, 373.7679703032743] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 25 | level | adaptive resize − fixed resize | 160 | 0.07291666666666666 [0.029166666666666667, 0.11875000000000001] | 0.0023997600239976003 | 0.12478752124787522 | 4.031715837442107 [2.7163924848066756, 5.461247157450799] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-4B | 25 | 25% minus 50% | adaptive resize − fixed resize | 160 | 0.05755952380952382 [0.014851190476190481, 0.10574404761904763] | 0.0136986301369863 | 0.5753424657534246 | -1.4244562812962158 [-4.213572911448296, 1.412974769518058] | 0.3244675532446755 | 1.0 |
| Qwen3-VL-4B | 25 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.11145833333333333 [0.06458333333333333, 0.16041666666666665] | 9.999000099990002e-05 | 0.007499250074992501 | 1.7991214062362815 [-0.7273454645039124, 5.5397017205307] | 0.25717428257174285 | 1.0 |
| Qwen3-VL-4B | 25 | 25% minus 50% | adaptive PixelPrune − raw PixelPrune | 160 | 0.09270833333333332 [0.043750000000000004, 0.1427083333333333] | 0.00039996000399960006 | 0.025597440255974404 | 2.593269706267165 [-0.40540099061914237, 6.4890606690796195] | 0.13058694130586943 | 1.0 |
| InternVL3-8B | 50 | level | ClearExit − adaptive resize | 160 | -0.024751640680056374 [-0.06764285753611698, 0.016751937984496118] | 0.25247475252474755 | 1.0 | 65.19270356243396 [61.56390069307605, 68.73429823332316] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 50 | level | PreViT − adaptive resize | 160 | -0.08919351875704475 [-0.15095239825581397, -0.02723290699956868] | 0.0053994600539946005 | 0.24837516248375163 | 17.578489300012734 [16.03343785479325, 19.066769270980615] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 50 | level | adaptive PixelPrune − adaptive resize | 160 | -0.014650419309480004 [-0.06855267412497179, 0.03866225255436407] | 0.5900409959004099 | 1.0 | 218.74565185614756 [186.29869892072122, 249.98934258829507] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 50 | level | adaptive resize − fixed resize | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | -0.5922943936980118 [-2.2013249382277422, 1.0052048904398698] | 0.46165383461653836 | 1.0 |
| InternVL3-8B | 50 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.00625 [0.0, 0.018750000000000003] | 0.6264373562643736 | 1.0 | 0.049535068626482825 [-1.3997733165319914, 1.512954852282462] | 0.948005199480052 | 1.0 |
| InternVL3-8B | 35 | level | ClearExit − adaptive resize | 160 | -0.09839352208874204 [-0.1603099717204965, -0.03868823160428409] | 0.0022997700229977 | 0.12188781121887811 | 89.22470957503492 [85.20798263577916, 93.15912776438097] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 35 | 35% minus 50% | ClearExit − adaptive resize | 160 | -0.07364188140868565 [-0.13354579721575593, -0.01598871113408997] | 0.017198280171982803 | 0.6879312068793121 | 24.03200601260096 [20.160075405749467, 28.05901260646806] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 35 | level | PreViT − adaptive resize | 160 | -0.17961970817220477 [-0.253999397402548, -0.10438139455923313] | 9.999000099990002e-05 | 0.007499250074992501 | 22.920144431225253 [21.12486939297014, 24.715714037205885] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 35 | 35% minus 50% | PreViT − adaptive resize | 160 | -0.09042618941516001 [-0.14961903369302268, -0.03293818834351924] | 0.0017998200179982 | 0.0971902809719028 | 5.341655131212519 [3.222278317509222, 7.512490099210254] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 35 | level | adaptive PixelPrune − adaptive resize | 160 | -0.0343829106781742 [-0.09987240946919088, 0.029078253929383905] | 0.29757024297570245 | 1.0 | 303.5659937436776 [276.25692005095345, 331.59096069380126] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 35 | 35% minus 50% | adaptive PixelPrune − adaptive resize | 160 | -0.019732491368694198 [-0.08456066550391433, 0.042704239476129224] | 0.539046095390461 | 1.0 | 84.82034188753005 [55.49349002907633, 113.40064286737372] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 35 | level | adaptive resize − fixed resize | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0.15991617495956234 [-1.2415386196315126, 1.5719570042398336] | 0.8332166783321668 | 1.0 |
| InternVL3-8B | 35 | 35% minus 50% | adaptive resize − fixed resize | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0.7522105686575742 [-1.2374416135000388, 2.7025715394691474] | 0.45985401459854014 | 1.0 |
| InternVL3-8B | 35 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.0125 [0.0, 0.03125] | 0.2685731426857314 | 1.0 | 3.105079462284266 [-0.18657740640662715, 6.826293719342402] | 0.08029197080291971 | 1.0 |
| InternVL3-8B | 35 | 35% minus 50% | adaptive PixelPrune − raw PixelPrune | 160 | 0.00625 [0.0, 0.01875] | 0.6305369463053695 | 1.0 | 3.055544393657783 [-0.6485144987706799, 7.151009895046627] | 0.12298770122987701 | 1.0 |
| InternVL3-8B | 25 | level | ClearExit − adaptive resize | 160 | -0.12164158914684449 [-0.1907967276487612, -0.05097308553065068] | 0.0010998900109989002 | 0.06379362063793621 | 98.69615681868709 [94.70283069889291, 102.68239958210557] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 25 | 25% minus 50% | ClearExit − adaptive resize | 160 | -0.0968899484667881 [-0.16808050031618793, -0.02540566632206657] | 0.0081991800819918 | 0.36076392360763926 | 33.503453256253124 [30.028701265403583, 37.0151365182835] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 25 | level | PreViT − adaptive resize | 160 | -0.22370110856364053 [-0.29898047743360245, -0.1473870717051064] | 9.999000099990002e-05 | 0.007499250074992501 | 27.844520862322497 [25.986056346264093, 29.73904235311977] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 25 | 25% minus 50% | PreViT − adaptive resize | 160 | -0.13450758980659577 [-0.20813922490205394, -0.06204824992813826] | 0.00039996000399960006 | 0.025597440255974404 | 10.266031562309763 [7.927506877988435, 12.696929680975584] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 25 | level | adaptive PixelPrune − adaptive resize | 160 | -0.14729674537981205 [-0.23005009686661726, -0.0642461757267001] | 0.0004999500049995 | 0.030996900309969003 | 302.97444801858546 [277.21029257573974, 328.6751814266276] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 25 | 25% minus 50% | adaptive PixelPrune − adaptive resize | 160 | -0.13264632607033205 [-0.21457403530807065, -0.05210319307385567] | 0.000999900009999 | 0.058994100589941006 | 84.2287961624379 [54.207070229849705, 113.7222921270552] | 9.999000099990002e-05 | 0.007499250074992501 |
| InternVL3-8B | 25 | level | adaptive resize − fixed resize | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | -0.04518913740412245 [-1.7699397083944746, 1.520247310405693] | 0.9583041695830417 | 1.0 |
| InternVL3-8B | 25 | 25% minus 50% | adaptive resize − fixed resize | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0.5471052562938894 [-1.631843911983708, 2.637979441348078] | 0.617038296170383 | 1.0 |
| InternVL3-8B | 25 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.010416666666666668 [-0.005208333333333332, 0.029166666666666667] | 0.2506749325067493 | 1.0 | 10.07523970612283 [4.283283980932993, 15.064035965692426] | 0.0005999400059994001 | 0.013798620137986202 |
| InternVL3-8B | 25 | 25% minus 50% | adaptive PixelPrune − raw PixelPrune | 160 | 0.0041666666666666675 [-0.00625, 0.017708333333333333] | 0.547945205479452 | 1.0 | 10.025704637496347 [4.251720730404998, 15.198169728709559] | 0.0005999400059994001 | 0.013798620137986202 |
| Qwen3-VL-8B | 50 | level | ClearExit − adaptive resize | 160 | 0.023309748427672958 [-0.007291666666666666, 0.05598958333333333] | 0.146985301469853 | 1.0 | 394.81372171890143 [298.8005716728614, 502.5768246210552] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 50 | level | PreViT − adaptive resize | 160 | 0.011460790094339623 [-0.025646189563679242, 0.04883623231132071] | 0.5476452354764524 | 1.0 | 23.134460274945923 [13.667435852621566, 33.834443385158295] | 0.00019998000199980003 | 0.007499250074992501 |
| Qwen3-VL-8B | 50 | level | adaptive PixelPrune − adaptive resize | 160 | 0.005340998427672957 [-0.033075987617924525, 0.04415204893867915] | 0.7835216478352165 | 1.0 | -154.61480103749636 [-310.64354572109175, -13.218015650947267] | 0.0405959404059594 | 0.7307269273072692 |
| Qwen3-VL-8B | 50 | level | adaptive resize − fixed resize | 160 | 0.004685043238993709 [-0.024088541666666664, 0.03385170990566038] | 0.7549245075492451 | 1.0 | 13.245405362499696 [7.200373324660632, 18.486274402886238] | 0.00019998000199980003 | 0.007499250074992501 |
| Qwen3-VL-8B | 50 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.0125 [0.0, 0.03125] | 0.273972602739726 | 1.0 | 9.092868393747722 [6.0732835838911114, 12.177963877936119] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | level | ClearExit − adaptive resize | 160 | 0.0029185713689098905 [-0.030639081114898062, 0.03762774240620592] | 0.8632136786321368 | 1.0 | 489.83357829991974 [376.1638102474197, 618.4407127488997] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | 35% minus 50% | ClearExit − adaptive resize | 160 | -0.020391177058763067 [-0.056516207003176736, 0.014097205935054707] | 0.2582741725827417 | 1.0 | 95.0198565810183 [75.99579678555244, 116.69361568518639] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | level | PreViT − adaptive resize | 160 | -0.008018928631090109 [-0.046751147686100135, 0.028215579710144927] | 0.6707329267073293 | 1.0 | 36.84060218731702 [26.465575894876277, 48.632139486158216] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | 35% minus 50% | PreViT − adaptive resize | 160 | -0.019479718725429734 [-0.05545430211491948, 0.015456596374778015] | 0.29057094290570945 | 1.0 | 13.706141912371095 [10.56119997766416, 17.102003427905004] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | level | adaptive PixelPrune − adaptive resize | 160 | -0.08793710415228673 [-0.140952818627451, -0.03687385240112997] | 0.0007999200079992001 | 0.048795120487951205 | 128.0662360123074 [43.45119693732414, 208.03330815575745] | 0.0031996800319968005 | 0.063993600639936 |
| Qwen3-VL-8B | 35 | 35% minus 50% | adaptive PixelPrune − adaptive resize | 160 | -0.09327810257995969 [-0.14418971000245362, -0.0446632561796951] | 0.00029997000299970003 | 0.019498050194980503 | 282.68103704980376 [198.98130630138837, 374.4647460406153] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | level | adaptive resize − fixed resize | 160 | 0.02142857142857143 [-0.014583333333333334, 0.06042410714285704] | 0.26447355264473554 | 1.0 | 17.60911843142594 [14.036551589528868, 21.220608377442716] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | 35% minus 50% | adaptive resize − fixed resize | 160 | 0.01674352818957772 [-0.02322551662174304, 0.05862239758816262] | 0.41605839416058393 | 1.0 | 4.363713068926245 [-1.4512783729207965, 10.731545213145345] | 0.15658434156584342 | 1.0 |
| Qwen3-VL-8B | 35 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.06428571428571428 [0.018750000000000003, 0.10982142857142857] | 0.0059994000599940004 | 0.26997300269973 | 15.080277156152988 [10.965342061783474, 19.19995038202643] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 35 | 35% minus 50% | adaptive PixelPrune − raw PixelPrune | 160 | 0.05178571428571429 [0.006250000000000002, 0.1] | 0.030596940305969402 | 1.0 | 5.987408762405266 [1.771236156599514, 10.296973047647384] | 0.0058994100589941 | 0.1120887911208879 |
| Qwen3-VL-8B | 25 | level | ClearExit − adaptive resize | 160 | -0.031934214275766384 [-0.08097491336315064, 0.01404975740771376] | 0.1860813918608139 | 1.0 | 535.2179470938381 [411.46234814322895, 674.7019591560314] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | 25% minus 50% | ClearExit − adaptive resize | 160 | -0.05524396270343934 [-0.11072937139282041, -0.0052382137666124534] | 0.04079592040795921 | 1.0 | 140.4042253749367 [111.90535527780156, 172.13548191472964] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | level | PreViT − adaptive resize | 160 | -0.05338705136667229 [-0.10423104303754879, -0.00600456552482812] | 0.0326967303269673 | 1.0 | 49.078584693756966 [36.62055092364426, 63.12559428291791] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | 25% minus 50% | PreViT − adaptive resize | 160 | -0.06484784146101193 [-0.12278339808522741, -0.007510458474663565] | 0.0287971202879712 | 1.0 | 25.944124418811043 [21.749156540608965, 30.701088619622112] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | level | adaptive PixelPrune − adaptive resize | 160 | -0.23056351600469246 [-0.2953766064919558, -0.16657890271493211] | 9.999000099990002e-05 | 0.007499250074992501 | 268.9325367564834 [200.8716215669861, 340.6842007258021] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | 25% minus 50% | adaptive PixelPrune − adaptive resize | 160 | -0.23590451443236543 [-0.30110505927130465, -0.1734356858753016] | 9.999000099990002e-05 | 0.007499250074992501 | 423.54733779397975 [293.85743197839645, 563.8960638940715] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | level | adaptive resize − fixed resize | 160 | 0.07291666666666667 [0.03125, 0.11666666666666668] | 0.0010998900109989002 | 0.06379362063793621 | 24.996767856168844 [21.845714813265147, 28.25886042424429] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | 25% minus 50% | adaptive resize − fixed resize | 160 | 0.06823162342767296 [0.02239829009433962, 0.11601580925707547] | 0.004399560043995601 | 0.21557844215578445 | 11.751362493669149 [5.947767854048606, 18.32679674290773] | 0.0005999400059994001 | 0.013798620137986202 |
| Qwen3-VL-8B | 25 | level | adaptive PixelPrune − raw PixelPrune | 160 | 0.16302083333333334 [0.11354166666666667, 0.21250000000000002] | 9.999000099990002e-05 | 0.007499250074992501 | 21.8829631189692 [16.506158720094675, 27.3732711027489] | 9.999000099990002e-05 | 0.007499250074992501 |
| Qwen3-VL-8B | 25 | 25% minus 50% | adaptive PixelPrune − raw PixelPrune | 160 | 0.15052083333333333 [0.10208333333333335, 0.19895833333333332] | 9.999000099990002e-05 | 0.007499250074992501 | 12.79009472522148 [7.149283364369978, 18.501597745897694] | 9.999000099990002e-05 | 0.007499250074992501 |

Across the 54 density-by-method score interactions, 0 pass the 0.05 Holm threshold. The group estimates and their signed intervals are reported above.


<a id="tail"></a>

## 7. Complete unseen high-resolution DocVQA tail

The tail comprises every eligible unseen high-N DocVQA image found after the frozen exclusions. The pooled bootstrap preserves panel and extra counts. The p95 contrast subtracts the two arm p95 values computed on the same resampled pages. Intervals describe sampling variability under this resampling scheme.

### Qwen4 50% on panel, extra and pooled tail images

| Subset | Arm | Scored n | Score | Score ci95 | E2E mean ms | E2e ttft ms ci95 | E2E p95 ms | P95 e2e ci95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| panel | clearexit_L5_matched_50 | 48 | 0.921625 | [0.843603153935185, 0.9824615350744766] | 2578.72 | [1969.6848022053266, 3271.1385542620956] | 7285.44 | [7216.94368000135, 7314.5697650503735] |
| panel | full | 48 | 0.921625 | [0.8424457465277777, 0.981503528834541] | 5030.55 | [3806.4211273191463, 6423.177070337961] | 14464.2 | [14393.789215699871, 14493.036125700337] |
| panel | naive_resize_adapt_50 | 48 | 0.922927 | [0.8433071658615137, 0.9828804347826088] | 1965.96 | [1533.016469694176, 2459.3277304580906] | 5312.08 | [5230.21802464973, 5356.355786800077] |
| panel | pixelprune_adapt_50 | 48 | 0.94097 | [0.87572265625, 0.990535858063032] | 1854.35 | [1584.1637837619207, 2152.5138878638213] | 3442.44 | [3106.0918496998506, 4864.448320949576] |
| panel | pixelprune_tau_50 | 48 | 0.94097 | [0.87572265625, 0.990535858063032] | 1851.73 | [1581.7724329771513, 2149.6932921848934] | 3429.42 | [3107.10103800011, 4866.529121550091] |
| panel | previt_grad_matched_50 | 48 | 0.900791 | [0.813694236865942, 0.9709203904991949] | 2068.65 | [1596.1479209879565, 2608.273787357706] | 5713.23 | [5666.283405349031, 5773.254271699852] |
| extra | clearexit_L5_matched_50 | 22 | 0.917355 | [0.8037190082644627, 1.0] | 1945.56 | [1327.6136611703146, 2772.847343727172] | 6982.35 | [1882.2201989987661, 7267.080485000406] |
| extra | full | 22 | 0.922249 | [0.812200956937799, 1.0] | 3767.98 | [2520.9749892147615, 5437.91211787939] | 13958 | [3643.783022000207, 14482.739962999403] |
| extra | naive_resize_adapt_50 | 22 | 0.913636 | [0.8, 1.0] | 1519.15 | [1069.9332971693925, 2114.5333725491164] | 5112.26 | [1513.3130480007821, 5337.710711999534] |
| extra | pixelprune_adapt_50 | 22 | 0.894628 | [0.7582644628099172, 1.0] | 1488.19 | [1211.0900368668438, 1833.3555399577417] | 2962.62 | [1892.9345174497935, 4067.8191150000202] |
| extra | pixelprune_tau_50 | 22 | 0.894628 | [0.7582644628099172, 1.0] | 1488.32 | [1211.6055513091105, 1833.0377449059017] | 2944.99 | [1888.9403661992214, 4078.734170001553] |
| extra | previt_grad_matched_50 | 22 | 0.917355 | [0.8037190082644627, 1.0] | 1578.87 | [1097.5809412237656, 2219.00767355999] | 5482.64 | [1560.3782110010798, 5677.002338999955] |
| pooled | clearexit_L5_matched_50 | 70 | 0.920283 | [0.8585423019009976, 0.9706930308519982] | 2379.72 | [1904.6711814082087, 2911.8317148761125] | 7270.51 | [7214.127157900748, 7295.672082999772] |
| pooled | full | 70 | 0.921821 | [0.8595319548872181, 0.9722459681813228] | 4633.75 | [3675.942206329542, 5704.791845159573] | 14463 | [14398.097870949277, 14482.739962999403] |
| pooled | naive_resize_adapt_50 | 70 | 0.920007 | [0.8574805037957213, 0.9705003450655625] | 1825.54 | [1485.1958037334878, 2204.1772885097444] | 5308.76 | [5231.8201766997845, 5337.710711999534] |
| pooled | pixelprune_adapt_50 | 70 | 0.926405 | [0.8652538380141253, 0.9759226868283545] | 1739.27 | [1529.7941114643108, 1966.4994124630891] | 3429.16 | [3057.129794250795, 4067.8191150000202] |
| pooled | pixelprune_tau_50 | 70 | 0.926405 | [0.8652538380141253, 0.9759226868283545] | 1737.52 | [1528.6058999519537, 1964.5250034455248] | 3425.71 | [3053.171997149729, 4078.734170001553] |
| pooled | previt_grad_matched_50 | 70 | 0.905997 | [0.8386875745027919, 0.9616468253968254] | 1914.72 | [1545.0747914798735, 2329.288594248842] | 5708.21 | [5661.1061022495505, 5757.856903999709] |

### Tail contrasts against adaptive resize

Holm adjustment uses the **High-N tail** family.

| Subset | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p | Δ E2E p95 ms [95% CI] | E2E p95 ms p | E2E p95 ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| panel | clearexit_L5_matched_50 − naive_resize_adapt_50 | 48 | -0.0013020833333333333 [-0.06380208333333333, 0.061197916666666664] | 0.8835116488351165 | 1.0 | 612.7559990626613 [435.8461832301212, 813.0880552583742] | 9.999000099990002e-05 | 0.0014998500149985003 | 1973.3576358999017 [1913.5425539928792, 2036.9088408502193] | 9.999000099990002e-05 | 0.0014998500149985003 |
| panel | full − naive_resize_adapt_50 | 48 | -0.0013020833333333333 [-0.00390625, 0.0] | 0.6279372062793721 | 1.0 | 3064.594110312593 [2269.3330584351525, 3964.100726595929] | 9.999000099990002e-05 | 0.0014998500149985003 | 9152.150460601251 [9111.484334999523, 9211.355182001307] | 9.999000099990002e-05 | 0.0014998500149985003 |
| panel | pixelprune_adapt_50 − naive_resize_adapt_50 | 48 | 0.018043154761904764 [-0.005766369047619045, 0.0625] | 0.6164383561643836 | 1.0 | -111.61245985414325 [-384.51750827032026, 131.64158172491557] | 0.4086591340865913 | 1.0 | -1869.638129200348 [-2160.706829650917, -413.96831150000435] | 0.019098090190980903 | 0.07639236076392361 |
| panel | pixelprune_tau_50 − naive_resize_adapt_50 | 48 | 0.018043154761904764 [-0.005766369047619045, 0.0625] | 0.6164383561643836 | 1.0 | -114.227126124869 [-387.0237633701346, 129.10271788168183] | 0.39846015398460155 | 1.0 | -1882.656702500526 [-2171.9150028000968, -411.8875108994889] | 0.019098090190980903 | 0.07639236076392361 |
| panel | previt_grad_matched_50 − naive_resize_adapt_50 | 48 | -0.022135416666666668 [-0.08854166666666667, 0.041666666666666664] | 0.49775022497750226 | 1.0 | 102.69145316675576 [61.263998681936016, 149.79807739747883] | 0.00019998000199980003 | 0.0021997800219978004 | 401.14746100080083 [372.9185003501698, 479.21609605086815] | 9.999000099990002e-05 | 0.0014998500149985003 |
| extra | clearexit_L5_matched_50 − naive_resize_adapt_50 | 22 | 0.003719008264462814 [0.0, 0.011157024793388442] | 0.6227377262273772 | 1.0 | 426.4033593177704 [256.02619785063536, 658.4676095359368] | 0.0004999500049995 | 0.003999600039996 | 1870.0913228492918 [373.59064200063585, 1937.4842809993424] | 9.999000099990002e-05 | 0.0014998500149985003 |
| extra | full − naive_resize_adapt_50 | 22 | 0.008612440191387561 [0.0, 0.025837320574162683] | 0.6227377262273772 | 1.0 | 2248.8268632722047 [1449.6177339984238, 3324.1706594108086] | 0.00019998000199980003 | 0.0021997800219978004 | 8845.705801548314 [2130.469973999425, 9145.432050998352] | 9.999000099990002e-05 | 0.0014998500149985003 |
| extra | pixelprune_adapt_50 − naive_resize_adapt_50 | 22 | -0.019008264462809912 [-0.06818181818181818, 0.011157024793388442] | 0.6044395560443956 | 1.0 | -30.963443454972797 [-353.1177793265153, 249.31496821468056] | 0.8396160383961604 | 1.0 | -2149.646580500665 [-2267.0341480006755, 542.0511774987062] | 0.3030696930306969 | 0.6061393860613938 |
| extra | pixelprune_tau_50 − naive_resize_adapt_50 | 22 | -0.019008264462809912 [-0.06818181818181818, 0.011157024793388442] | 0.6044395560443956 | 1.0 | -30.831167045603664 [-354.47739857115306, 249.86064117031998] | 0.8406159384061593 | 1.0 | -2167.276960051366 [-2285.941736001405, 548.3952470985059] | 0.30586941305869414 | 0.6061393860613938 |
| extra | previt_grad_matched_50 − naive_resize_adapt_50 | 22 | 0.003719008264462814 [0.0, 0.011157024793388442] | 0.6227377262273772 | 1.0 | 59.71567459048608 [26.63649003953982, 106.6943695961134] | 0.0081991800819918 | 0.057394260573942604 | 370.37856654906045 [29.60232189952876, 386.1901059990487] | 9.999000099990002e-05 | 0.0014998500149985003 |
| pooled | clearexit_L5_matched_50 − naive_resize_adapt_50 | 70 | 0.00027597402597402877 [-0.042305194805194804, 0.04285714285714286] | 0.9565043495650435 | 1.0 | 554.1880265714099 [417.98307592498986, 707.325058095195] | 9.999000099990002e-05 | 0.0014998500149985003 | 1961.7441887004588 [1913.7043965997236, 2017.6785792504688] | 9.999000099990002e-05 | 0.0014998500149985003 |
| pooled | full − naive_resize_adapt_50 | 70 | 0.0018139097744360906 [-0.0026785714285714286, 0.0081203007518797] | 0.6113388661133886 | 1.0 | 2808.210118385614 [2191.5888796613926, 3501.4181181019558] | 9.999000099990002e-05 | 0.0014998500149985003 | 9154.210264201402 [9112.004505997902, 9197.870231349953] | 9.999000099990002e-05 | 0.0014998500149985003 |
| pooled | pixelprune_adapt_50 − naive_resize_adapt_50 | 70 | 0.006398423005565864 [-0.021152597402597402, 0.043005565862708726] | 0.7179282071792821 | 1.0 | -86.26562612868968 [-292.7552740887606, 106.5043143460944] | 0.406959304069593 | 1.0 | -1879.598538400433 [-2187.323310249031, -1084.9568391490643] | 0.005599440055994401 | 0.033596640335966405 |
| pooled | pixelprune_tau_50 − naive_resize_adapt_50 | 70 | 0.006398423005565864 [-0.021152597402597402, 0.043005565862708726] | 0.7179282071792821 | 1.0 | -88.01696755709989 [-294.39886625094687, 104.82995353307255] | 0.3975602439756024 | 1.0 | -1883.0538735003302 [-2197.271921800894, -1088.5182340489714] | 0.005599440055994401 | 0.033596640335966405 |
| pooled | previt_grad_matched_50 − naive_resize_adapt_50 | 70 | -0.014009740259740259 [-0.05982142857142857, 0.03001623376623377] | 0.6304369563043696 | 1.0 | 89.18477989992815 [58.23226590990479, 124.62098918282793] | 0.00019998000199980003 | 0.0021997800219978004 | 399.4493803505975 [354.46918969983017, 460.63405480090296] | 9.999000099990002e-05 | 0.0014998500149985003 |


<a id="diagnostics"></a>

## 8. Controlled diagnostics, attribution and live controller

### Qwen4 resize factorial at 50%

| Native N | Arm | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN | Mean K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 257–512 | resize_floor0_snap0 | 64 | 0.793899 | 110.648 | 113.842 | 8551.11 | 0.50487 | 0.50537 | 203.672 |
| 257–512 | resize_floor0_snap1 | 64 | 0.796875 | 112.463 | 116.014 | 8554.14 | 0.544872 | 0.542279 | 218.547 |
| 257–512 | resize_floor1_snap0 | 64 | 0.84375 | 113.991 | 116.272 | 8558.53 | 0.664195 | 0.647695 | 261.031 |
| 257–512 | resize_floor1_snap1 | 64 | 0.84375 | 114.032 | 116.119 | 8558.53 | 0.664195 | 0.647695 | 261.031 |
| 513–1024 | resize_floor0_snap0 | 64 | 0.828125 | 140.567 | 195.341 | 8624.51 | 0.50287 | 0.502647 | 364.906 |
| 513–1024 | resize_floor0_snap1 | 64 | 0.817708 | 142.435 | 195.968 | 8629.52 | 0.51861 | 0.516723 | 375.125 |
| 513–1024 | resize_floor1_snap0 | 64 | 0.828125 | 140.895 | 198.14 | 8624.51 | 0.50287 | 0.502647 | 364.906 |
| 513–1024 | resize_floor1_snap1 | 64 | 0.817708 | 142.309 | 195.667 | 8629.52 | 0.51861 | 0.516723 | 375.125 |

### Floor and Snap32 simple, marginal and interaction effects

Holm adjustment uses the **Floor × Snap32** family.

| Native N | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 257–512 | Floor on − off, snap=0 | 64 | 0.04985119047619048 [-0.012648809523809524, 0.11235119047619048] | 0.10998900109989002 | 1.0 | 3.3428333437939273 [2.6917797315924474, 3.9592840734584906] | 9.999000099990002e-05 | 0.0013998600139986002 |
| 257–512 | Floor on − off, snap=1 | 64 | 0.046875 [-0.015625, 0.109375] | 0.20177982201779823 | 1.0 | 1.568274859465646 [1.0240814961640865, 2.1277534741813042] | 9.999000099990002e-05 | 0.0013998600139986002 |
| 257–512 | Floor marginal main effect | 64 | 0.04836309523809524 [-0.014136904761904762, 0.11086309523809523] | 0.1161883811618838 | 1.0 | 2.4555541016297866 [1.9930232102176149, 2.9148523957026384] | 9.999000099990002e-05 | 0.0013998600139986002 |
| 257–512 | Snap32 on − off, floor=0 | 64 | 0.002976190476190476 [-0.012648809523809524, 0.03422619047619048] | 0.6239376062393761 | 1.0 | 1.8150362655262597 [1.211567964934801, 2.335861808177952] | 9.999000099990002e-05 | 0.0013998600139986002 |
| 257–512 | Snap32 on − off, floor=1 | 64 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0.0404777811979784 [-0.339024064138016, 0.48416269329933925] | 0.8463153684631537 | 1.0 |
| 257–512 | Snap32 marginal main effect | 64 | 0.001488095238095238 [-0.006324404761904762, 0.01711309523809524] | 0.6239376062393761 | 1.0 | 0.9277570233621191 [0.5804682999997368, 1.2593799759915925] | 9.999000099990002e-05 | 0.0013998600139986002 |
| 257–512 | Floor × Snap32 interaction | 64 | -0.002976190476190476 [-0.03422619047619048, 0.012648809523809524] | 0.6239376062393761 | 1.0 | -1.7745584843282813 [-2.45070871949693, -1.0147482839037996] | 9.999000099990002e-05 | 0.0013998600139986002 |
| 513–1024 | Floor on − off, snap=0 | 64 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0.327726593781108 [-0.2792392307952696, 0.9626028961420724] | 0.3093690630936906 | 1.0 |
| 513–1024 | Floor on − off, snap=1 | 64 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | -0.12547287514053096 [-1.0244323468953098, 0.7435498194688248] | 0.7771222877712228 | 1.0 |
| 513–1024 | Floor marginal main effect | 64 | 4.336808689942018e-19 [0.0, 1.3010426069826053e-18] | 1.0 | 1.0 | 0.10112685932028853 [-0.3786778606492902, 0.5865181263494889] | 0.673032696730327 | 1.0 |
| 513–1024 | Snap32 on − off, floor=0 | 64 | -0.010416666666666668 [-0.03125, 0.0] | 0.6299370062993701 | 1.0 | 1.8671962188818725 [0.7135233188400036, 3.230446680738197] | 0.0059994000599940004 | 0.047995200479952004 |
| 513–1024 | Snap32 on − off, floor=1 | 64 | -0.010416666666666668 [-0.03125, 0.0] | 0.6299370062993701 | 1.0 | 1.4139967499602335 [0.07433812489452409, 3.0293308097789406] | 0.0580941905809419 | 0.34856514348565143 |
| 513–1024 | Snap32 marginal main effect | 64 | -0.010416666666666668 [-0.03125, 0.0] | 0.6299370062993701 | 1.0 | 1.640596484421053 [0.5506930417404021, 3.0257054696587455] | 0.012598740125987402 | 0.08819118088191182 |
| 513–1024 | Floor × Snap32 interaction | 64 | 8.673617379884035e-19 [0.0, 2.6020852139652106e-18] | 1.0 | 1.0 | -0.453199468921639 [-1.6529792401108523, 0.708114296704565] | 0.45585441455854414 | 1.0 |

### Pre- and post-merger GeoPrune on 80 exact K matches

| Arm | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN | Selector ms | Mean K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| geoprune_pre_merger_matched_50 | 80 | 0.915614 | 2879.85 | 11863.1 | 11737.6 | 0.507551 | 0.503279 | 18.148 | 2955.69 |
| geoprune_post_merger_matched_50 | 80 | 0.890727 | 2941.09 | 11961.9 | 11737.6 | 0.507551 | 0.503279 | 90.9113 | 2955.69 |

### Pre-merger minus post-merger at matched K

Holm adjustment uses the **GeoPrune location** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p | Δ Selector ms [95% CI] | Selector ms p | Selector ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| geoprune_pre_merger_matched_50 − geoprune_post_merger_matched_50 | 80 | 0.024886950904392764 [-0.007726098191214471, 0.06559245801033575] | 0.18768123187681232 | 0.18768123187681232 | -61.24501186236557 [-67.41054773124915, -53.240846282005236] | 9.999000099990002e-05 | 9.999000099990002e-05 | -72.76327569057466 [-75.55452266539214, -69.46946758753853] | 9.999000099990002e-05 | 9.999000099990002e-05 |

PixelPrune donor scores and clocks come from the same model’s matrix, joined on prompt, RGB hash and references. All replay requests used the donor’s realized K as their requested target. The resize grid can round that target. Exact realized K is counted separately.

### PixelPrune and its two K replays on the same pages

| Model | Donor | Arm | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN | Mean K | Exact realized K | Max abs K error | Mean abs K error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | pixelprune_tau0 | pixelprune_tau0 | 32 | 0.854167 | 629.782 | 2193.47 | 10313.1 | 0.838846 | 0.801277 | 1341.19 | 32 | 0 | 0 |
| Qwen3-VL-4B | pixelprune_tau0 | clearexit_L5_at_pixelprune_tau0 | 32 | 0.822917 | 636.136 | 2124.21 | 10313.2 | 0.838846 | 0.801277 | 1341.19 | 32 | 0 | 0 |
| Qwen3-VL-4B | pixelprune_tau0 | naive_resize_at_pixelprune_tau0 | 32 | 0.854167 | 607.814 | 2116.16 | 10506.1 | 0.838983 | 0.801893 | 1342.22 | 14 | 19 | 2.59375 |
| Qwen3-VL-4B | pixelprune_tau_50 | pixelprune_tau_50 | 32 | 0.791667 | 439.51 | 1345.32 | 9442.42 | 0.504249 | 0.381147 | 637.969 | 32 | 0 | 0 |
| Qwen3-VL-4B | pixelprune_tau_50 | clearexit_L5_at_pixelprune_tau_50 | 32 | 0.760417 | 369.975 | 1183.81 | 9592.85 | 0.504249 | 0.381147 | 637.969 | 32 | 0 | 0 |
| Qwen3-VL-4B | pixelprune_tau_50 | naive_resize_at_pixelprune_tau_50 | 32 | 0.791667 | 283.319 | 871.665 | 9443.73 | 0.504232 | 0.381128 | 637.938 | 7 | 23 | 4.34375 |
| Qwen3-VL-8B | pixelprune_tau0 | pixelprune_tau0 | 32 | 0.875 | 945.253 | 3288.57 | 18840.7 | 0.838846 | 0.801277 | 1341.19 | 32 | 0 | 0 |
| Qwen3-VL-8B | pixelprune_tau0 | clearexit_L8_at_pixelprune_tau0 | 32 | 0.875 | 976.209 | 3245.34 | 18840.7 | 0.838846 | 0.801277 | 1341.19 | 32 | 0 | 0 |
| Qwen3-VL-8B | pixelprune_tau0 | naive_resize_at_pixelprune_tau0 | 32 | 0.875 | 932.007 | 3246.48 | 19123.4 | 0.838983 | 0.801893 | 1342.22 | 14 | 19 | 2.59375 |
| Qwen3-VL-8B | pixelprune_tau_50 | pixelprune_tau_50 | 32 | 0.833333 | 579.449 | 1752.24 | 17789.8 | 0.504249 | 0.381147 | 637.969 | 32 | 0 | 0 |
| Qwen3-VL-8B | pixelprune_tau_50 | clearexit_L8_at_pixelprune_tau_50 | 32 | 0.822917 | 576.315 | 1890.05 | 17969.5 | 0.504249 | 0.381147 | 637.969 | 32 | 0 | 0 |
| Qwen3-VL-8B | pixelprune_tau_50 | naive_resize_at_pixelprune_tau_50 | 32 | 0.885417 | 421.746 | 1355.18 | 17872.8 | 0.504232 | 0.381128 | 637.938 | 7 | 23 | 4.34375 |

### PixelPrune K replay contrasts

Holm adjustment uses the **PixelPrune K replay** family.

| Model | Donor | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | pixelprune_tau0 | pixelprune_tau0 − clearexit_L5_at_pixelprune_tau0 | 32 | 0.03125 [0.0, 0.09375] | 0.6089391060893911 | 1.0 | -6.3545753124572 [-23.815716338376447, 9.564503192788] | 0.45725427457254275 | 0.9145085491450855 |
| Qwen3-VL-4B | pixelprune_tau0 | pixelprune_tau0 − naive_resize_at_pixelprune_tau0 | 32 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 21.96765712500337 [13.385235500948411, 31.20974926387916] | 9.999000099990002e-05 | 0.0011998800119988001 |
| Qwen3-VL-4B | pixelprune_tau0 | clearexit_L5_at_pixelprune_tau0 − naive_resize_at_pixelprune_tau0 | 32 | -0.03125 [-0.09375, 0.0] | 0.6089391060893911 | 1.0 | 28.32223243746057 [8.89953806296262, 50.5582806325435] | 0.007499250074992501 | 0.0374962503749625 |
| Qwen3-VL-4B | pixelprune_tau_50 | pixelprune_tau_50 − clearexit_L5_at_pixelprune_tau_50 | 32 | 0.03125 [-0.0625, 0.125] | 0.7572242775722428 | 1.0 | 69.53570156245803 [57.535592434963334, 82.87356655884892] | 9.999000099990002e-05 | 0.0011998800119988001 |
| Qwen3-VL-4B | pixelprune_tau_50 | pixelprune_tau_50 − naive_resize_at_pixelprune_tau_50 | 32 | 0.0 [-0.07291666666666666, 0.0625] | 1.0 | 1.0 | 156.19100656253693 [122.49519108749318, 196.7400316920937] | 9.999000099990002e-05 | 0.0011998800119988001 |
| Qwen3-VL-4B | pixelprune_tau_50 | clearexit_L5_at_pixelprune_tau_50 − naive_resize_at_pixelprune_tau_50 | 32 | -0.03125 [-0.125, 0.052083333333333336] | 0.5724427557244276 | 1.0 | 86.6553050000789 [55.792588629790885, 122.50773710096041] | 9.999000099990002e-05 | 0.0011998800119988001 |
| Qwen3-VL-8B | pixelprune_tau0 | pixelprune_tau0 − clearexit_L8_at_pixelprune_tau0 | 32 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | -30.95554449953397 [-65.60133767106606, -1.0725429407855815] | 0.058394160583941604 | 0.17518248175182483 |
| Qwen3-VL-8B | pixelprune_tau0 | pixelprune_tau0 − naive_resize_at_pixelprune_tau0 | 32 | 0.0 [-0.0625, 0.09375] | 1.0 | 1.0 | 13.245779812450564 [7.679422188530793, 19.130216209957496] | 9.999000099990002e-05 | 0.0011998800119988001 |
| Qwen3-VL-8B | pixelprune_tau0 | clearexit_L8_at_pixelprune_tau0 − naive_resize_at_pixelprune_tau0 | 32 | 0.0 [-0.0625, 0.09375] | 1.0 | 1.0 | 44.201324311984536 [12.060138708844192, 82.66703157403299] | 0.014798520147985201 | 0.059194080591940805 |
| Qwen3-VL-8B | pixelprune_tau_50 | pixelprune_tau_50 − clearexit_L8_at_pixelprune_tau_50 | 32 | 0.010416666666666664 [-0.10416666666666667, 0.125] | 0.9066093390660934 | 1.0 | 3.133583406508933 [-27.00964185761876, 30.60468369610163] | 0.8278172182781722 | 0.9145085491450855 |
| Qwen3-VL-8B | pixelprune_tau_50 | pixelprune_tau_50 − naive_resize_at_pixelprune_tau_50 | 32 | -0.052083333333333336 [-0.125, 0.0] | 0.22507749225077492 | 1.0 | 157.7024659687254 [125.40416033182993, 196.03290981761177] | 9.999000099990002e-05 | 0.0011998800119988001 |
| Qwen3-VL-8B | pixelprune_tau_50 | clearexit_L8_at_pixelprune_tau_50 − naive_resize_at_pixelprune_tau_50 | 32 | -0.0625 [-0.15625, 0.0] | 0.24687531246875313 | 1.0 | 154.56888256221646 [102.64473345812064, 214.83653570051612] | 9.999000099990002e-05 | 0.0011998800119988001 |

Attribution effects average the other factors with equal weights on each page before bootstrapping. The solve histogram gives measured eigensolve calls per request and their page counts.

### InternVL3 residual, Sobel and anchor interventions

| Residual | Sobel | Anchors | Scored n | Score | Score ci95 | Selector ms | Selector ms ci95 | E2E mean ms | E2e ttft ms ci95 | Eigensolve histogram | Pages with expected calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| absent | 0 | 0 | 96 | 0.648274 | [0.5565564989924737, 0.7393861607142858] | 0.824939 | [0.7618984049380136, 0.886656274603835] | 710.085 | [671.5909288101738, 747.9443676782915] | 0=96 | 96 |
| absent | 0 | 1 | 96 | 0.679732 | [0.587875723623519, 0.7686972711164223] | 1.97 | [1.8678566435196746, 2.065803607692942] | 710.918 | [672.3292915191792, 748.5650546718806] | 0=96 | 96 |
| absent | 1 | 0 | 96 | 0.868375 | [0.8035728242863218, 0.9273946525675831] | 1.98485 | [1.891551070623488, 2.0734398757437402] | 710.505 | [671.9566156602075, 748.4234871140434] | 0=96 | 96 |
| absent | 1 | 1 | 96 | 0.857091 | [0.7887936116681521, 0.9197586387774807] | 3.41056 | [3.2905807222550107, 3.5259735932030405] | 710.673 | [672.2489452716777, 748.3633302369261] | 0=96 | 96 |
| cached_L5 | 0 | 0 | 96 | 0.868469 | [0.8034676090459919, 0.9284804738058717] | 22.7748 | [21.973788179216594, 23.547367307237195] | 721.953 | [683.3884474842406, 759.8443015381723] | 1=96 | 96 |
| cached_L5 | 0 | 1 | 96 | 0.836669 | [0.7628447282375643, 0.903512172506313] | 24.4736 | [23.688366665233236, 25.237902090259983] | 722.436 | [683.8070995527431, 760.2156689006534] | 1=96 | 96 |
| cached_L5 | 1 | 0 | 96 | 0.857404 | [0.7899282390786296, 0.9194349530677656] | 23.9952 | [23.21668568436289, 24.737790224968922] | 723.013 | [684.579573136847, 760.8984926512273] | 1=96 | 96 |
| cached_L5 | 1 | 1 | 96 | 0.853772 | [0.7858862058080808, 0.9175741792929292] | 25.3933 | [24.611384753254242, 26.145533366571176] | 722.853 | [684.4613113813409, 760.6750572388705] | 1=96 | 96 |
| recomputed | 0 | 0 | 96 | 0.828451 | [0.7564419759995747, 0.8971314030298405] | 45.8244 | [44.650389691938955, 46.96663544674714] | 736.552 | [698.0702186464504, 774.4261469337184] | 2=96 | 96 |
| recomputed | 0 | 1 | 96 | 0.814984 | [0.7432241478009493, 0.8817425623616956] | 47.1305 | [45.85698450058699, 48.3668664239347] | 736.822 | [698.31899294277, 774.5141085057053] | 2=96 | 96 |
| recomputed | 1 | 0 | 96 | 0.865706 | [0.7999291188453188, 0.9260132940017595] | 46.6167 | [45.432533159852035, 47.72977195878824] | 736.605 | [698.0506747629025, 774.4855717896519] | 2=96 | 96 |
| recomputed | 1 | 1 | 96 | 0.850516 | [0.7790886687997537, 0.9156829665314703] | 47.9961 | [46.76907113591831, 49.17907955770691] | 738.285 | [699.6261550365986, 776.0191810902792] | 2=96 | 96 |

### Marginal attribution effects

Holm adjustment uses the **Attribution main effects** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p | Δ Selector ms [95% CI] | Selector ms p | Selector ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cached_L5 − absent | 96 | 0.09071038494822796 [0.03997223287370407, 0.1425992452111678] | 0.0005999400059994001 | 0.0023997600239976003 | 12.018662479287437 [11.486868749298058, 12.56765532716102] | 9.999000099990002e-05 | 0.0004999500049995 | 22.111645384284202 [21.427834979051354, 22.768261960446154] | 9.999000099990002e-05 | 0.0004999500049995 |
| recomputed − absent | 96 | 0.07654601501030942 [0.028387777302677334, 0.1271837659601115] | 0.001999800019998 | 0.0059994000599940004 | 26.52101156258387 [25.897409219108646, 27.144323141085284] | 9.999000099990002e-05 | 0.0004999500049995 | 44.844366878872584 [43.71960909465997, 45.9190740223455] | 9.999000099990002e-05 | 0.0004999500049995 |
| recomputed − cached_L5 | 96 | -0.014164369937918525 [-0.055175063119316275, 0.02631134202992992] | 0.4884511548845116 | 0.7409259074092591 | 14.502349083296432 [13.875724500889673, 15.130936323634] | 9.999000099990002e-05 | 0.0004999500049995 | 22.73272149458838 [22.242593458535456, 23.199420463371887] | 9.999000099990002e-05 | 0.0004999500049995 |
| Sobel on − off | 96 | 0.07938088892295599 [0.04131832115730225, 0.1174100296951443] | 0.00019998000199980003 | 0.000999900009999 | 0.5281934131712848 [0.12070681797066138, 0.9256910169196052] | 0.0122987701229877 | 0.0131986801319868 | 1.0664044153074632 [0.9515334031327963, 1.1795086297782185] | 9.999000099990002e-05 | 0.0004999500049995 |
| Anchors on − off | 96 | -0.007319086761426938 [-0.02365822028197063, 0.008223153856451206] | 0.37046295370462956 | 0.7409259074092591 | 0.5459086284121084 [0.14896221518756947, 0.9540882189846728] | 0.0065993400659934 | 0.0131986801319868 | 1.3921938276616856 [1.2588816479078053, 1.5209035114168523] | 9.999000099990002e-05 | 0.0004999500049995 |

The frozen controller dispatches live. Some matrix/controller pairs share one physical timing observation. Best fixed is selected on this panel, separately for score and mean E2E, among policies with complete coverage. Both the budget-specific policy set and the controller’s constant branches are shown. All candidate contrasts enter the Holm family, including comparisons on the full-completer subset. Rankings are descriptive.

### Frozen controller observations

| Model | Budget % | Scored n | Score | E2E mean ms | E2E p95 ms | Peak MiB | Mean K/N | ΣK/ΣN | Branch counts | Shared |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | 160 | 0.864682 | 983.94 | 7186.83 | 11050.2 | 0.594939 | 0.507918 | clearexit=49, full=24, resize=87 | 129 |
| Qwen3-VL-4B | 35 | 160 | 0.842456 | 813.192 | 5655.66 | 11050.2 | 0.491924 | 0.361614 | clearexit=101, full=24, resize=35 | 136 |
| Qwen3-VL-4B | 25 | 160 | 0.834774 | 692.911 | 4861.62 | 11050.2 | 0.434817 | 0.267359 | clearexit=85, full=24, resize=51 | 136 |
| InternVL3-8B | 50 | 160 | 0.83518 | 640.557 | 1112.15 | 15554.8 | 0.541289 | 0.530918 | clearexit=157, full=3 | 160 |
| InternVL3-8B | 35 | 160 | 0.708593 | 485.155 | 804.156 | 15554.4 | 0.33769 | 0.336665 | clearexit=157, full=3 | 157 |
| InternVL3-8B | 25 | 160 | 0.638801 | 429.111 | 800.954 | 15504.1 | 0.260265 | 0.264834 | clearexit=157, full=3 | 157 |
| Qwen3-VL-8B | 50 | 160 | 0.884135 | 1542.84 | 11008.6 | 19581.9 | 0.594939 | 0.507918 | clearexit=49, full=24, resize=87 | 160 |
| Qwen3-VL-8B | 35 | 160 | 0.87878 | 1296.56 | 8949.5 | 19581.9 | 0.491924 | 0.361614 | clearexit=101, full=24, resize=35 | 136 |
| Qwen3-VL-8B | 25 | 160 | 0.853681 | 1113.25 | 7796.95 | 19581.9 | 0.434817 | 0.267359 | clearexit=85, full=24, resize=51 | 136 |

### Observed best fixed policies

| Model | Budget % | Candidate set | Criterion | Best fixed | Scored n | Live score | Fixed score | Score delta | Live e2e ms | Fixed e2e ms | E2e delta ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | budget-specific policies | highest score | clearexit_L5_matched_50 | 160 | 0.864682 | 0.881349 | -0.0166667 | 983.94 | 1019.57 | -35.6343 |
| Qwen3-VL-4B | 50 | budget-specific policies | fastest mean E2E | naive_resize_50 | 160 | 0.864682 | 0.849715 | 0.0149665 | 983.94 | 793.33 | 190.61 |
| Qwen3-VL-4B | 50 | controller branches | highest score | clearexit_L5_matched_50 | 160 | 0.864682 | 0.881349 | -0.0166667 | 983.94 | 1019.57 | -35.6343 |
| Qwen3-VL-4B | 50 | controller branches | fastest mean E2E | naive_resize_adapt_50 | 160 | 0.864682 | 0.865072 | -0.000390625 | 983.94 | 798.786 | 185.154 |
| Qwen3-VL-4B | 35 | budget-specific policies | highest score | naive_resize_adapt_35 | 160 | 0.842456 | 0.875667 | -0.0332114 | 813.192 | 545.721 | 267.471 |
| Qwen3-VL-4B | 35 | budget-specific policies | fastest mean E2E | naive_resize_35 | 160 | 0.842456 | 0.82775 | 0.0147053 | 813.192 | 539.597 | 273.595 |
| Qwen3-VL-4B | 35 | controller branches | highest score | full | 160 | 0.842456 | 0.877182 | -0.0347263 | 813.192 | 1927.83 | -1114.64 |
| Qwen3-VL-4B | 35 | controller branches | fastest mean E2E | naive_resize_adapt_35 | 160 | 0.842456 | 0.875667 | -0.0332114 | 813.192 | 545.721 | 267.471 |
| Qwen3-VL-4B | 25 | budget-specific policies | highest score | naive_resize_adapt_25 | 160 | 0.834774 | 0.890089 | -0.0553152 | 692.911 | 396.541 | 296.37 |
| Qwen3-VL-4B | 25 | budget-specific policies | fastest mean E2E | naive_resize_25 | 160 | 0.834774 | 0.817173 | 0.0176015 | 692.911 | 392.509 | 300.402 |
| Qwen3-VL-4B | 25 | controller branches | highest score | naive_resize_adapt_25 | 160 | 0.834774 | 0.890089 | -0.0553152 | 692.911 | 396.541 | 296.37 |
| Qwen3-VL-4B | 25 | controller branches | fastest mean E2E | naive_resize_adapt_25 | 160 | 0.834774 | 0.890089 | -0.0553152 | 692.911 | 396.541 | 296.37 |
| InternVL3-8B | 50 | budget-specific policies | highest score | internvl_resize_adapt_50 | 160 | 0.83518 | 0.859932 | -0.0247516 | 640.557 | 575.403 | 65.1535 |
| InternVL3-8B | 50 | budget-specific policies | highest score | internvl_resize_50 | 160 | 0.83518 | 0.859932 | -0.0247516 | 640.557 | 575.995 | 64.5612 |
| InternVL3-8B | 50 | budget-specific policies | fastest mean E2E | internvl_resize_adapt_50 | 160 | 0.83518 | 0.859932 | -0.0247516 | 640.557 | 575.403 | 65.1535 |
| InternVL3-8B | 50 | controller branches | highest score | full | 160 | 0.83518 | 0.881851 | -0.046671 | 640.557 | 1060.08 | -419.52 |
| InternVL3-8B | 50 | controller branches | fastest mean E2E | internvl_resize_adapt_50 | 160 | 0.83518 | 0.859932 | -0.0247516 | 640.557 | 575.403 | 65.1535 |
| InternVL3-8B | 35 | budget-specific policies | highest score | internvl_resize_adapt_35 | 160 | 0.708593 | 0.806986 | -0.0983935 | 485.155 | 396.036 | 89.1193 |
| InternVL3-8B | 35 | budget-specific policies | highest score | internvl_resize_35 | 160 | 0.708593 | 0.806986 | -0.0983935 | 485.155 | 395.876 | 89.2792 |
| InternVL3-8B | 35 | budget-specific policies | fastest mean E2E | internvl_resize_35 | 160 | 0.708593 | 0.806986 | -0.0983935 | 485.155 | 395.876 | 89.2792 |
| InternVL3-8B | 35 | controller branches | highest score | full | 160 | 0.708593 | 0.881851 | -0.173258 | 485.155 | 1060.08 | -574.921 |
| InternVL3-8B | 35 | controller branches | fastest mean E2E | internvl_resize_adapt_35 | 160 | 0.708593 | 0.806986 | -0.0983935 | 485.155 | 396.036 | 89.1193 |
| InternVL3-8B | 25 | budget-specific policies | highest score | internvl_resize_adapt_25 | 160 | 0.638801 | 0.760443 | -0.121642 | 429.111 | 330.687 | 98.4241 |
| InternVL3-8B | 25 | budget-specific policies | highest score | internvl_resize_25 | 160 | 0.638801 | 0.760443 | -0.121642 | 429.111 | 330.733 | 98.379 |
| InternVL3-8B | 25 | budget-specific policies | fastest mean E2E | internvl_resize_adapt_25 | 160 | 0.638801 | 0.760443 | -0.121642 | 429.111 | 330.687 | 98.4241 |
| InternVL3-8B | 25 | controller branches | highest score | full | 160 | 0.638801 | 0.881851 | -0.24305 | 429.111 | 1060.08 | -630.965 |
| InternVL3-8B | 25 | controller branches | fastest mean E2E | internvl_resize_adapt_25 | 160 | 0.638801 | 0.760443 | -0.121642 | 429.111 | 330.687 | 98.4241 |
| Qwen3-VL-8B | 50 | budget-specific policies | highest score | clearexit_L8_matched_50 | 160 | 0.884135 | 0.915906 | -0.0317708 | 1542.84 | 1607.19 | -64.3526 |
| Qwen3-VL-8B | 50 | budget-specific policies | fastest mean E2E | pixelprune_tau_50 | 160 | 0.884135 | 0.885437 | -0.00130208 | 1542.84 | 1048.67 | 494.169 |
| Qwen3-VL-8B | 50 | controller branches | highest score | clearexit_L8_matched_50 | 160 | 0.884135 | 0.915906 | -0.0317708 | 1542.84 | 1607.19 | -64.3526 |
| Qwen3-VL-8B | 50 | controller branches | fastest mean E2E | naive_resize_adapt_50 | 160 | 0.884135 | 0.892596 | -0.00846108 | 1542.84 | 1212.37 | 330.461 |
| Qwen3-VL-8B | 35 | budget-specific policies | highest score | clearexit_L8_matched_35 | 160 | 0.87878 | 0.89128 | -0.0125 | 1296.56 | 1302.94 | -6.3871 |
| Qwen3-VL-8B | 35 | budget-specific policies | fastest mean E2E | naive_resize_35 | 160 | 0.87878 | 0.866933 | 0.0118471 | 1296.56 | 795.5 | 501.056 |
| Qwen3-VL-8B | 35 | controller branches | highest score | clearexit_L8_matched_35 | 160 | 0.87878 | 0.89128 | -0.0125 | 1296.56 | 1302.94 | -6.3871 |
| Qwen3-VL-8B | 35 | controller branches | fastest mean E2E | naive_resize_adapt_35 | 160 | 0.87878 | 0.888362 | -0.00958143 | 1296.56 | 813.109 | 483.446 |
| Qwen3-VL-8B | 25 | budget-specific policies | highest score | naive_resize_adapt_25 | 160 | 0.853681 | 0.896032 | -0.0423509 | 1113.25 | 590.365 | 522.888 |
| Qwen3-VL-8B | 25 | budget-specific policies | fastest mean E2E | naive_resize_25 | 160 | 0.853681 | 0.823115 | 0.0305658 | 1113.25 | 565.368 | 547.885 |
| Qwen3-VL-8B | 25 | controller branches | highest score | naive_resize_adapt_25 | 160 | 0.853681 | 0.896032 | -0.0423509 | 1113.25 | 590.365 | 522.888 |
| Qwen3-VL-8B | 25 | controller branches | fastest mean E2E | naive_resize_adapt_25 | 160 | 0.853681 | 0.896032 | -0.0423509 | 1113.25 | 590.365 | 522.888 |

### Live controller versus each fixed policy

Holm adjustment uses the **Live controller versus fixed** family.

| Model | Budget % | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ E2E ms [95% CI] | E2E ms p | E2E ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | controller_50 − naive_resize_adapt_50 | 160 | -0.000390625 [-0.019140624999999998, 0.018359374999999997] | 0.8835116488351165 | 1.0 | 185.153747537575 [132.03880535505812, 245.12264043246873] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 50 | controller_50 − naive_resize_50 | 160 | 0.014966517857142859 [-0.030208333333333337, 0.059967168898809514] | 0.5047495250474953 | 1.0 | 190.6099196563133 [137.3500157035066, 251.39529841148507] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 50 | controller_50 − clearexit_L5_matched_50 | 160 | -0.01666666666666667 [-0.052083333333333336, 0.018749999999999996] | 0.3722627737226277 | 1.0 | -35.63434219994406 [-39.483991261647446, -31.725806492935504] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 50 | controller_50 − previt_grad_matched_50 | 160 | -0.009270833333333334 [-0.04791666666666667, 0.02833333333333333] | 0.6307369263073692 | 1.0 | 152.4168779251056 [111.80860446176453, 198.5216411348813] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 50 | controller_50 − pixelprune_adapt_50 | 160 | -0.00455357142857143 [-0.04875000000000001, 0.03958407738095237] | 0.8465153484651535 | 1.0 | 152.69379716255287 [29.7730701572967, 292.0624741911464] | 0.0230976902309769 | 0.3233676632336766 |
| Qwen3-VL-4B | 50 | controller_50 − pixelprune_tau_50 | 160 | 0.014196428571428565 [-0.03416666666666667, 0.06249999999999999] | 0.5763423657634237 | 1.0 | 151.89964886252199 [29.148185185952407, 290.4513767623715] | 0.023697630236976304 | 0.3233676632336766 |
| Qwen3-VL-4B | 50 | controller_50 − pixelprune_tau0 | 160 | -0.02330357142857143 [-0.05788690476190476, 0.00923511904761892] | 0.1723827617238276 | 1.0 | 16.598661556227512 [-170.4908295638208, 223.03845448706016] | 0.8657134286571343 | 1.0 |
| Qwen3-VL-4B | 50 | controller_50 − full | 160 | -0.012500000000000006 [-0.04583333333333334, 0.020833333333333332] | 0.49225077492250774 | 1.0 | -943.8899887687255 [-1155.1946215447786, -755.3061378006241] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 35 | controller_35 − naive_resize_adapt_35 | 160 | -0.03321138129307287 [-0.06555466048048418, -0.004699604743083017] | 0.033096690330966905 | 1.0 | 267.4710535875761 [203.23618656022646, 340.0667052467791] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 35 | controller_35 − naive_resize_35 | 160 | 0.014705285373593798 [-0.030397738209197958, 0.05991056871824959] | 0.5077492250774922 | 1.0 | 273.5952175813111 [208.93593164596095, 346.9260314466677] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 35 | controller_35 − clearexit_L5_matched_35 | 160 | 0.002083333333333333 [-0.027083333333333334, 0.03125] | 0.9333066693330667 | 1.0 | -3.791729999937843 [-4.6535887100937146, -2.8962705118483707] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 35 | controller_35 − previt_grad_matched_35 | 160 | -0.017171207415772632 [-0.05533874458874459, 0.021463027009222653] | 0.37396260373962603 | 1.0 | 219.12277557509583 [169.74878064486418, 275.0594133103068] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 35 | controller_35 − pixelprune_adapt_35 | 160 | 0.06452964720967438 [0.0010135263004658341, 0.12865414394821661] | 0.047995200479952004 | 1.0 | 56.395602468865036 [-26.696493973181813, 149.4751444078107] | 0.21137886211378862 | 1.0 |
| Qwen3-VL-4B | 35 | controller_35 − pixelprune_tau_35 | 160 | 0.1547082186382458 [0.07992567023103708, 0.2293234758052183] | 0.00019998000199980003 | 0.012598740125987402 | 54.91528753756825 [-28.91288241312182, 148.61917513044258] | 0.2238776122387761 | 1.0 |
| Qwen3-VL-4B | 35 | controller_35 − pixelprune_tau0 | 160 | -0.04552987659984943 [-0.08728379461344815, -0.006496288584603809] | 0.026697330266973303 | 1.0 | -154.1493412437461 [-308.6180762470738, 12.863661126183336] | 0.0603939606039396 | 0.6643335666433356 |
| Qwen3-VL-4B | 35 | controller_35 − full | 160 | -0.03472630517127799 [-0.07618532557229908, 0.005833333333333333] | 0.09559044095590441 | 1.0 | -1114.6379915686994 [-1369.4162110271272, -886.9868346082014] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 25 | controller_25 − naive_resize_adapt_25 | 160 | -0.05531516377644095 [-0.09795345373037288, -0.014793756543501794] | 0.009099090090990901 | 0.5004499550044995 | 296.3702053625184 [225.64019855657008, 376.1257935514964] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 25 | controller_25 − naive_resize_25 | 160 | 0.017601502890225718 [-0.04368391905874923, 0.0806611576546189] | 0.5793420657934206 | 1.0 | 300.4019211999605 [229.66422382136287, 380.3047191672861] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 25 | controller_25 − clearexit_L5_matched_25 | 160 | 0.01220238095238095 [-0.02351190476190476, 0.047619047619047616] | 0.5274472552744726 | 1.0 | -6.878132374987445 [-8.073345923787656, -5.753346960815976] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 25 | controller_25 − previt_grad_matched_25 | 160 | 0.024757950382950384 [-0.02137631639194139, 0.07291910173160172] | 0.29887011298870114 | 1.0 | 235.20805286875088 [181.74549170339745, 295.2861876897047] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-4B | 25 | controller_25 − pixelprune_adapt_25 | 160 | 0.22494849617471901 [0.15036981380824788, 0.30016812915157] | 9.999000099990002e-05 | 0.007199280071992801 | -12.912350562430674 [-80.73086338852278, 60.013940841433545] | 0.71002899710029 | 1.0 |
| Qwen3-VL-4B | 25 | controller_25 − pixelprune_tau_25 | 160 | 0.33640682950805234 [0.2540536607583992, 0.4179794452509296] | 9.999000099990002e-05 | 0.007199280071992801 | -11.113229156194393 [-78.1751494312698, 61.21716056686223] | 0.7493250674932507 | 1.0 |
| Qwen3-VL-4B | 25 | controller_25 − pixelprune_tau0 | 160 | -0.053211226047503224 [-0.09714988626070488, -0.010039605095990969] | 0.015898410158984102 | 0.8585141485851415 | -274.43081917500933 [-412.94778128738966, -127.08659634079334] | 0.0004999500049995 | 0.00999900009999 |
| Qwen3-VL-4B | 25 | controller_25 − full | 160 | -0.0424076546189318 [-0.0861874146856314, 0.0013261722708903369] | 0.05749425057494251 | 1.0 | -1234.9194694999624 [-1512.9858777439008, -986.3732192681476] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 50 | controller_50 − internvl_resize_adapt_50 | 160 | -0.024751640680056374 [-0.06764285753611698, 0.016751937984496118] | 0.25247475252474755 | 1.0 | 65.1534600186892 [61.519424104406255, 68.71479485565033] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 50 | controller_50 − internvl_resize_50 | 160 | -0.024751640680056374 [-0.06764285753611698, 0.016751937984496118] | 0.25247475252474755 | 1.0 | 64.56116562499119 [61.11779524490231, 67.8605026856701] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 50 | controller_50 − clearexit_matched_50 | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | -0.039243543744760245 [-0.1611158249716027, 0.06509746249321324] | 0.543045695430457 | 1.0 |
| InternVL3-8B | 50 | controller_50 − previt_grad_matched_50 | 160 | 0.06444187807698837 [0.010030124478768781, 0.1203150771435468] | 0.024297570242975703 | 1.0 | 47.57497071867647 [44.79314229971692, 50.339686297930655] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 50 | controller_50 − pixelprune_tile_adapt_50 | 160 | -0.010101221370576376 [-0.06059620278182816, 0.04146748652291102] | 0.7012298770122988 | 1.0 | -153.59219183745836 [-183.35104686255988, -123.07503106550769] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 50 | controller_50 − pixelprune_tile_tau_50 | 160 | -0.0038512213705763757 [-0.055865892893765375, 0.048984764877290136] | 0.89001099890011 | 1.0 | -153.54265676883188 [-183.379514166663, -122.99699827470192] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 50 | controller_50 − pixelprune_tile_tau0 | 160 | -0.034532656680549424 [-0.07780211422771922, 0.007659481174801747] | 0.11118888111188881 | 1.0 | -195.82332452501987 [-237.09292906454039, -153.8036865404226] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 50 | controller_50 − full | 160 | -0.04667102146042364 [-0.09005683005852844, -0.006145432692307697] | 0.029197080291970802 | 1.0 | -419.51976541243994 [-443.2555326472084, -395.238301813329] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 35 | controller_35 − internvl_resize_adapt_35 | 160 | -0.09839352208874204 [-0.1603099717204965, -0.03868823160428409] | 0.0022997700229977 | 0.137986201379862 | 89.11930591879127 [85.0290268262367, 93.10319609564374] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 35 | controller_35 − internvl_resize_35 | 160 | -0.09839352208874204 [-0.1603099717204965, -0.03868823160428409] | 0.0022997700229977 | 0.137986201379862 | 89.27922209375083 [85.06006265194173, 93.46954774476359] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 35 | controller_35 − clearexit_matched_35 | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | -0.10540365624365222 [-0.25213760621909387, 0.0] | 0.11788821117888211 | 1.0 |
| InternVL3-8B | 35 | controller_35 − previt_grad_matched_35 | 160 | 0.08122618608346273 [0.014567362835285631, 0.1464001027360272] | 0.018198180181981802 | 0.9645035496450355 | 66.19916148756602 [62.8357262062579, 69.67873163592486] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 35 | controller_35 − pixelprune_tile_adapt_35 | 160 | -0.06401061141056782 [-0.1253195518959481, -0.0030208762815664017] | 0.040195980401959805 | 1.0 | -214.44668782488634 [-240.51215091585192, -189.2405938362711] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 35 | controller_35 − pixelprune_tile_tau_35 | 160 | -0.05151061141056783 [-0.11457147912160985, 0.012162877464687366] | 0.11118888111188881 | 1.0 | -211.34160836260207 [-237.45461158261406, -185.51497616387846] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 35 | controller_35 − pixelprune_tile_tau0 | 160 | -0.16111961384681084 [-0.22362716073533723, -0.09981190471698034] | 9.999000099990002e-05 | 0.007199280071992801 | -351.2244857187511 [-388.2438574878097, -312.9362812461131] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 35 | controller_35 − full | 160 | -0.17325797862668504 [-0.23616102349847992, -0.11276543725247358] | 9.999000099990002e-05 | 0.007199280071992801 | -574.9209266061712 [-603.612759730251, -545.7517115022443] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 25 | controller_25 − internvl_resize_adapt_25 | 160 | -0.12164158914684449 [-0.1907967276487612, -0.05097308553065068] | 0.0010998900109989002 | 0.06819318068193181 | 98.42414441867504 [94.24633389820286, 102.51674368225565] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 25 | controller_25 − internvl_resize_25 | 160 | -0.12164158914684449 [-0.1907967276487612, -0.05097308553065068] | 0.0010998900109989002 | 0.06819318068193181 | 98.37895528127092 [94.17049856793341, 102.50934090666107] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 25 | controller_25 − clearexit_matched_25 | 160 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | -0.27201240001204496 [-0.6153815825192055, 0.0] | 0.10338966103389662 | 1.0 |
| InternVL3-8B | 25 | controller_25 − previt_grad_matched_25 | 160 | 0.10205951941679606 [0.0343473143169531, 0.16871020841595205] | 0.0023997600239976003 | 0.1391860813918608 | 70.57962355635254 [67.22475614990088, 73.86374512775745] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 25 | controller_25 − pixelprune_tile_adapt_25 | 160 | 0.02565515623296758 [-0.062408380548944556, 0.11432684552720251] | 0.5662433756624338 | 1.0 | -204.55030359991042 [-228.3673185593534, -180.70090796268605] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 25 | controller_25 − pixelprune_tile_tau_25 | 160 | 0.036071822899634245 [-0.0537742979024707, 0.1264659621044883] | 0.42755724427557246 | 1.0 | -194.4750638937876 [-220.33236454058823, -169.16273786499573] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 25 | controller_25 − pixelprune_tile_tau0 | 160 | -0.23091128051347748 [-0.3017469657406273, -0.16005892949061978] | 9.999000099990002e-05 | 0.007199280071992801 | -407.26843246246744 [-447.47914345918616, -365.62409668886175] | 9.999000099990002e-05 | 0.007199280071992801 |
| InternVL3-8B | 25 | controller_25 − full | 160 | -0.2430496452933517 [-0.31293961771987755, -0.17162215210627238] | 9.999000099990002e-05 | 0.007199280071992801 | -630.9648733498875 [-660.9066492133877, -600.8329377262447] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 50 | controller_50 − naive_resize_adapt_50 | 160 | -0.008461084905660377 [-0.02551591981132075, 0.0027343750000000003] | 0.2638736126387361 | 1.0 | 330.4610807626091 [235.30446405419835, 438.9526670961302] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 50 | controller_50 − naive_resize_50 | 160 | -0.003776041666666667 [-0.03463541666666667, 0.02617187500000001] | 0.84001599840016 | 1.0 | 343.70648612510877 [248.1916559352555, 452.84710601422626] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 50 | controller_50 − clearexit_L8_matched_50 | 160 | -0.03177083333333334 [-0.0625, -0.006250000000000001] | 0.025397460253974602 | 1.0 | -64.35264095629236 [-71.86275744598134, -56.72189831963294] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 50 | controller_50 − previt_grad_matched_50 | 160 | -0.019921875000000002 [-0.0546875, 0.013544921874999952] | 0.26117388261173885 | 1.0 | 307.32662048766315 [221.3850027057589, 405.44494469385484] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 50 | controller_50 − pixelprune_adapt_50 | 160 | -0.013802083333333335 [-0.049619140624999995, 0.02161458333333333] | 0.45215478452154784 | 1.0 | 485.07588180010544 [257.9797540990651, 743.4743588090653] | 0.0004999500049995 | 0.00999900009999 |
| Qwen3-VL-8B | 50 | controller_50 − pixelprune_tau_50 | 160 | -0.0013020833333333343 [-0.041276041666666666, 0.03945638020833329] | 0.9593040695930407 | 1.0 | 494.16875019385316 [265.7526318259255, 754.181039120936] | 0.00039996000399960006 | 0.008399160083991601 |
| Qwen3-VL-8B | 50 | controller_50 − pixelprune_tau0 | 160 | -0.014192708333333335 [-0.04544270833333333, 0.014973958333333336] | 0.37046295370462956 | 1.0 | 166.86422759381685 [-146.69442828994477, 511.7061321002645] | 0.3217678232176782 | 1.0 |
| Qwen3-VL-8B | 50 | controller_50 − full | 151 | -0.028945916114790287 [-0.05805739514348786, -0.004663355408388522] | 0.0337966203379662 | 1.0 | -838.3863699071311 [-925.2162270032441, -756.2753977016755] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 35 | controller_35 − naive_resize_adapt_35 | 160 | -0.00958142863109011 [-0.034605287398673544, 0.01458595681139662] | 0.4353564643535646 | 1.0 | 483.44647984354197 [370.1715872576179, 612.5592779938825] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 35 | controller_35 − naive_resize_35 | 160 | 0.011847142797481319 [-0.03184570789150054, 0.057721097868409815] | 0.5988401159884011 | 1.0 | 501.0555982749679 [386.9513888368118, 630.4241650972585] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 35 | controller_35 − clearexit_L8_matched_35 | 160 | -0.0125 [-0.0375, 0.012499999999999999] | 0.42415758424157585 | 1.0 | -6.387098456377771 [-7.806650616906552, -4.950686334382226] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 35 | controller_35 − previt_grad_matched_35 | 160 | -0.0015625 [-0.03906249999999999, 0.0359375] | 0.9523047695230477 | 1.0 | 446.60587765622495 [342.999717407867, 564.2396328939005] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 35 | controller_35 − pixelprune_adapt_35 | 160 | 0.07835567552119663 [0.026255037588157785, 0.1336440819843253] | 0.005099490050994901 | 0.29067093290670937 | 355.38024383123457 [185.7091023213678, 547.6802067651394] | 0.0005999400059994001 | 0.010198980101989802 |
| Qwen3-VL-8B | 35 | controller_35 − pixelprune_tau_35 | 160 | 0.1426413898069109 [0.07696251488181735, 0.21138182749322554] | 9.999000099990002e-05 | 0.007199280071992801 | 370.46052098738755 [200.73400195698213, 563.4779027001608] | 0.0004999500049995 | 0.00999900009999 |
| Qwen3-VL-8B | 35 | controller_35 − pixelprune_tau0 | 160 | -0.019547204380764162 [-0.05363842226613965, 0.01341471354166662] | 0.2536746325367463 | 1.0 | -79.4152210502034 [-346.4243313685685, 210.0163141161568] | 0.5794420557944205 | 1.0 |
| Qwen3-VL-8B | 35 | controller_35 − full | 151 | -0.03461955431074348 [-0.06756660417157467, -0.006856706824943953] | 0.0263973602639736 | 1.0 | -971.6645393445112 [-1075.0730388854086, -875.5737286940196] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 25 | controller_25 − naive_resize_adapt_25 | 160 | -0.04235088094243305 [-0.08288373006384216, -0.0047558920475970125] | 0.033896610338966106 | 1.0 | 522.8878734313298 [399.3794305594158, 662.7851081595329] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 25 | controller_25 − naive_resize_25 | 160 | 0.03056578572423362 [-0.027996220073950452, 0.08918206364288624] | 0.3033696630336966 | 1.0 | 547.8846412874987 [423.80152126006067, 687.7985004896274] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 25 | controller_25 − clearexit_L8_matched_25 | 160 | -0.010416666666666668 [-0.0375, 0.01875] | 0.5131486851314868 | 1.0 | -12.330073662508312 [-15.834790727593031, -9.695794720992694] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 25 | controller_25 − previt_grad_matched_25 | 160 | 0.011036170424239235 [-0.041426017244737885, 0.06379666525528406] | 0.6802319768023197 | 1.0 | 473.80928873757284 [362.43700952127597, 599.8244794331913] | 9.999000099990002e-05 | 0.007199280071992801 |
| Qwen3-VL-8B | 25 | controller_25 − pixelprune_adapt_25 | 160 | 0.18821263506225944 [0.12142007622177658, 0.2566074401907502] | 9.999000099990002e-05 | 0.007199280071992801 | 253.95533667484642 [110.07121854188654, 414.7239690242293] | 0.0014998500149985001 | 0.022497750224977502 |
| Qwen3-VL-8B | 25 | controller_25 − pixelprune_tau_25 | 160 | 0.3512334683955928 [0.2725147405460455, 0.42946784672572913] | 9.999000099990002e-05 | 0.007199280071992801 | 275.8382997938156 [131.74384215986947, 435.4597779553639] | 0.0008999100089991 | 0.0143985601439856 |
| Qwen3-VL-8B | 25 | controller_25 − pixelprune_tau0 | 160 | -0.04464684206192358 [-0.09481870419548748, 0.004076169301712757] | 0.0781921807819218 | 1.0 | -262.7185656187976 [-505.943753004627, 1.0184078896082822] | 0.040495950404959506 | 0.48595140485951405 |
| Qwen3-VL-8B | 25 | controller_25 − full | 151 | -0.06121519688680645 [-0.10805845036166445, -0.018138935969252014] | 0.007699230076992301 | 0.43115688431156884 | -1097.914806410567 [-1212.8950290353516, -991.0104120902674] | 9.999000099990002e-05 | 0.007199280071992801 |

Each timing repeat executes one token and reuses the scored continuation for its branch. Within-page CV uses the sample standard deviation of three E2E clocks divided by their mean.

### Three-repeat timing and first-token agreement

| Model | Budget % | Scored n | Observations | Median cv pct | P95 cv pct | Max cv pct | Median span ms | P95 span ms | Max span ms | Identical first token | All match live | Same route |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | 50 | 32 | 96 | 0.497279 | 1.19848 | 2.25795 | 1.67224 | 7.76115 | 28.5654 | 32 | 32 | 32 |
| Qwen3-VL-4B | 35 | 32 | 96 | 0.77647 | 4.92449 | 10.8832 | 2.47917 | 18.2457 | 26.1103 | 32 | 32 | 32 |
| Qwen3-VL-4B | 25 | 32 | 96 | 0.722106 | 1.90072 | 18.1564 | 2.06594 | 17.0535 | 43.7056 | 32 | 32 | 32 |
| InternVL3-8B | 50 | 32 | 96 | 0.73938 | 1.88574 | 2.29836 | 7.51623 | 18.7999 | 23.0832 | 32 | 32 | 32 |
| InternVL3-8B | 35 | 32 | 96 | 1.09481 | 2.56645 | 2.69432 | 7.43005 | 17.2708 | 17.726 | 32 | 32 | 32 |
| InternVL3-8B | 25 | 32 | 96 | 0.869575 | 2.03712 | 2.21967 | 5.51502 | 9.9133 | 10.8407 | 32 | 32 | 32 |
| Qwen3-VL-8B | 50 | 32 | 96 | 0.735894 | 2.61902 | 2.80475 | 5.79709 | 17.2002 | 82.9855 | 32 | 32 | 32 |
| Qwen3-VL-8B | 35 | 32 | 96 | 1.02502 | 3.71035 | 4.4022 | 7.22492 | 21.1504 | 53.7219 | 32 | 32 | 32 |
| Qwen3-VL-8B | 25 | 32 | 96 | 0.80051 | 3.10643 | 5.12405 | 5.0306 | 13.7945 | 73.4059 | 32 | 32 | 32 |


<a id="discovery"></a>

## 9. Legacy discovery cohorts

Discovery results reuse seeded legacy prompts across night, add-on and litmus stages. Timing is pure model TTFT. Legacy PixelPrune used its own per-dataset calibration. All joins check source ID, RGB hash, prompt and reference answers. Legacy multiple-choice scores use the repository’s offline option parser on saved text. Other discovery scores retain the archived evaluator. Bootstrap draws resample images within dataset.

### Archived score differences under offline rescoring

| Run | Dataset | Changed cells |
| --- | --- | --- |
| night | CV-Bench-Count | 214 |
| night | MMBench | 349 |

### Legacy Post-ViT arm coverage

| Model | Arm | Eligible | Scheduled | Scored n | Status |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL-4B | divprune_50 | 1000 | 1000 | 1000 | measured |
| Qwen3-VL-4B | geoprune_50 | 1000 | 1000 | 1000 | measured |
| Qwen3-VL-4B | dart_50 | 1000 | 1000 | 1000 | measured |
| InternVL3-8B | divprune_50 | 500 | 500 | 500 | measured |
| InternVL3-8B | geoprune_50 | 500 | 500 | 500 | measured |
| InternVL3-8B | dart_50 | 500 | 0 | 0 | absent from configuration and shards |
| Qwen3-VL-8B | divprune_50 | 610 | 610 | 610 | measured |
| Qwen3-VL-8B | geoprune_50 | 610 | 610 | 610 | measured |
| Qwen3-VL-8B | dart_50 | 610 | 610 | 610 | measured |

### Qwen4 four-task discovery

| Subset | Arm | Scheduled | Scored n | Score | Equal task score | Model mean ms | Model p95 ms | Paired n vs full | Model speedup vs full | ViT ms | LLM prefill ms | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scheduled | clearexit_L5_adapt_50 | 1000 | 1000 | 0.832379 | 0.832348 | 308.09 | 841.218 | 1000 | 1.74421 | 163.11 | 142.605 | 0.655375 |
| scheduled | clearexit_L5_eq_50 | 1000 | 1000 | 0.777372 | 0.79109 | 304.753 | 835.074 | 1000 | 1.76331 | 161.117 | 141.386 | 0.500473 |
| scheduled | clearexit_adapt_50 | 1000 | 1000 | 0.828988 | 0.82936 | 329.467 | 914.893 | 1000 | 1.63104 | 183.818 | 143.398 | 0.655375 |
| scheduled | clearexit_eq_50 | 1000 | 1000 | 0.786988 | 0.797485 | 329.622 | 910.541 | 1000 | 1.63027 | 184.711 | 142.659 | 0.500473 |
| scheduled | dart_50 | 1000 | 1000 | 0.657819 | 0.669148 | 421.528 | 1222.53 | 1000 | 1.27482 | 277.35 | 141.866 | 0.500473 |
| scheduled | divprune_50 | 1000 | 1000 | 0.76616 | 0.774575 | 492.277 | 1325.48 | 1000 | 1.09161 | 353.33 | 136.602 | 0.500473 |
| scheduled | divprune_adapt_50 | 1000 | 1000 | 0.800193 | 0.800866 | 499.759 | 1348.68 | 1000 | 1.07526 | 358.737 | 138.455 | 0.655375 |
| scheduled | full | 1000 | 1000 | 0.856742 | 0.857802 | 537.373 | 1611.44 | 1000 | 1 | 276.325 | 258.05 | 1 |
| scheduled | geoprune_50 | 1000 | 1000 | 0.736304 | 0.74538 | 445.337 | 1296.18 | 1000 | 1.20667 | 305.523 | 137.484 | 0.500473 |
| scheduled | geoprune_adapt_50 | 1000 | 1000 | 0.789004 | 0.785005 | 451.946 | 1317.85 | 1000 | 1.18902 | 310.011 | 139.398 | 0.655375 |
| scheduled | naive_resize_50 | 1000 | 1000 | 0.826424 | 0.82803 | 244.467 | 652.826 | 1000 | 2.19814 | 104.102 | 138.021 | 0.502616 |
| scheduled | naive_resize_adapt_50 | 1000 | 1000 | 0.841966 | 0.841832 | 247.416 | 654.52 | 1000 | 2.17195 | 106.133 | 138.921 | 0.657148 |
| scheduled | pixelprune_tau0 | 1000 | 1000 | 0.853471 | 0.853713 | 345.141 | 1563.69 | 1000 | 1.55697 | 158.893 | 183.524 | 0.84529 |
| scheduled | pixelprune_tau_50 | 1000 | 1000 | 0.743475 | 0.768719 | 218.943 | 748.468 | 1000 | 2.4544 | 89.653 | 126.595 | 0.513871 |
| scheduled | previt_grad_50 | 1000 | 1000 | 0.754098 | 0.771998 | 253.359 | 679.367 | 1000 | 2.12099 | 110.096 | 141.02 | 0.500473 |
| scheduled | previt_grad_adapt_50 | 1000 | 1000 | 0.823862 | 0.821078 | 256.43 | 689.015 | 1000 | 2.0956 | 111.904 | 142.155 | 0.655375 |
| scheduled | random_early_50 | 1000 | 1000 | 0.521734 | 0.539667 | 315.999 | 884.656 | 1000 | 1.70055 | 172.488 | 141.349 | 0.500473 |
| scheduled | uniform_grid_50 | 1000 | 1000 | 0.607432 | 0.62054 | 316.403 | 885.017 | 1000 | 1.69838 | 172.981 | 141.281 | 0.500473 |

### Qwen4 four-task discovery by dataset

| Dataset | Arm | Scheduled | Scored n | Score | Model mean ms |
| --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_L5_adapt_50 | 400 | 400 | 0.8325 | 239.068 |
| OCRBench | clearexit_L5_eq_50 | 400 | 400 | 0.7225 | 237.955 |
| OCRBench | clearexit_adapt_50 | 400 | 400 | 0.8275 | 254.714 |
| OCRBench | clearexit_eq_50 | 400 | 400 | 0.745 | 256.587 |
| OCRBench | dart_50 | 400 | 400 | 0.6125 | 325.874 |
| OCRBench | divprune_50 | 400 | 400 | 0.7325 | 407.996 |
| OCRBench | divprune_adapt_50 | 400 | 400 | 0.7975 | 412.616 |
| OCRBench | full | 400 | 400 | 0.8525 | 397.131 |
| OCRBench | geoprune_50 | 400 | 400 | 0.7 | 337.97 |
| OCRBench | geoprune_adapt_50 | 400 | 400 | 0.805 | 342.144 |
| OCRBench | naive_resize_50 | 400 | 400 | 0.82 | 195.431 |
| OCRBench | naive_resize_adapt_50 | 400 | 400 | 0.8425 | 196.916 |
| OCRBench | pixelprune_tau0 | 400 | 400 | 0.8525 | 229.598 |
| OCRBench | pixelprune_tau_50 | 400 | 400 | 0.6425 | 148.953 |
| OCRBench | previt_grad_50 | 400 | 400 | 0.6825 | 201.634 |
| OCRBench | previt_grad_adapt_50 | 400 | 400 | 0.835 | 202.595 |
| OCRBench | random_early_50 | 400 | 400 | 0.45 | 247.364 |
| OCRBench | uniform_grid_50 | 400 | 400 | 0.555 | 247.908 |
| DocVQA | clearexit_L5_adapt_50 | 200 | 200 | 0.925226 | 804.547 |
| DocVQA | clearexit_L5_eq_50 | 200 | 200 | 0.925195 | 792.885 |
| DocVQA | clearexit_adapt_50 | 200 | 200 | 0.926608 | 872.994 |
| DocVQA | clearexit_eq_50 | 200 | 200 | 0.926608 | 869.945 |
| DocVQA | dart_50 | 200 | 200 | 0.732426 | 1177.09 |
| DocVQA | divprune_50 | 200 | 200 | 0.877466 | 1336.89 |
| DocVQA | divprune_adapt_50 | 200 | 200 | 0.872632 | 1359.33 |
| DocVQA | full | 200 | 200 | 0.930374 | 1533.71 |
| DocVQA | geoprune_50 | 200 | 200 | 0.92652 | 1245.41 |
| DocVQA | geoprune_adapt_50 | 200 | 200 | 0.926686 | 1266.96 |
| DocVQA | naive_resize_50 | 200 | 200 | 0.923787 | 618.12 |
| DocVQA | naive_resize_adapt_50 | 200 | 200 | 0.923162 | 628.488 |
| DocVQA | pixelprune_tau0 | 200 | 200 | 0.927354 | 940.905 |
| DocVQA | pixelprune_tau_50 | 200 | 200 | 0.910709 | 562.587 |
| DocVQA | previt_grad_50 | 200 | 200 | 0.922159 | 643.617 |
| DocVQA | previt_grad_adapt_50 | 200 | 200 | 0.912645 | 653.728 |
| DocVQA | random_early_50 | 200 | 200 | 0.670335 | 845.407 |
| DocVQA | uniform_grid_50 | 200 | 200 | 0.797161 | 845.46 |
| ChartQA | clearexit_L5_adapt_50 | 200 | 200 | 0.81 | 116.162 |
| ChartQA | clearexit_L5_eq_50 | 200 | 200 | 0.755 | 115.104 |
| ChartQA | clearexit_adapt_50 | 200 | 200 | 0.795 | 117.366 |
| ChartQA | clearexit_eq_50 | 200 | 200 | 0.755 | 117.997 |
| ChartQA | dart_50 | 200 | 200 | 0.55 | 112.99 |
| ChartQA | divprune_50 | 200 | 200 | 0.71 | 125.852 |
| ChartQA | divprune_adapt_50 | 200 | 200 | 0.755 | 128.886 |
| ChartQA | full | 200 | 200 | 0.82 | 136.402 |
| ChartQA | geoprune_50 | 200 | 200 | 0.755 | 128.832 |
| ChartQA | geoprune_adapt_50 | 200 | 200 | 0.795 | 129.645 |
| ChartQA | naive_resize_50 | 200 | 200 | 0.78 | 97.9209 |
| ChartQA | naive_resize_adapt_50 | 200 | 200 | 0.815 | 98.9367 |
| ChartQA | pixelprune_tau0 | 200 | 200 | 0.81 | 108.314 |
| ChartQA | pixelprune_tau_50 | 200 | 200 | 0.785 | 99.0136 |
| ChartQA | previt_grad_50 | 200 | 200 | 0.73 | 99.9928 |
| ChartQA | previt_grad_adapt_50 | 200 | 200 | 0.78 | 101.708 |
| ChartQA | random_early_50 | 200 | 200 | 0.515 | 103.983 |
| ChartQA | uniform_grid_50 | 200 | 200 | 0.53 | 104.443 |
| TextVQA | clearexit_L5_adapt_50 | 200 | 200 | 0.761667 | 141.603 |
| TextVQA | clearexit_L5_eq_50 | 200 | 200 | 0.761667 | 139.868 |
| TextVQA | clearexit_adapt_50 | 200 | 200 | 0.768333 | 147.545 |
| TextVQA | clearexit_eq_50 | 200 | 200 | 0.763333 | 146.996 |
| TextVQA | dart_50 | 200 | 200 | 0.781667 | 165.814 |
| TextVQA | divprune_50 | 200 | 200 | 0.778333 | 182.647 |
| TextVQA | divprune_adapt_50 | 200 | 200 | 0.778333 | 185.35 |
| TextVQA | full | 200 | 200 | 0.828333 | 222.496 |
| TextVQA | geoprune_50 | 200 | 200 | 0.6 | 176.501 |
| TextVQA | geoprune_adapt_50 | 200 | 200 | 0.613333 | 178.837 |
| TextVQA | naive_resize_50 | 200 | 200 | 0.788333 | 115.431 |
| TextVQA | naive_resize_adapt_50 | 200 | 200 | 0.786667 | 115.821 |
| TextVQA | pixelprune_tau0 | 200 | 200 | 0.825 | 217.288 |
| TextVQA | pixelprune_tau_50 | 200 | 200 | 0.736667 | 135.209 |
| TextVQA | previt_grad_50 | 200 | 200 | 0.753333 | 119.918 |
| TextVQA | previt_grad_adapt_50 | 200 | 200 | 0.756667 | 121.523 |
| TextVQA | random_early_50 | 200 | 200 | 0.523333 | 135.879 |
| TextVQA | uniform_grid_50 | 200 | 200 | 0.6 | 136.295 |

### Qwen4 four-task discovery paired contrasts

Holm adjustment uses the **qwen4_four discovery** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_L5_adapt_50 − clearexit_L5_eq_50 | 1000 | 0.05500622294372295 [0.03877618497288457, 0.07135046046138405] | 9.999000099990002e-05 | 0.0016998300169983002 | 3.336261505126953 [2.6488578917996617, 4.122606892554267] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − clearexit_adapt_50 | 1000 | 0.003390331886992924 [-0.005666093206951586, 0.01246420725678257] | 0.46825317468253175 | 0.9365063493650635 | -21.376907470703124 [-25.357149261825857, -18.112812785607407] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − clearexit_eq_50 | 1000 | 0.04539033188699292 [0.028719018795546118, 0.06220171551896072] | 9.999000099990002e-05 | 0.0016998300169983002 | -21.53276537322998 [-25.29657523425379, -18.462392566018256] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − dart_50 | 1000 | 0.17455992770902026 [0.1477657952370702, 0.20204175861061038] | 9.999000099990002e-05 | 0.0016998300169983002 | -113.43881244659424 [-137.16026851792685, -93.9316680954748] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − divprune_50 | 1000 | 0.06621873960154691 [0.043182864716469135, 0.0894348433807748] | 9.999000099990002e-05 | 0.0016998300169983002 | -184.18757497406006 [-236.83252123708013, -140.88027774721908] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − divprune_adapt_50 | 1000 | 0.032185406268213576 [0.01259887259566586, 0.05151452702083524] | 0.0015998400159984002 | 0.007999200079992 | -191.66966188049315 [-245.4523118982312, -147.34437488356104] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − full | 1000 | -0.024362973794425407 [-0.03757013566071656, -0.011625346547982512] | 0.00029997000299970003 | 0.0020997900209979003 | -229.28362767791748 [-265.4982878029153, -199.3800635298472] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − geoprune_50 | 1000 | 0.09607465156040729 [0.07347695684948262, 0.11873571181737916] | 9.999000099990002e-05 | 0.0016998300169983002 | -137.24708290100097 [-161.38271942429665, -117.40015946052928] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − geoprune_adapt_50 | 1000 | 0.04337465780230611 [0.02464004965231851, 0.06123036169139289] | 9.999000099990002e-05 | 0.0016998300169983002 | -143.85638956451416 [-169.1463399882192, -123.05275648072951] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − naive_resize_50 | 1000 | 0.005954523079978406 [-0.012915209928516873, 0.024585469241567973] | 0.5322467753224678 | 0.9365063493650635 | 63.622773406982425 [56.05780040601394, 72.79288752339129] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − naive_resize_adapt_50 | 1000 | -0.009587143586688262 [-0.023195079810754304, 0.0038299307978232363] | 0.16448355164483552 | 0.6579342065793421 | 60.673949897766114 [53.239759157732536, 69.66735574058293] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − pixelprune_tau0 | 1000 | -0.021092193909386603 [-0.03374934560995068, -0.008816565758473442] | 0.0011998800119988001 | 0.007199280071992801 | -37.05107610321045 [-63.46993270052111, -7.566957624020853] | 0.0096990300969903 | 0.0096990300969903 |
| clearexit_L5_adapt_50 − pixelprune_tau_50 | 1000 | 0.08890347708628439 [0.06652133010773584, 0.11115010321448986] | 9.999000099990002e-05 | 0.0016998300169983002 | 89.14649488830567 [66.21603295671648, 116.21903662675065] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − previt_grad_50 | 1000 | 0.07828006350968016 [0.05603145257577292, 0.10036482293844472] | 9.999000099990002e-05 | 0.0016998300169983002 | 54.730355209350584 [47.601242871949765, 63.35084380559567] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − previt_grad_adapt_50 | 1000 | 0.008516216849094378 [-0.006378383363497219, 0.023821897104226365] | 0.26477352264773524 | 0.7943205679432057 | 51.659728073120114 [44.75370343921511, 60.06398554780806] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − random_early_50 | 1000 | 0.31064491867009336 [0.27935385114414724, 0.3416091024221068] | 9.999000099990002e-05 | 0.0016998300169983002 | -7.9097948684692385 [-11.567748324383796, -4.92494504377246] | 9.999000099990002e-05 | 0.0016998300169983002 |
| clearexit_L5_adapt_50 − uniform_grid_50 | 1000 | 0.22494633684884519 [0.19609960294152765, 0.25373995965103907] | 9.999000099990002e-05 | 0.0016998300169983002 | -8.31312840270996 [-11.966665877512922, -5.31205228301144] | 9.999000099990002e-05 | 0.0016998300169983002 |

### Qwen4 four-task discovery within-task contrasts

<details>
<summary>Show 68 paired contrasts</summary>

Holm adjustment uses the **qwen4_four discovery by task** family.

| Dataset | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_L5_adapt_50 − clearexit_L5_eq_50 | 400 | 0.11 [0.07462686567164178, 0.1467009390699315] | 2.402164578363397e-09 | 1.4172771012344043e-07 | 51 / 7 | 1.1134292793273926 [0.07324113260216922, 2.3432515304545256] | 0.05549445055494451 | 0.11098890110988902 |
| DocVQA | clearexit_L5_adapt_50 − clearexit_L5_eq_50 | 200 | 3.11147186147187e-05 [-0.012833792841574284, 0.01402439024390244] | 0.9793020697930207 | 1.0 | — | 11.661799507141113 [9.230581394216289, 14.802980241921388] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − clearexit_L5_eq_50 | 200 | 0.055 [0.01990049751243781, 0.0945273631840796] | 0.00738525390625 | 0.33233642578125 | 13 / 2 | 1.057540740966797 [0.5655393106788993, 1.560960059041354] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − clearexit_L5_eq_50 | 200 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | — | 1.7351087188720704 [1.3378790515662138, 2.120730099591756] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − clearexit_adapt_50 | 400 | 0.005 [-0.00738961868272213, 0.017412935323383085] | 0.6875 | 1.0 | 4 / 2 | -15.645453681945801 [-24.16007305922576, -8.792835758372293] | 0.0013998600139986002 | 0.015398460153984602 |
| DocVQA | clearexit_L5_adapt_50 − clearexit_adapt_50 | 200 | -0.0013816738983687166 [-0.013770934910262997, 0.00747275714834814] | 0.8097190280971903 | 1.0 | — | -68.4471183013916 [-79.18461589300517, -60.36988513561614] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − clearexit_adapt_50 | 200 | 0.015 [-0.010050251256281407, 0.04060913705583756] | 0.453125 | 1.0 | 5 / 2 | -1.204190788269043 [-1.6131928609219062, -0.812027520362777] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − clearexit_adapt_50 | 200 | -0.006666666666666665 [-0.03350083752093802, 0.019801980198019802] | 0.6592340765923408 | 1.0 | — | -5.942320899963379 [-6.328432412118623, -5.565421028118037] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − clearexit_eq_50 | 400 | 0.0875 [0.05343511450381679, 0.1218274111675127] | 3.6245783263666453e-07 | 2.066009646028988e-05 | 42 / 7 | -17.518601627349852 [-25.91215757781711, -10.876744716071572] | 0.00039996000399960006 | 0.006799320067993201 |
| DocVQA | clearexit_L5_adapt_50 − clearexit_eq_50 | 200 | -0.0013816738983687166 [-0.013770934910262997, 0.00747275714834814] | 0.8097190280971903 | 1.0 | — | -65.39864467620849 [-75.03374959915244, -58.142591367297996] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − clearexit_eq_50 | 200 | 0.055 [0.01507537688442211, 0.09595959595959595] | 0.012725830078125 | 0.547210693359375 | 14 / 3 | -1.8350832748413086 [-2.420428202366459, -1.2759469548832663] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − clearexit_eq_50 | 200 | -0.0016666666666666653 [-0.026936026936026935, 0.023102310231023104] | 0.9361063893610639 | 1.0 | — | -5.392895660400391 [-5.855948029167024, -4.954012457689449] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − dart_50 | 400 | 0.22 [0.17543859649122806, 0.26515289758902894] | 2.005959521923613e-21 | 1.3239332844695845e-19 | 94 / 6 | -86.80531131744385 [-138.29932796011002, -46.18621670073985] | 0.0024997500249975004 | 0.024997500249975005 |
| DocVQA | clearexit_L5_adapt_50 − dart_50 | 200 | 0.19279963854510127 [0.13280502628620192, 0.2568453459133402] | 9.999000099990002e-05 | 0.005599440055994401 | — | -372.54381336212157 [-439.6045856415935, -323.70192102288826] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − dart_50 | 200 | 0.26 [0.19095477386934673, 0.3316582914572864] | 3.0655256978706635e-12 | 1.9006259326798114e-10 | 57 / 5 | 3.171456832885742 [1.5788297804009788, 4.6176648776448195] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − dart_50 | 200 | -0.02 [-0.06732348111658455, 0.026405924174506965] | 0.41845815418458154 | 1.0 | — | -24.211083068847657 [-25.376830732708804, -23.0087321136937] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − divprune_50 | 400 | 0.1 [0.06172839506172839, 0.13924208073556266] | 2.775636864143019e-07 | 1.609869381202951e-05 | 51 / 11 | -168.9278321838379 [-279.87737535430733, -81.33325828730412] | 0.0038996100389961006 | 0.031196880311968805 |
| DocVQA | clearexit_L5_adapt_50 − divprune_50 | 200 | 0.047760364674401215 [0.011165476026119754, 0.08619619500075758] | 0.013898610138986101 | 0.5837416258374163 | — | -532.3476613616943 [-686.8600017032735, -422.4916886219427] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − divprune_50 | 200 | 0.1 [0.04144543560707228, 0.15865384615384615] | 0.0011932429624721408 | 0.0584689051611349 | 28 / 8 | -9.690364723205567 [-11.527385361026033, -8.024550872127016] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − divprune_50 | 200 | -0.016666666666666666 [-0.06633499170812604, 0.03166666666666666] | 0.5161483851614839 | 1.0 | — | -41.04418441772461 [-42.39817081171093, -39.670276132899915] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − divprune_adapt_50 | 400 | 0.035 [0.007352941176470588, 0.06435643564356436] | 0.020061607006937265 | 0.8024642802774906 | 23 / 9 | -173.54794120788574 [-286.4708436283993, -84.17711980267197] | 0.0038996100389961006 | 0.031196880311968805 |
| DocVQA | clearexit_L5_adapt_50 − divprune_adapt_50 | 200 | 0.05259369800773456 [0.014974767495777617, 0.09201201604889252] | 0.008399160083991601 | 0.3695630436956304 | — | -554.7807270050049 [-713.8123744740917, -441.99711248305726] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − divprune_adapt_50 | 200 | 0.055 [0.01, 0.1024390243902439] | 0.02660369873046875 | 1.0 | 16 / 5 | -12.724072303771973 [-14.59799983949808, -10.99693008474714] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − divprune_adapt_50 | 200 | -0.016666666666666666 [-0.06633499170812604, 0.03166666666666666] | 0.5161483851614839 | 1.0 | — | -43.74762767791748 [-45.01049761247247, -42.47914785157532] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − full | 400 | -0.02 [-0.0375, -0.004901960784313725] | 0.03857421875 | 1.0 | 2 / 10 | -158.06224433898925 [-235.65845573988864, -95.14676813775955] | 0.00039996000399960006 | 0.006799320067993201 |
| DocVQA | clearexit_L5_adapt_50 − full | 200 | -0.005148202305460371 [-0.02830450084933176, 0.018719703869524876] | 0.6595340465953404 | 1.0 | — | -729.15912940979 [-829.8195768385558, -653.4392979588171] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − full | 200 | -0.01 [-0.039603960396039604, 0.015151515151515152] | 0.7265625 | 1.0 | 3 / 5 | -20.240681953430176 [-23.84499888803463, -16.87459148174615] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − full | 200 | -0.06666666666666668 [-0.1116802805280528, -0.02512562814070352] | 0.0031996800319968005 | 0.1503849615038496 | — | -80.89383834838867 [-83.10975033263405, -78.62002077771177] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − geoprune_50 | 400 | 0.1325 [0.09319899244332494, 0.1725] | 3.108521862394645e-10 | 1.865113117436787e-08 | 64 / 11 | -98.90138525009155 [-151.06873608068986, -57.4841007294094] | 0.0010998900109989002 | 0.013198680131986803 |
| DocVQA | clearexit_L5_adapt_50 − geoprune_50 | 200 | -0.001293408864630181 [-0.02572703189836859, 0.023326934227596692] | 0.9166083391660834 | 1.0 | — | -440.86388874053955 [-508.48941805128953, -391.00968579620735] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − geoprune_50 | 200 | 0.055 [0.010101010101010102, 0.10194174757281553] | 0.0192108154296875 | 0.7876434326171875 | 15 / 4 | -12.669948768615722 [-13.991628990758004, -11.508939124428448] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − geoprune_50 | 200 | 0.16166666666666665 [0.09547738693467336, 0.2261306532663317] | 9.999000099990002e-05 | 0.005599440055994401 | — | -34.898806495666506 [-36.147380403518675, -33.656405212076464] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − geoprune_adapt_50 | 400 | 0.0275 [0.0024509803921568627, 0.0532994923857868] | 0.06142834573984146 | 1.0 | 20 / 9 | -103.07531656265259 [-157.2341147797082, -59.85997749761973] | 0.000999900009999 | 0.012998700129987 |
| DocVQA | clearexit_L5_adapt_50 − geoprune_adapt_50 | 200 | -0.001460044321802787 [-0.025745500505449687, 0.02305011374741329] | 0.9036096390360964 | 1.0 | — | -462.412878036499 [-533.9464943270998, -409.5349756916915] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − geoprune_adapt_50 | 200 | 0.015 [-0.015151515151515152, 0.04830917874396135] | 0.5078125 | 1.0 | 6 / 3 | -13.483685836791992 [-14.910616691931933, -12.226538467084684] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − geoprune_adapt_50 | 200 | 0.14833333333333334 [0.08375209380234505, 0.21212121212121207] | 9.999000099990002e-05 | 0.005599440055994401 | — | -37.23475082397461 [-38.482512041129134, -35.97557573844962] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − naive_resize_50 | 400 | 0.0125 [-0.017676767676767676, 0.04444719471947191] | 0.5113757815852296 | 1.0 | 21 / 16 | 43.637780265808104 [28.099163126367355, 62.820570741090165] | 0.00019998000199980003 | 0.006799320067993201 |
| DocVQA | clearexit_L5_adapt_50 − naive_resize_50 | 200 | 0.0014392820665586898 [-0.02831746485706245, 0.03180369579865295] | 0.9232076792320768 | 1.0 | — | 186.4262007522583 [166.91628202830776, 212.74949416429055] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − naive_resize_50 | 200 | 0.03 [-0.014925373134328358, 0.07389162561576355] | 0.26317596435546875 | 1.0 | 13 / 7 | 18.240780487060547 [17.051966806449695, 19.36152951521801] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − naive_resize_50 | 200 | -0.026666666666666665 [-0.07500000000000001, 0.020100502512562814] | 0.291970802919708 | 1.0 | — | 26.17132526397705 [25.292644345226574, 27.069157719252697] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − naive_resize_adapt_50 | 400 | -0.01 [-0.0275, 0.007389162561576354] | 0.4239501953125 | 1.0 | 5 / 9 | 42.152376918792726 [26.763234315087097, 61.16392859820599] | 0.00019998000199980003 | 0.006799320067993201 |
| DocVQA | clearexit_L5_adapt_50 − naive_resize_adapt_50 | 200 | 0.00206428206655869 [-0.024536202855773927, 0.02969390318533336] | 0.8782121787821218 | 1.0 | — | 176.05820678710938 [157.33439585477618, 201.55976643667145] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − naive_resize_adapt_50 | 200 | -0.005 [-0.025510204081632654, 0.015151515151515152] | 1.0 | 1.0 | 2 / 3 | 17.22504234313965 [16.22633569286224, 18.19079891243562] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − naive_resize_adapt_50 | 200 | -0.025000000000000005 [-0.07333333333333333, 0.021558872305140964] | 0.31056894310568944 | 1.0 | — | 25.781746520996094 [24.877546951638994, 26.715019184501315] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − pixelprune_tau0 | 400 | -0.02 [-0.0374088216957606, -0.0049261083743842365] | 0.03857421875 | 1.0 | 2 / 10 | 9.470292167663574 [-32.935287322888406, 63.397112368527154] | 0.7062293770622937 | 0.7062293770622937 |
| DocVQA | clearexit_L5_adapt_50 − pixelprune_tau0 | 200 | -0.0021276362135996675 [-0.0248825082134806, 0.02067232104602844] | 0.8489151084891511 | 1.0 | — | -136.3584203338623 [-232.53394436084275, -32.07932116369217] | 0.007499250074992501 | 0.044995500449955005 |
| ChartQA | clearexit_L5_adapt_50 − pixelprune_tau0 | 200 | 0.0 [-0.02, 0.02] | 1.0 | 1.0 | 2 / 2 | 7.847658233642578 [5.603226405035754, 9.783178242770552] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − pixelprune_tau0 | 200 | -0.06333333333333334 [-0.10887772194304857, -0.021452145214521455] | 0.0057994200579942 | 0.2667733226677332 | — | -75.68520275115966 [-78.26374272914886, -73.00200003881166] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − pixelprune_tau_50 | 400 | 0.19 [0.14598026770213005, 0.23484848484848486] | 1.1976554450525877e-16 | 7.78476039284182e-15 | 85 / 9 | 90.11546743392944 [45.02868761422561, 147.18021615557507] | 0.0032996700329967 | 0.029697030296970302 |
| DocVQA | clearexit_L5_adapt_50 − pixelprune_tau_50 | 200 | 0.014517385431421977 [-0.011665609308399561, 0.043705384591666625] | 0.2927707229277072 | 1.0 | — | 241.9595330810547 [174.83169736219912, 322.1472653174749] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − pixelprune_tau_50 | 200 | 0.025 [-0.005076142131979695, 0.05970149253731343] | 0.2265625 | 1.0 | 8 / 3 | 17.148158645629884 [15.787755573638043, 18.648805442734144] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − pixelprune_tau_50 | 200 | 0.025 [-0.02499999999999999, 0.07628524046434494] | 0.3321667833216678 | 1.0 | — | 6.393847846984864 [1.5061187772750857, 11.180999530619712] | 0.009499050094990502 | 0.04749525047495251 |
| OCRBench | clearexit_L5_adapt_50 − previt_grad_50 | 400 | 0.15 [0.10891089108910891, 0.1919191919191919] | 6.813783012674701e-12 | 4.1564076377315676e-10 | 71 / 11 | 37.4343151473999 [22.784673140542893, 55.641133455442414] | 0.00029997000299970003 | 0.006799320067993201 |
| DocVQA | clearexit_L5_adapt_50 − previt_grad_50 | 200 | 0.0030669842150675107 [-0.02302400334657671, 0.030392645288171344] | 0.8135186481351865 | 1.0 | — | 160.92993099212646 [142.52882325267794, 186.10295015322924] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − previt_grad_50 | 200 | 0.08 [0.030303030303030304, 0.12871287128712872] | 0.002493917942047119 | 0.11970806121826172 | 21 / 5 | 16.168897399902345 [15.175355018842337, 17.13512183967339] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − previt_grad_50 | 200 | 0.008333333333333337 [-0.038525963149078725, 0.05638474295190713] | 0.7539246075392461 | 1.0 | — | 21.684317359924318 [20.94133258857537, 22.43271588767833] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 400 | -0.0025 [-0.02000125313283208, 0.015037593984962405] | 1.0 | 1.0 | 6 / 7 | 36.473332443237304 [22.360242855777997, 54.12355977930079] | 0.00039996000399960006 | 0.006799320067993201 |
| DocVQA | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 200 | 0.01258108424547189 [-0.017872167944215398, 0.04522020364025092] | 0.41185881411858816 | 1.0 | — | 150.81838222503663 [133.11201210039175, 174.99809592259604] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 200 | 0.03 [-0.009950248756218905, 0.07] | 0.210113525390625 | 1.0 | 11 / 5 | 14.45356716156006 [13.600761227402032, 15.273971433775523] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 200 | 0.005 [-0.039603960396039604, 0.04951110782720054] | 0.8464153584641536 | 1.0 | — | 20.080026092529298 [19.35133691026925, 20.841601747541283] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − random_early_50 | 400 | 0.3825 [0.3299492385786802, 0.4350028625954198] | 1.966143827196667e-37 | 1.3369778024937335e-35 | 162 / 9 | -8.295079612731934 [-16.227825941970735, -2.0012830099450034] | 0.022997700229977002 | 0.068993100689931 |
| DocVQA | clearexit_L5_adapt_50 − random_early_50 | 200 | 0.25489126001713347 [0.19826612247844705, 0.31253744560578345] | 9.999000099990002e-05 | 0.005599440055994401 | — | -40.86065704345703 [-51.0765898491335, -33.42507412598484] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − random_early_50 | 200 | 0.295 [0.22333644564845745, 0.36585365853658536] | 4.119230997967627e-14 | 2.636307838699281e-12 | 64 / 5 | 12.178249092102051 [11.310562315812318, 12.990797893006597] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − random_early_50 | 200 | 0.2383333333333333 [0.16835016835016833, 0.3069339446259897] | 9.999000099990002e-05 | 0.005599440055994401 | — | 5.723592834472656 [5.30590644265412, 6.163377772331238] | 9.999000099990002e-05 | 0.006799320067993201 |
| OCRBench | clearexit_L5_adapt_50 − uniform_grid_50 | 400 | 0.2775 [0.22879177377892032, 0.32673267326732675] | 3.98143732417019e-27 | 2.6675630071940273e-25 | 118 / 7 | -8.839150104522705 [-16.792945691063576, -2.58216058529156] | 0.016998300169983 | 0.067993200679932 |
| DocVQA | clearexit_L5_adapt_50 − uniform_grid_50 | 200 | 0.12806501757755942 [0.08432348546063538, 0.17273538762968207] | 9.999000099990002e-05 | 0.005599440055994401 | — | -40.913805923461915 [-50.86458791996451, -33.46239515728725] | 9.999000099990002e-05 | 0.006799320067993201 |
| ChartQA | clearexit_L5_adapt_50 − uniform_grid_50 | 200 | 0.28 [0.21105527638190955, 0.3497536945812808] | 2.6307135723296904e-13 | 1.657349550567705e-11 | 61 / 5 | 11.718804016113282 [10.834700101470288, 12.56252810939613] | 9.999000099990002e-05 | 0.006799320067993201 |
| TextVQA | clearexit_L5_adapt_50 − uniform_grid_50 | 200 | 0.16166666666666668 [0.095, 0.22824302134646962] | 9.999000099990002e-05 | 0.005599440055994401 | — | 5.307660102844238 [4.8733215437995065, 5.759939527228413] | 9.999000099990002e-05 | 0.006799320067993201 |

</details>

The six-task equal-floor comparison includes MMBench and CV-Bench-Count. All five adaptive policies realize the same final K on 1320/1320 prompts. Full supplies the native reference.

### Qwen4 six-task equal-floor discovery

| Subset | Arm | Scheduled | Scored n | Score | Equal task score | Model mean ms | Model p95 ms | Paired n vs full | Model speedup vs full | ViT ms | LLM prefill ms | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scheduled | clearexit_L5_adapt_50 | 1320 | 1320 | 0.826044 | 0.817121 | 262.889 | 832.202 | 1320 | 1.68026 | 133.697 | 126.893 | 0.725526 |
| scheduled | clearexit_adapt_50 | 1320 | 1320 | 0.824234 | 0.816518 | 279.253 | 901.34 | 1320 | 1.5818 | 149.743 | 127.338 | 0.725526 |
| scheduled | divprune_adapt_50 | 1320 | 1320 | 0.801661 | 0.796133 | 412.066 | 1325.86 | 1320 | 1.07197 | 285.876 | 123.669 | 0.725526 |
| scheduled | full | 1320 | 1320 | 0.846016 | 0.836868 | 441.722 | 1573.14 | 1320 | 1 | 221.503 | 217.41 | 1 |
| scheduled | geoprune_adapt_50 | 1320 | 1320 | 0.7947 | 0.788337 | 375.537 | 1295.63 | 1320 | 1.17624 | 248.585 | 124.454 | 0.725526 |
| scheduled | previt_grad_adapt_50 | 1320 | 1320 | 0.818835 | 0.808219 | 222.153 | 682.917 | 1320 | 1.98836 | 93.2721 | 126.588 | 0.725526 |

### Qwen4 six-task equal-floor discovery by dataset

| Dataset | Arm | Scheduled | Scored n | Score | Model mean ms |
| --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_L5_adapt_50 | 400 | 400 | 0.8325 | 239.068 |
| OCRBench | clearexit_adapt_50 | 400 | 400 | 0.8275 | 254.714 |
| OCRBench | divprune_adapt_50 | 400 | 400 | 0.7975 | 412.616 |
| OCRBench | full | 400 | 400 | 0.8525 | 397.131 |
| OCRBench | geoprune_adapt_50 | 400 | 400 | 0.805 | 342.144 |
| OCRBench | previt_grad_adapt_50 | 400 | 400 | 0.835 | 202.595 |
| DocVQA | clearexit_L5_adapt_50 | 200 | 200 | 0.925226 | 804.547 |
| DocVQA | clearexit_adapt_50 | 200 | 200 | 0.926608 | 872.994 |
| DocVQA | divprune_adapt_50 | 200 | 200 | 0.872632 | 1359.33 |
| DocVQA | full | 200 | 200 | 0.930374 | 1533.71 |
| DocVQA | geoprune_adapt_50 | 200 | 200 | 0.926686 | 1266.96 |
| DocVQA | previt_grad_adapt_50 | 200 | 200 | 0.912645 | 653.728 |
| ChartQA | clearexit_L5_adapt_50 | 200 | 200 | 0.81 | 116.162 |
| ChartQA | clearexit_adapt_50 | 200 | 200 | 0.795 | 117.366 |
| ChartQA | divprune_adapt_50 | 200 | 200 | 0.755 | 128.886 |
| ChartQA | full | 200 | 200 | 0.82 | 136.402 |
| ChartQA | geoprune_adapt_50 | 200 | 200 | 0.795 | 129.645 |
| ChartQA | previt_grad_adapt_50 | 200 | 200 | 0.78 | 101.708 |
| TextVQA | clearexit_L5_adapt_50 | 200 | 200 | 0.761667 | 141.603 |
| TextVQA | clearexit_adapt_50 | 200 | 200 | 0.768333 | 147.545 |
| TextVQA | divprune_adapt_50 | 200 | 200 | 0.778333 | 185.35 |
| TextVQA | full | 200 | 200 | 0.828333 | 222.496 |
| TextVQA | geoprune_adapt_50 | 200 | 200 | 0.613333 | 178.837 |
| TextVQA | previt_grad_adapt_50 | 200 | 200 | 0.756667 | 121.523 |
| MMBench | clearexit_L5_adapt_50 | 200 | 200 | 0.865 | 96.7415 |
| MMBench | clearexit_adapt_50 | 200 | 200 | 0.865 | 95.3883 |
| MMBench | divprune_adapt_50 | 200 | 200 | 0.865 | 97.0694 |
| MMBench | full | 200 | 200 | 0.865 | 96.0854 |
| MMBench | geoprune_adapt_50 | 200 | 200 | 0.865 | 97.0714 |
| MMBench | previt_grad_adapt_50 | 200 | 200 | 0.865 | 96.8531 |
| CV-Bench-Count | clearexit_L5_adapt_50 | 120 | 120 | 0.708333 | 163.127 |
| CV-Bench-Count | clearexit_adapt_50 | 120 | 120 | 0.716667 | 167.253 |
| CV-Bench-Count | divprune_adapt_50 | 120 | 120 | 0.708333 | 206.288 |
| CV-Bench-Count | full | 120 | 120 | 0.725 | 220.689 |
| CV-Bench-Count | geoprune_adapt_50 | 120 | 120 | 0.725 | 202.9 |
| CV-Bench-Count | previt_grad_adapt_50 | 120 | 120 | 0.7 | 145.35 |

### Qwen4 six-task equal-floor discovery paired contrasts

Holm adjustment uses the **qwen4_six discovery** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_L5_adapt_50 − clearexit_adapt_50 | 1320 | 0.0018108574901461543 [-0.005185884427041858, 0.008842062722314028] | 0.6177382261773823 | 0.6177382261773823 | -16.36470663475268 [-19.381581049127348, -13.871131644880323] | 9.999000099990002e-05 | 0.0004999500049995 |
| clearexit_L5_adapt_50 − divprune_adapt_50 | 1320 | 0.024382883536525443 [0.00942891308114306, 0.03930772268484602] | 0.0012998700129987 | 0.0038996100389961 | -149.17775980053526 [-189.90105869203794, -115.58403664141457] | 9.999000099990002e-05 | 0.0004999500049995 |
| clearexit_L5_adapt_50 − full | 1320 | -0.019971949844261674 [-0.030104952921288217, -0.010150766882309455] | 9.999000099990002e-05 | 0.0004999500049995 | -178.83331333507192 [-206.22235659279661, -155.80417732502087] | 9.999000099990002e-05 | 0.0004999500049995 |
| clearexit_L5_adapt_50 − geoprune_adapt_50 | 1320 | 0.03134443772901978 [0.016916509523686014, 0.045284867888410386] | 9.999000099990002e-05 | 0.0004999500049995 | -112.64787004066235 [-131.75820674471393, -96.69615248136839] | 9.999000099990002e-05 | 0.0004999500049995 |
| clearexit_L5_adapt_50 − previt_grad_adapt_50 | 1320 | 0.007209255188707863 [-0.004436904617833501, 0.018955501227356838] | 0.22667733226677333 | 0.45335466453354667 | 40.7352551835956 [35.476467797322016, 47.09689251457464] | 9.999000099990002e-05 | 0.0004999500049995 |

### Qwen4 six-task equal-floor discovery within-task contrasts

<details>
<summary>Show 30 paired contrasts</summary>

Holm adjustment uses the **qwen4_six discovery by task** family.

| Dataset | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_L5_adapt_50 − clearexit_adapt_50 | 400 | 0.005 [-0.00738961868272213, 0.017412935323383085] | 0.6875 | 1.0 | 4 / 2 | -15.645453681945801 [-24.16007305922576, -8.792835758372293] | 0.0013998600139986002 | 0.006999300069993001 |
| DocVQA | clearexit_L5_adapt_50 − clearexit_adapt_50 | 200 | -0.0013816738983687166 [-0.013770934910262997, 0.00747275714834814] | 0.8097190280971903 | 1.0 | — | -68.4471183013916 [-79.18461589300517, -60.36988513561614] | 9.999000099990002e-05 | 0.0029997000299970007 |
| ChartQA | clearexit_L5_adapt_50 − clearexit_adapt_50 | 200 | 0.015 [-0.010050251256281407, 0.04060913705583756] | 0.453125 | 1.0 | 5 / 2 | -1.204190788269043 [-1.6131928609219062, -0.812027520362777] | 9.999000099990002e-05 | 0.0029997000299970007 |
| TextVQA | clearexit_L5_adapt_50 − clearexit_adapt_50 | 200 | -0.006666666666666665 [-0.03350083752093802, 0.019801980198019802] | 0.6592340765923408 | 1.0 | — | -5.942320899963379 [-6.328432412118623, -5.565421028118037] | 9.999000099990002e-05 | 0.0029997000299970007 |
| MMBench | clearexit_L5_adapt_50 − clearexit_adapt_50 | 200 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 1.3531262969970703 [1.000714209806997, 1.6774385753729055] | 9.999000099990002e-05 | 0.0029997000299970007 |
| CV-Bench-Count | clearexit_L5_adapt_50 − clearexit_adapt_50 | 120 | -0.008333333333333333 [-0.025, 0.0] | 1.0 | 1.0 | 0 / 1 | -4.1260878880818685 [-7.178185741106669, -1.4061823876698816] | 0.006299370062993701 | 0.015598440155984402 |
| OCRBench | clearexit_L5_adapt_50 − divprune_adapt_50 | 400 | 0.035 [0.007352941176470588, 0.06435643564356436] | 0.020061607006937265 | 0.5416633891873062 | 23 / 9 | -173.54794120788574 [-286.4708436283993, -84.17711980267197] | 0.0038996100389961006 | 0.015598440155984402 |
| DocVQA | clearexit_L5_adapt_50 − divprune_adapt_50 | 200 | 0.05259369800773456 [0.014974767495777617, 0.09201201604889252] | 0.008399160083991601 | 0.23517648235176483 | — | -554.7807270050049 [-713.8123744740917, -441.99711248305726] | 9.999000099990002e-05 | 0.0029997000299970007 |
| ChartQA | clearexit_L5_adapt_50 − divprune_adapt_50 | 200 | 0.055 [0.01, 0.1024390243902439] | 0.02660369873046875 | 0.6916961669921875 | 16 / 5 | -12.724072303771973 [-14.59799983949808, -10.99693008474714] | 9.999000099990002e-05 | 0.0029997000299970007 |
| TextVQA | clearexit_L5_adapt_50 − divprune_adapt_50 | 200 | -0.016666666666666666 [-0.06633499170812604, 0.03166666666666666] | 0.5161483851614839 | 1.0 | — | -43.74762767791748 [-45.01049761247247, -42.47914785157532] | 9.999000099990002e-05 | 0.0029997000299970007 |
| MMBench | clearexit_L5_adapt_50 − divprune_adapt_50 | 200 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | -0.3279262161254883 [-0.4844827165216359, -0.17476327864750166] | 0.00019998000199980003 | 0.0029997000299970007 |
| CV-Bench-Count | clearexit_L5_adapt_50 − divprune_adapt_50 | 120 | 0.0 [-0.025, 0.025] | 1.0 | 1.0 | 1 / 1 | -43.16163177490235 [-62.4857443857193, -25.72674733956656] | 9.999000099990002e-05 | 0.0029997000299970007 |
| OCRBench | clearexit_L5_adapt_50 − full | 400 | -0.02 [-0.0375, -0.004901960784313725] | 0.03857421875 | 0.96435546875 | 2 / 10 | -158.06224433898925 [-235.65845573988864, -95.14676813775955] | 0.00039996000399960006 | 0.0031996800319968005 |
| DocVQA | clearexit_L5_adapt_50 − full | 200 | -0.005148202305460371 [-0.02830450084933176, 0.018719703869524876] | 0.6595340465953404 | 1.0 | — | -729.15912940979 [-829.8195768385558, -653.4392979588171] | 9.999000099990002e-05 | 0.0029997000299970007 |
| ChartQA | clearexit_L5_adapt_50 − full | 200 | -0.01 [-0.039603960396039604, 0.015151515151515152] | 0.7265625 | 1.0 | 3 / 5 | -20.240681953430176 [-23.84499888803463, -16.87459148174615] | 9.999000099990002e-05 | 0.0029997000299970007 |
| TextVQA | clearexit_L5_adapt_50 − full | 200 | -0.06666666666666668 [-0.1116802805280528, -0.02512562814070352] | 0.0031996800319968005 | 0.09279072092790722 | — | -80.89383834838867 [-83.10975033263405, -78.62002077771177] | 9.999000099990002e-05 | 0.0029997000299970007 |
| MMBench | clearexit_L5_adapt_50 − full | 200 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 0.656059341430664 [0.19590704817941057, 1.0936517728466648] | 0.0047995200479952005 | 0.015598440155984402 |
| CV-Bench-Count | clearexit_L5_adapt_50 − full | 120 | -0.016666666666666666 [-0.041666666666666664, 0.0] | 0.5 | 1.0 | 0 / 2 | -57.562981605529785 [-87.98553917407989, -29.943152882258097] | 0.00019998000199980003 | 0.0029997000299970007 |
| OCRBench | clearexit_L5_adapt_50 − geoprune_adapt_50 | 400 | 0.0275 [0.0024509803921568627, 0.0532994923857868] | 0.06142834573984146 | 1.0 | 20 / 9 | -103.07531656265259 [-157.2341147797082, -59.85997749761973] | 0.000999900009999 | 0.0059994000599940004 |
| DocVQA | clearexit_L5_adapt_50 − geoprune_adapt_50 | 200 | -0.001460044321802787 [-0.025745500505449687, 0.02305011374741329] | 0.9036096390360964 | 1.0 | — | -462.412878036499 [-533.9464943270998, -409.5349756916915] | 9.999000099990002e-05 | 0.0029997000299970007 |
| ChartQA | clearexit_L5_adapt_50 − geoprune_adapt_50 | 200 | 0.015 [-0.015151515151515152, 0.04830917874396135] | 0.5078125 | 1.0 | 6 / 3 | -13.483685836791992 [-14.910616691931933, -12.226538467084684] | 9.999000099990002e-05 | 0.0029997000299970007 |
| TextVQA | clearexit_L5_adapt_50 − geoprune_adapt_50 | 200 | 0.14833333333333334 [0.08375209380234505, 0.21212121212121207] | 9.999000099990002e-05 | 0.0029997000299970007 | — | -37.23475082397461 [-38.482512041129134, -35.97557573844962] | 9.999000099990002e-05 | 0.0029997000299970007 |
| MMBench | clearexit_L5_adapt_50 − geoprune_adapt_50 | 200 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | -0.3299652862548828 [-0.498335355611318, -0.1654652293036444] | 0.00019998000199980003 | 0.0029997000299970007 |
| CV-Bench-Count | clearexit_L5_adapt_50 − geoprune_adapt_50 | 120 | -0.016666666666666666 [-0.05, 0.016666666666666666] | 0.625 | 1.0 | 1 / 3 | -39.7733819325765 [-59.12856745878855, -22.249500077565518] | 9.999000099990002e-05 | 0.0029997000299970007 |
| OCRBench | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 400 | -0.0025 [-0.02000125313283208, 0.015037593984962405] | 1.0 | 1.0 | 6 / 7 | 36.473332443237304 [22.360242855777997, 54.12355977930079] | 0.00039996000399960006 | 0.0031996800319968005 |
| DocVQA | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 200 | 0.01258108424547189 [-0.017872167944215398, 0.04522020364025092] | 0.41185881411858816 | 1.0 | — | 150.81838222503663 [133.11201210039175, 174.99809592259604] | 9.999000099990002e-05 | 0.0029997000299970007 |
| ChartQA | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 200 | 0.03 [-0.009950248756218905, 0.07] | 0.210113525390625 | 1.0 | 11 / 5 | 14.45356716156006 [13.600761227402032, 15.273971433775523] | 9.999000099990002e-05 | 0.0029997000299970007 |
| TextVQA | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 200 | 0.005 [-0.039603960396039604, 0.04951110782720054] | 0.8464153584641536 | 1.0 | — | 20.080026092529298 [19.35133691026925, 20.841601747541283] | 9.999000099990002e-05 | 0.0029997000299970007 |
| MMBench | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 200 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | -0.11160057067871093 [-0.3097021399996239, 0.07975762280060868] | 0.2578742125787421 | 0.2578742125787421 |
| CV-Bench-Count | clearexit_L5_adapt_50 − previt_grad_adapt_50 | 120 | 0.008333333333333333 [-0.016666666666666666, 0.041666666666666664] | 1.0 | 1.0 | 2 / 1 | 17.776074028015138 [12.414912238121033, 23.779511896769208] | 9.999000099990002e-05 | 0.0029997000299970007 |

</details>

### Qwen3-VL-8B four-task discovery

| Subset | Arm | Scheduled | Scored n | Score | Equal task score | Model mean ms | Model p95 ms | Paired n vs full | Model speedup vs full | ViT ms | LLM prefill ms | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scheduled | clearexit_L8_adapt_50 | 610 | 610 | 0.873021 | 0.875464 | 503.566 | 1399.21 | 605 | 1.61283 | 255.53 | 245.646 | 0.752558 |
| common full completers | clearexit_L8_adapt_50 | 605 | 605 | 0.871972 | 0.874753 | 423.744 | 1385.84 | 605 | 1.61283 | 196.165 | 225.228 | 0.754634 |
| scheduled | clearexit_L8_eq_50 | 610 | 610 | 0.833532 | 0.848031 | 488.11 | 1387.39 | 605 | 1.66804 | 252.841 | 233.01 | 0.500522 |
| common full completers | clearexit_L8_eq_50 | 605 | 605 | 0.832157 | 0.847096 | 409.719 | 1370.78 | 605 | 1.66804 | 194.924 | 212.573 | 0.500526 |
| scheduled | clearexit_adapt_50 | 610 | 610 | 0.871467 | 0.872405 | 546.095 | 1531.41 | 605 | 1.50535 | 297.74 | 245.965 | 0.752558 |
| common full completers | clearexit_adapt_50 | 605 | 605 | 0.870404 | 0.871672 | 453.998 | 1515.63 | 605 | 1.50535 | 226.072 | 225.576 | 0.754634 |
| scheduled | clearexit_eq_35 | 610 | 610 | 0.813743 | 0.827215 | 466.457 | 1307.81 | 605 | 1.76941 | 283.93 | 180.29 | 0.352369 |
| common full completers | clearexit_eq_35 | 605 | 605 | 0.812203 | 0.826088 | 386.245 | 1274.09 | 605 | 1.76941 | 217.348 | 166.697 | 0.352388 |
| scheduled | clearexit_eq_50 | 610 | 610 | 0.850304 | 0.858511 | 530.677 | 1510.66 | 605 | 1.55276 | 295.169 | 233.263 | 0.500522 |
| common full completers | clearexit_eq_50 | 605 | 605 | 0.849067 | 0.857636 | 440.136 | 1496.82 | 605 | 1.55276 | 225.091 | 212.841 | 0.500526 |
| scheduled | dart_50 | 610 | 610 | 0.708391 | 0.71608 | 649.244 | 1904.78 | 605 | 1.31612 | 412.174 | 234.763 | 0.500522 |
| common full completers | dart_50 | 605 | 605 | 0.707634 | 0.716101 | 519.276 | 1871.56 | 605 | 1.31612 | 302.667 | 214.34 | 0.500526 |
| scheduled | divprune_50 | 610 | 610 | 0.821548 | 0.829551 | 757.259 | 1985.67 | 605 | 1.22886 | 529.28 | 225.666 | 0.500522 |
| common full completers | divprune_50 | 605 | 605 | 0.820073 | 0.82843 | 556.147 | 1959.59 | 605 | 1.22886 | 348.551 | 205.321 | 0.500526 |
| scheduled | divprune_adapt_50 | 610 | 610 | 0.84286 | 0.845801 | 776.458 | 2011.78 | 605 | 1.1942 | 536 | 237.858 | 0.752558 |
| common full completers | divprune_adapt_50 | 605 | 605 | 0.841561 | 0.844801 | 572.29 | 1982.55 | 605 | 1.1942 | 352.322 | 217.408 | 0.754634 |
| scheduled | full | 610 | 605 | 0.875294 | 0.875762 | 683.427 | 2464.94 | 605 | 1 | 302.083 | 378.231 | 1 |
| common full completers | full | 605 | 605 | 0.875294 | 0.875762 | 683.427 | 2464.94 | 605 | 1 | 302.083 | 378.231 | 1 |
| scheduled | geoprune_50 | 610 | 610 | 0.834319 | 0.847948 | 699.563 | 2162.14 | 605 | 1.20452 | 468.468 | 228.777 | 0.500522 |
| common full completers | geoprune_50 | 605 | 605 | 0.83295 | 0.847007 | 567.385 | 2110.49 | 605 | 1.20452 | 356.64 | 208.463 | 0.500526 |
| scheduled | previt_grad_50 | 610 | 610 | 0.813435 | 0.835491 | 394.244 | 1101.81 | 605 | 2.00117 | 158.472 | 233.533 | 0.500522 |
| common full completers | previt_grad_50 | 605 | 605 | 0.811893 | 0.834401 | 341.514 | 1097.34 | 605 | 2.00117 | 126.135 | 213.178 | 0.500526 |
| scheduled | previt_grad_adapt_50 | 610 | 610 | 0.874911 | 0.878949 | 409.706 | 1115.04 | 605 | 1.91922 | 161.435 | 245.885 | 0.752558 |
| common full completers | previt_grad_adapt_50 | 605 | 605 | 0.873877 | 0.878266 | 356.097 | 1109.02 | 605 | 1.91922 | 128.288 | 225.461 | 0.754634 |

### Qwen3-VL-8B four-task discovery by dataset

| Dataset | Arm | Scheduled | Scored n | Score | Model mean ms |
| --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_L8_adapt_50 | 250 | 250 | 0.864 | 398.864 |
| OCRBench | clearexit_L8_eq_50 | 250 | 250 | 0.78 | 388.455 |
| OCRBench | clearexit_adapt_50 | 250 | 250 | 0.868 | 432.907 |
| OCRBench | clearexit_eq_35 | 250 | 250 | 0.764 | 377.707 |
| OCRBench | clearexit_eq_50 | 250 | 250 | 0.82 | 422.738 |
| OCRBench | dart_50 | 250 | 250 | 0.68 | 520.651 |
| OCRBench | divprune_50 | 250 | 250 | 0.792 | 651.366 |
| OCRBench | divprune_adapt_50 | 250 | 250 | 0.832 | 664.984 |
| OCRBench | full | 250 | 247 | 0.874494 | 416.725 |
| OCRBench | geoprune_50 | 250 | 250 | 0.784 | 545.291 |
| OCRBench | previt_grad_50 | 250 | 250 | 0.732 | 313.197 |
| OCRBench | previt_grad_adapt_50 | 250 | 250 | 0.86 | 323.455 |
| DocVQA | clearexit_L8_adapt_50 | 120 | 120 | 0.929524 | 1389.23 |
| DocVQA | clearexit_L8_eq_50 | 120 | 120 | 0.937123 | 1372.69 |
| DocVQA | clearexit_adapt_50 | 120 | 120 | 0.921622 | 1528.3 |
| DocVQA | clearexit_eq_35 | 120 | 120 | 0.903192 | 1298.14 |
| DocVQA | clearexit_eq_50 | 120 | 120 | 0.922379 | 1510.9 |
| DocVQA | dart_50 | 120 | 120 | 0.73432 | 1911.17 |
| DocVQA | divprune_50 | 120 | 120 | 0.884537 | 2176.32 |
| DocVQA | divprune_adapt_50 | 120 | 120 | 0.884537 | 2204.31 |
| DocVQA | full | 120 | 118 | 0.936886 | 2221.91 |
| DocVQA | geoprune_50 | 120 | 120 | 0.932791 | 2100.59 |
| DocVQA | previt_grad_50 | 120 | 120 | 0.934962 | 1078.42 |
| DocVQA | previt_grad_adapt_50 | 120 | 120 | 0.939129 | 1089.58 |
| ChartQA | clearexit_L8_adapt_50 | 120 | 120 | 0.808333 | 198.988 |
| ChartQA | clearexit_L8_eq_50 | 120 | 120 | 0.758333 | 175.525 |
| ChartQA | clearexit_adapt_50 | 120 | 120 | 0.8 | 204.734 |
| ChartQA | clearexit_eq_35 | 120 | 120 | 0.758333 | 162.869 |
| ChartQA | clearexit_eq_50 | 120 | 120 | 0.783333 | 180.733 |
| ChartQA | dart_50 | 120 | 120 | 0.591667 | 184.403 |
| ChartQA | divprune_50 | 120 | 120 | 0.75 | 191.74 |
| ChartQA | divprune_adapt_50 | 120 | 120 | 0.766667 | 216.654 |
| ChartQA | full | 120 | 120 | 0.791667 | 262.311 |
| ChartQA | geoprune_50 | 120 | 120 | 0.783333 | 196.406 |
| ChartQA | previt_grad_50 | 120 | 120 | 0.8 | 153.769 |
| ChartQA | previt_grad_adapt_50 | 120 | 120 | 0.816667 | 178.634 |
| MMBench | clearexit_L8_adapt_50 | 120 | 120 | 0.9 | 140.607 |
| MMBench | clearexit_L8_eq_50 | 120 | 120 | 0.916667 | 123.727 |
| MMBench | clearexit_adapt_50 | 120 | 120 | 0.9 | 141.061 |
| MMBench | clearexit_eq_35 | 120 | 120 | 0.883333 | 123.255 |
| MMBench | clearexit_eq_50 | 120 | 120 | 0.908333 | 125.275 |
| MMBench | dart_50 | 120 | 120 | 0.858333 | 120.06 |
| MMBench | divprune_50 | 120 | 120 | 0.891667 | 124.326 |
| MMBench | divprune_adapt_50 | 120 | 120 | 0.9 | 140.642 |
| MMBench | full | 120 | 120 | 0.9 | 140.664 |
| MMBench | geoprune_50 | 120 | 120 | 0.891667 | 123.089 |
| MMBench | previt_grad_50 | 120 | 120 | 0.875 | 119.393 |
| MMBench | previt_grad_adapt_50 | 120 | 120 | 0.9 | 140.6 |

### Qwen3-VL-8B four-task discovery paired contrasts

Holm adjustment uses the **qwen3_8b_legacy discovery** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_eq_50 − clearexit_L8_adapt_50 | 610 | -0.022717033106567832 [-0.04066871669564102, -0.005036217301189693] | 0.0124987501249875 | 0.08189181081891811 | 27.11115551307553 [18.67196434082255, 37.14827386294666] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − clearexit_L8_eq_50 | 610 | 0.01677162956909123 [0.0021303749563080913, 0.031974385862202054] | 0.024797520247975203 | 0.08189181081891811 | 42.56735475884109 [33.028608473871806, 53.919534247169985] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − clearexit_adapt_50 | 610 | -0.021162444113263783 [-0.037916553808584094, -0.004768232379986073] | 0.014798520147985201 | 0.08189181081891811 | -15.41743046494781 [-17.471228101065783, -13.561406527986652] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − clearexit_eq_35 | 610 | 0.03656144812940159 [0.018715446854163428, 0.05495277460413298] | 9.999000099990002e-05 | 0.0010998900109989002 | 64.22024858818679 [55.75364515764372, 74.34620754929666] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − dart_50 | 610 | 0.14191326844069296 [0.10908787244282214, 0.1747718805087446] | 9.999000099990002e-05 | 0.0010998900109989002 | -118.56681667390417 [-155.0980460564156, -87.82843801567415] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − divprune_50 | 610 | 0.028755910755910753 [0.006470379117572801, 0.0518605593864913] | 0.011698830116988301 | 0.08189181081891811 | -226.58138165083088 [-329.46601038098476, -141.26355023117887] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − divprune_adapt_50 | 610 | 0.00744443534607469 [-0.01440128738075255, 0.029958711231888254] | 0.5048495150484952 | 0.5048495150484952 | -245.78047440325628 [-351.0967518206672, -157.91590135725517] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − full | 605 | -0.026226610854710026 [-0.0459328886065632, -0.007743263269049991] | 0.007099290070992901 | 0.05679432056794321 | -243.29095470333888 [-262.95156830395325, -225.59829347603474] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − geoprune_50 | 610 | 0.01598464659516101 [-0.004847543600946302, 0.03763621808789005] | 0.13538646135386462 | 0.27077292270772924 | -168.8857274164919 [-208.10859242336926, -136.08212477223765] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − previt_grad_50 | 610 | 0.03686892342630047 [0.015449356844763094, 0.05971282250320359] | 0.0013998600139986002 | 0.012598740125987402 | 136.4329768196481 [106.8739088567133, 171.65750716523848] | 9.999000099990002e-05 | 0.0010998900109989002 |
| clearexit_eq_50 − previt_grad_adapt_50 | 610 | -0.0246064864097651 [-0.044917911668650425, -0.0048200645804745545] | 0.0164983501649835 | 0.08189181081891811 | 120.97096480072521 [92.18391642982537, 155.4825105922523] | 9.999000099990002e-05 | 0.0010998900109989002 |

### Qwen3-VL-8B four-task discovery within-task contrasts

<details>
<summary>Show 44 paired contrasts</summary>

Holm adjustment uses the **qwen3_8b_legacy discovery by task** family.

| Dataset | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_eq_50 − clearexit_L8_adapt_50 | 250 | -0.044 [-0.08032128514056225, -0.008] | 0.02660369873046875 | 0.957733154296875 | 5 / 16 | 23.87452667236328 [8.059021478030235, 43.723767651742385] | 0.009799020097990201 | 0.039196080391960805 |
| DocVQA | clearexit_eq_50 − clearexit_L8_adapt_50 | 120 | -0.007144918291719823 [-0.025614401036521774, 0.00380809509688539] | 0.49605039496050396 | 1.0 | — | 121.66240723927815 [97.66877225240071, 155.72550077707754] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − clearexit_L8_adapt_50 | 120 | -0.025 [-0.06557377049180328, 0.008403361344537815] | 0.375 | 1.0 | 1 / 4 | -18.254106458028158 [-21.088336527152137, -15.39599599064506] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − clearexit_L8_adapt_50 | 120 | 0.008333333333333333 [-0.01694915254237288, 0.04065040650406504] | 1.0 | 1.0 | 2 / 1 | -15.331857490539551 [-18.232013328790984, -12.48807778636897] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − clearexit_L8_eq_50 | 250 | 0.04 [0.01593625498007968, 0.06772908366533864] | 0.00634765625 | 0.2412109375 | 11 / 1 | 34.28368206787109 [16.46516155312451, 56.77422811898839] | 0.0018998100189981002 | 0.017098290170982904 |
| DocVQA | clearexit_eq_50 − clearexit_L8_eq_50 | 120 | -0.014744216357119583 [-0.04113310524600847, 0.0033113391984359733] | 0.2606739326067393 | 1.0 | — | 138.2034008026123 [110.91702269429067, 177.00185918937296] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − clearexit_L8_eq_50 | 120 | 0.025 [-0.00847457627118644, 0.06557377049180328] | 0.375 | 1.0 | 4 / 1 | 5.208132044474284 [4.323888337902906, 6.116319861475627] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − clearexit_L8_eq_50 | 120 | -0.008333333333333333 [-0.04065040650406504, 0.01694915254237288] | 1.0 | 1.0 | 1 / 2 | 1.5481828689575194 [1.1505577008586285, 1.9804728914479737] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − clearexit_adapt_50 | 250 | -0.048 [-0.08130081300813008, -0.01593625498007968] | 0.007537841796875 | 0.278900146484375 | 3 / 15 | -10.168554382324219 [-14.379110828710589, -6.541558226219464] | 0.00019998000199980003 | 0.004399560043995601 |
| DocVQA | clearexit_eq_50 − clearexit_adapt_50 | 120 | 0.0007575757575757578 [0.0, 0.002331002331002332] | 0.5614438556144385 | 1.0 | — | -17.400112533569335 [-21.898217211041818, -13.721660290141841] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − clearexit_adapt_50 | 120 | -0.016666666666666666 [-0.05834558823529411, 0.02459016393442623] | 0.6875 | 1.0 | 2 / 4 | -24.00096549987793 [-26.777580345658695, -21.155803642280837] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − clearexit_adapt_50 | 120 | 0.008333333333333333 [-0.01694915254237288, 0.04065040650406504] | 1.0 | 1.0 | 2 / 1 | -15.786371866861979 [-18.626207903121127, -12.963417842227544] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − clearexit_eq_35 | 250 | 0.056 [0.028, 0.0873015873015873] | 0.000518798828125 | 0.020751953125 | 15 / 1 | 45.03169213867187 [28.54058629678065, 64.79116920807921] | 0.00019998000199980003 | 0.004399560043995601 |
| DocVQA | clearexit_eq_50 − clearexit_eq_35 | 120 | 0.019187361324458092 [-0.01070159918806232, 0.05182072829131652] | 0.21907809219078092 | 1.0 | — | 212.75251916249593 [188.37858197810286, 245.62524512642685] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − clearexit_eq_35 | 120 | 0.025 [-0.024793388429752067, 0.075] | 0.5078125 | 1.0 | 6 / 3 | 17.86480204264323 [15.350008127843186, 20.377456449578823] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − clearexit_eq_35 | 120 | 0.025 [-0.008403361344537815, 0.06401290322580626] | 0.375 | 1.0 | 4 / 1 | 2.019583829243978 [1.2673633785571081, 2.816453487536328] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − dart_50 | 250 | 0.14 [0.08366533864541832, 0.1952191235059761] | 3.3118847623803127e-06 | 0.00014572292954473376 | 46 / 11 | -97.91237353515625 [-173.0260017183341, -38.350879833323575] | 0.0057994200579942 | 0.028997100289971 |
| DocVQA | clearexit_eq_50 − dart_50 | 120 | 0.1880591145735227 [0.11841709400627355, 0.26269496550935273] | 9.999000099990002e-05 | 0.004299570042995701 | — | -400.2767058690389 [-519.1992617083404, -317.1648735940356] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − dart_50 | 120 | 0.19166666666666668 [0.10084033613445378, 0.28205128205128205] | 0.0001168418675661087 | 0.0049073584377765656 | 29 / 6 | -3.669078572591146 [-5.656290336375683, -1.8185905341273938] | 0.00019998000199980003 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − dart_50 | 120 | 0.05 [0.01639344262295082, 0.09243697478991597] | 0.03125 | 1.0 | 6 / 0 | 5.215244547526042 [4.701409836138708, 5.74874475033809] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − divprune_50 | 250 | 0.028 [-0.012048192771084338, 0.06910569105691057] | 0.24778856337070465 | 1.0 | 17 / 10 | -228.6279216003418 [-436.2562682683844, -64.4102524828388] | 0.015198480151984802 | 0.039196080391960805 |
| DocVQA | clearexit_eq_50 − divprune_50 | 120 | 0.037842546342546336 [0.000334809299895509, 0.07779093902241008] | 0.056194380561943806 | 1.0 | — | -665.423175684611 [-1011.0746417726398, -424.761198658679] | 0.0004999500049995 | 0.0059994000599940004 |
| ChartQA | clearexit_eq_50 − divprune_50 | 120 | 0.03333333333333333 [-0.025210084033613446, 0.09836065573770492] | 0.3876953125 | 1.0 | 8 / 4 | -11.006576029459636 [-13.136691863754594, -8.990705705229297] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − divprune_50 | 120 | 0.016666666666666666 [-0.01639344262295082, 0.05084745762711865] | 0.625 | 1.0 | 3 / 1 | 0.9492316563924154 [0.41225617780071017, 1.484011221466278] | 0.0010998900109989002 | 0.010998900109989003 |
| OCRBench | clearexit_eq_50 − divprune_adapt_50 | 250 | -0.012 [-0.052, 0.027888446215139442] | 0.6900379657745361 | 1.0 | 11 / 14 | -242.24531665039063 [-455.3343457144489, -73.94050527230522] | 0.012698730126987301 | 0.039196080391960805 |
| DocVQA | clearexit_eq_50 − divprune_adapt_50 | 120 | 0.037842546342546336 [0.000334809299895509, 0.07779093902241008] | 0.056194380561943806 | 1.0 | — | -693.4181954065958 [-1049.3059635075454, -445.0423941180237] | 0.0004999500049995 | 0.0059994000599940004 |
| ChartQA | clearexit_eq_50 − divprune_adapt_50 | 120 | 0.016666666666666666 [-0.04201680672268908, 0.08130081300813008] | 0.7744140625 | 1.0 | 7 / 5 | -35.92058308919271 [-38.51612585400808, -33.19361748893805] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − divprune_adapt_50 | 120 | 0.008333333333333333 [-0.01694915254237288, 0.04065040650406504] | 1.0 | 1.0 | 2 / 1 | -15.367556699117024 [-18.27454900203962, -12.528411288016121] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − full | 247 | -0.05668016194331984 [-0.09387755102040816, -0.023809523809523808] | 0.0025768280029296875 | 0.10049629211425781 | 3 / 17 | -127.68367029105121 [-170.164578505587, -90.81666393785592] | 9.999000099990002e-05 | 0.004399560043995601 |
| DocVQA | clearexit_eq_50 − full | 118 | -0.015822877687284468 [-0.038575521117537925, -0.0002744124168514438] | 0.09359064093590641 | 1.0 | — | -881.5023170729814 [-927.7892896336721, -834.6471336306881] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − full | 120 | -0.008333333333333333 [-0.06557377049180328, 0.042735042735042736] | 1.0 | 1.0 | 5 / 6 | -81.57709331512451 [-86.63062109268748, -76.21095269385393] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − full | 120 | 0.008333333333333333 [-0.01694915254237288, 0.04065040650406504] | 1.0 | 1.0 | 2 / 1 | -15.388636843363445 [-18.37224542571652, -12.463291304034703] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − geoprune_50 | 250 | 0.036 [-0.00796812749003984, 0.08] | 0.13604594767093658 | 1.0 | 19 / 10 | -122.55263931274413 [-203.52099754146116, -58.38573516893729] | 0.0020997900209979003 | 0.017098290170982904 |
| DocVQA | clearexit_eq_50 − geoprune_50 | 120 | -0.01041137980793153 [-0.030976582285255086, 0.0026672043010752605] | 0.23677632236776322 | 1.0 | — | -589.697889773051 [-717.5665887305157, -497.5304889971777] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − geoprune_50 | 120 | 0.0 [-0.04800967741935483, 0.042735042735042736] | 1.0 | 1.0 | 4 / 4 | -15.672351328531901 [-17.624701249365714, -13.815353989630696] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − geoprune_50 | 120 | 0.016666666666666666 [-0.01652892561983471, 0.05042016806722689] | 0.625 | 1.0 | 3 / 1 | 2.1857919692993164 [1.703113985173317, 2.6779986382269185] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − previt_grad_50 | 250 | 0.088 [0.04435483870967742, 0.13306451612903225] | 0.00019512558355927467 | 0.008000148925930262 | 28 / 6 | 109.54089889526367 [53.41449904912555, 180.16313742244927] | 0.0018998100189981002 | 0.017098290170982904 |
| DocVQA | clearexit_eq_50 − previt_grad_50 | 120 | -0.012582972582972585 [-0.034462371584220323, 0.0016393442622950815] | 0.1693830616938306 | 1.0 | — | 432.47749214172364 [349.8957231392295, 550.320358997954] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − previt_grad_50 | 120 | -0.016666666666666666 [-0.06837606837606838, 0.03361344537815126] | 0.75390625 | 1.0 | 4 / 6 | 26.964895502726236 [24.946253959631445, 29.13960687624976] | 9.999000099990002e-05 | 0.004399560043995601 |
| MMBench | clearexit_eq_50 − previt_grad_50 | 120 | 0.03333333333333333 [-0.008064516129032258, 0.07563025210084033] | 0.21875 | 1.0 | 5 / 1 | 5.881705156962076 [5.227163769275738, 6.555022842802938] | 9.999000099990002e-05 | 0.004399560043995601 |
| OCRBench | clearexit_eq_50 − previt_grad_adapt_50 | 250 | -0.04 [-0.07756536989795917, -0.0037356321839094398] | 0.06391465663909912 | 1.0 | 7 / 17 | 99.28360519409179 [44.147683175575594, 168.84529011902958] | 0.0027997200279972004 | 0.017098290170982904 |
| DocVQA | clearexit_eq_50 − previt_grad_adapt_50 | 120 | -0.01674963924963925 [-0.03899698832588176, -0.0014718614718614723] | 0.06459354064593541 | 1.0 | — | 421.3205182393392 [341.1417885658659, 535.845613124228] | 9.999000099990002e-05 | 0.004399560043995601 |
| ChartQA | clearexit_eq_50 − previt_grad_adapt_50 | 120 | -0.03333333333333333 [-0.0847457627118644, 0.016666666666666666] | 0.34375 | 1.0 | 3 / 7 | 2.099574406941732 [-1.1481599551940571, 5.61249203670355] | 0.22127787221277873 | 0.22127787221277873 |
| MMBench | clearexit_eq_50 − previt_grad_adapt_50 | 120 | 0.008333333333333333 [-0.01694915254237288, 0.04065040650406504] | 1.0 | 1.0 | 2 / 1 | -15.325199063618978 [-18.04650088466516, -12.629376163001822] | 9.999000099990002e-05 | 0.004399560043995601 |

</details>

InternVL3’s frozen legacy configuration omits DART. Its archive contains DivPrune, GeoPrune, PreViT, ClearExit variants and full. DART coverage on this cohort is zero.

### InternVL3-8B four-task discovery

| Subset | Arm | Scheduled | Scored n | Score | Equal task score | Model mean ms | Model p95 ms | Paired n vs full | Model speedup vs full | ViT ms | LLM prefill ms | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scheduled | clearexit_L5_eq_50 | 500 | 500 | 0.820902 | 0.829877 | 431.87 | 660.259 | 500 | 1.86895 | 107.94 | 323.047 | 0.5 |
| scheduled | clearexit_eq_35 | 500 | 500 | 0.78112 | 0.7839 | 360.481 | 539.725 | 500 | 2.23908 | 113.905 | 245.703 | 0.351562 |
| scheduled | clearexit_eq_50 | 500 | 500 | 0.847457 | 0.850572 | 446.826 | 679.902 | 500 | 1.8064 | 121.349 | 324.566 | 0.5 |
| scheduled | divprune_50 | 500 | 500 | 0.80753 | 0.819412 | 535.585 | 842.843 | 500 | 1.50703 | 229.601 | 305.081 | 0.5 |
| scheduled | full | 500 | 500 | 0.877114 | 0.875143 | 807.144 | 1261.7 | 500 | 1 | 167.199 | 638.253 | 1 |
| scheduled | geoprune_50 | 500 | 500 | 0.759757 | 0.770946 | 562.571 | 903.388 | 500 | 1.43474 | 253.324 | 308.443 | 0.5 |
| scheduled | previt_grad_50 | 500 | 500 | 0.806229 | 0.814036 | 402.61 | 615.355 | 500 | 2.00478 | 74.0848 | 327.618 | 0.5 |

### InternVL3-8B four-task discovery by dataset

| Dataset | Arm | Scheduled | Scored n | Score | Model mean ms |
| --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_L5_eq_50 | 200 | 200 | 0.785 | 397.556 |
| OCRBench | clearexit_eq_35 | 200 | 200 | 0.77 | 329.1 |
| OCRBench | clearexit_eq_50 | 200 | 200 | 0.835 | 409.531 |
| OCRBench | divprune_50 | 200 | 200 | 0.76 | 487.931 |
| OCRBench | full | 200 | 200 | 0.885 | 730.815 |
| OCRBench | geoprune_50 | 200 | 200 | 0.715 | 509.077 |
| OCRBench | previt_grad_50 | 200 | 200 | 0.775 | 370.034 |
| DocVQA | clearexit_L5_eq_50 | 100 | 100 | 0.884509 | 611.863 |
| DocVQA | clearexit_eq_35 | 100 | 100 | 0.795601 | 501.354 |
| DocVQA | clearexit_eq_50 | 100 | 100 | 0.897286 | 634.64 |
| DocVQA | divprune_50 | 100 | 100 | 0.817649 | 783.097 |
| DocVQA | full | 100 | 100 | 0.915571 | 1178.52 |
| DocVQA | geoprune_50 | 100 | 100 | 0.738784 | 840.133 |
| DocVQA | previt_grad_50 | 100 | 100 | 0.831144 | 571.538 |
| ChartQA | clearexit_L5_eq_50 | 100 | 100 | 0.8 | 356.184 |
| ChartQA | clearexit_eq_35 | 100 | 100 | 0.72 | 307.462 |
| ChartQA | clearexit_eq_50 | 100 | 100 | 0.8 | 370.578 |
| ChartQA | divprune_50 | 100 | 100 | 0.82 | 430.647 |
| ChartQA | full | 100 | 100 | 0.84 | 661.911 |
| ChartQA | geoprune_50 | 100 | 100 | 0.77 | 443.075 |
| ChartQA | previt_grad_50 | 100 | 100 | 0.81 | 332.536 |
| MMBench | clearexit_L5_eq_50 | 100 | 100 | 0.85 | 396.193 |
| MMBench | clearexit_eq_35 | 100 | 100 | 0.85 | 335.387 |
| MMBench | clearexit_eq_50 | 100 | 100 | 0.87 | 409.849 |
| MMBench | divprune_50 | 100 | 100 | 0.88 | 488.321 |
| MMBench | full | 100 | 100 | 0.86 | 733.66 |
| MMBench | geoprune_50 | 100 | 100 | 0.86 | 511.493 |
| MMBench | previt_grad_50 | 100 | 100 | 0.84 | 368.906 |

### InternVL3-8B four-task discovery paired contrasts

Holm adjustment uses the **internvl3_8b_legacy discovery** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clearexit_eq_50 − clearexit_L5_eq_50 | 500 | 0.026555389415142544 [0.008469443715013415, 0.045070547157340185] | 0.0052994700529947 | 0.015898410158984102 | 14.955239318847656 [13.51222866670752, 16.37961747224041] | 9.999000099990002e-05 | 0.0005999400059994001 |
| clearexit_eq_50 − clearexit_eq_35 | 500 | 0.06633701953366158 [0.04158502514211931, 0.09199062906299657] | 9.999000099990002e-05 | 0.0005999400059994001 | 86.34490771484376 [82.62312274864476, 89.99477687087845] | 9.999000099990002e-05 | 0.0005999400059994001 |
| clearexit_eq_50 − divprune_50 | 500 | 0.03992746168220253 [0.00968780704235381, 0.07013541428666652] | 0.0100989901009899 | 0.016198380161983803 | -88.7597261352539 [-93.49121386555, -83.90107321563328] | 9.999000099990002e-05 | 0.0005999400059994001 |
| clearexit_eq_50 − full | 500 | -0.029657005616831954 [-0.052252157659083524, -0.007799849004751825] | 0.008099190080991902 | 0.016198380161983803 | -360.318603515625 [-374.58686555362107, -345.36645185458406] | 9.999000099990002e-05 | 0.0005999400059994001 |
| clearexit_eq_50 − geoprune_50 | 500 | 0.08770044793140558 [0.05612030273927767, 0.12026294901916991] | 9.999000099990002e-05 | 0.0005999400059994001 | -115.74570724487305 [-122.08761602815801, -109.08789182685001] | 9.999000099990002e-05 | 0.0005999400059994001 |
| clearexit_eq_50 − previt_grad_50 | 500 | 0.04122835820679967 [0.018125860560288122, 0.06499287435540625] | 0.0012998700129987 | 0.0051994800519948 | 44.21577293395996 [42.41767712979753, 46.013096673805755] | 9.999000099990002e-05 | 0.0005999400059994001 |

### InternVL3-8B four-task discovery within-task contrasts

<details>
<summary>Show 24 paired contrasts</summary>

Holm adjustment uses the **internvl3_8b_legacy discovery by task** family.

| Dataset | Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OCRBench | clearexit_eq_50 − clearexit_L5_eq_50 | 200 | 0.05 [0.014634146341463415, 0.09] | 0.021270751953125 | 0.319061279296875 | 13 / 3 | 11.974587860107421 [9.663457596489877, 14.225508001701314] | 9.999000099990002e-05 | 0.0023997600239976003 |
| DocVQA | clearexit_eq_50 − clearexit_L5_eq_50 | 100 | 0.012776947075712704 [-0.02716539851127083, 0.054196921222514995] | 0.5135486451354865 | 1.0 | — | 22.777487335205077 [19.063702270248562, 26.574273212779648] | 9.999000099990002e-05 | 0.0023997600239976003 |
| ChartQA | clearexit_eq_50 − clearexit_L5_eq_50 | 100 | 0.0 [0.0, 0.0] | 1.0 | 1.0 | 0 / 0 | 14.393960037231444 [11.817283243651437, 16.895810023504428] | 9.999000099990002e-05 | 0.0023997600239976003 |
| MMBench | clearexit_eq_50 − clearexit_L5_eq_50 | 100 | 0.02 [0.0, 0.050505050505050504] | 0.5 | 1.0 | 2 / 0 | 13.655573501586915 [10.88068447694684, 16.546079055786134] | 9.999000099990002e-05 | 0.0023997600239976003 |
| OCRBench | clearexit_eq_50 − clearexit_eq_35 | 200 | 0.065 [0.024630541871921183, 0.11] | 0.007197380065917969 | 0.15114498138427734 | 17 / 4 | 80.43040950775146 [74.0009380542268, 86.85389013170715] | 9.999000099990002e-05 | 0.0023997600239976003 |
| DocVQA | clearexit_eq_50 − clearexit_eq_35 | 100 | 0.10168509766830797 [0.0499368004766911, 0.16181725117822976] | 0.00029997000299970003 | 0.0065993400659934 | — | 133.28615295410157 [127.39904623392646, 138.703666621973] | 9.999000099990002e-05 | 0.0023997600239976003 |
| ChartQA | clearexit_eq_50 − clearexit_eq_35 | 100 | 0.08 [0.0297029702970297, 0.14563106796116504] | 0.0078125 | 0.15625 | 8 / 0 | 63.11590896606445 [57.49909016265885, 69.04192348762383] | 9.999000099990002e-05 | 0.0023997600239976003 |
| MMBench | clearexit_eq_50 − clearexit_eq_35 | 100 | 0.02 [-0.019801980198019802, 0.061224489795918366] | 0.625 | 1.0 | 3 / 1 | 74.46165763854981 [63.80900344286784, 85.05138500752797] | 9.999000099990002e-05 | 0.0023997600239976003 |
| OCRBench | clearexit_eq_50 − divprune_50 | 200 | 0.075 [0.019801980198019802, 0.1326618578465868] | 0.01667384780012071 | 0.2667815648019314 | 25 / 10 | -78.40018863677979 [-86.90301023302014, -69.79018420608182] | 9.999000099990002e-05 | 0.0023997600239976003 |
| DocVQA | clearexit_eq_50 − divprune_50 | 100 | 0.07963730841101262 [0.01958639647763891, 0.14527477524686255] | 0.014698530146985302 | 0.24987501249875013 | — | -148.45738677978517 [-155.38810849092445, -140.80613783488553] | 9.999000099990002e-05 | 0.0023997600239976003 |
| ChartQA | clearexit_eq_50 − divprune_50 | 100 | -0.02 [-0.08080808080808081, 0.04040404040404041] | 0.75390625 | 1.0 | 4 / 6 | -60.068750534057614 [-67.50117692947389, -53.48211327766885] | 9.999000099990002e-05 | 0.0023997600239976003 |
| MMBench | clearexit_eq_50 − divprune_50 | 100 | -0.01 [-0.041666666666666664, 0.02040816326530612] | 1.0 | 1.0 | 1 / 2 | -78.47211608886718 [-91.82711324701604, -65.1498668868943] | 9.999000099990002e-05 | 0.0023997600239976003 |
| OCRBench | clearexit_eq_50 − full | 200 | -0.05 [-0.09092062759575449, -0.01] | 0.0308837890625 | 0.432373046875 | 4 / 14 | -321.2846422958374 [-347.1424746915536, -294.54858549295756] | 9.999000099990002e-05 | 0.0023997600239976003 |
| DocVQA | clearexit_eq_50 − full | 100 | -0.018285028084159743 [-0.05649855341759967, 0.01618199249244331] | 0.3013698630136986 | 1.0 | — | -543.879605255127 [-561.6950994136803, -523.7647253215711] | 9.999000099990002e-05 | 0.0023997600239976003 |
| ChartQA | clearexit_eq_50 − full | 100 | -0.04 [-0.09803921568627451, 0.01020408163265306] | 0.2890625 | 1.0 | 2 / 6 | -291.3331448364258 [-311.93329085143654, -271.79183774620594] | 9.999000099990002e-05 | 0.0023997600239976003 |
| MMBench | clearexit_eq_50 − full | 100 | 0.01 [-0.02040816326530612, 0.041247852233676816] | 1.0 | 1.0 | 2 / 1 | -323.81098289489745 [-365.9704089778451, -281.607705399022] | 9.999000099990002e-05 | 0.0023997600239976003 |
| OCRBench | clearexit_eq_50 − geoprune_50 | 200 | 0.12 [0.06467661691542288, 0.1791044776119403] | 0.00011616700794547796 | 0.002788008190691471 | 31 / 7 | -99.5467688369751 [-111.24284290114487, -87.63781691807782] | 9.999000099990002e-05 | 0.0023997600239976003 |
| DocVQA | clearexit_eq_50 − geoprune_50 | 100 | 0.1585022396570279 [0.08547491166572772, 0.2364077206818858] | 0.00019998000199980003 | 0.004599540045995401 | — | -205.49323364257813 [-215.31159716033935, -194.5065783230589] | 9.999000099990002e-05 | 0.0023997600239976003 |
| ChartQA | clearexit_eq_50 − geoprune_50 | 100 | 0.03 [-0.041237113402061855, 0.10784313725490197] | 0.5810546875 | 1.0 | 8 / 5 | -72.49750198364258 [-82.28887576251128, -63.94583229050393] | 9.999000099990002e-05 | 0.0023997600239976003 |
| MMBench | clearexit_eq_50 − geoprune_50 | 100 | 0.01 [-0.02040816326530612, 0.041247852233676816] | 1.0 | 1.0 | 2 / 1 | -101.64426292419434 [-119.85165561088742, -83.79790001621052] | 9.999000099990002e-05 | 0.0023997600239976003 |
| OCRBench | clearexit_eq_50 − previt_grad_50 | 200 | 0.06 [0.0196078431372549, 0.1044776119402985] | 0.01181793212890625 | 0.2127227783203125 | 16 / 4 | 39.49622833251953 [36.66000217617947, 42.36162137604662] | 9.999000099990002e-05 | 0.0023997600239976003 |
| DocVQA | clearexit_eq_50 − previt_grad_50 | 100 | 0.06614179103399837 [0.017668176472681648, 0.11960464317841034] | 0.0098990100989901 | 0.1880811918808119 | — | 63.102128143310544 [59.2965619875653, 67.038460811729] | 9.999000099990002e-05 | 0.0023997600239976003 |
| ChartQA | clearexit_eq_50 − previt_grad_50 | 100 | -0.01 [-0.06, 0.04040404040404041] | 1.0 | 1.0 | 3 / 4 | 38.0415542602539 [34.8078592685738, 41.31646500706741] | 9.999000099990002e-05 | 0.0023997600239976003 |
| MMBench | clearexit_eq_50 − previt_grad_50 | 100 | 0.03 [0.0, 0.06930693069306931] | 0.25 | 1.0 | 3 / 0 | 40.94272560119629 [36.20685136892357, 45.67617424385704] | 9.999000099990002e-05 | 0.0023997600239976003 |

</details>

### ChartQA floor sensitivity on the identical prompt prefix

| Floor | Arm | Scored n | Correct | Score | Model mean ms | Model p95 ms | Mean K | Mean K/N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | sens_floor_128 | 100 | 80 | 0.8 | 119.668 | 122.328 | 234.31 | 0.566441 |
| 192 | sens_floor_192 | 100 | 79 | 0.79 | 119.076 | 121.79 | 235.47 | 0.573344 |
| 256 | clearexit_adapt_50 | 100 | 81 | 0.81 | 118.305 | 124.833 | 258.83 | 0.628426 |
| 320 | sens_floor_320 | 100 | 79 | 0.79 | 120.865 | 126.01 | 309.71 | 0.746179 |
| 384 | sens_floor_384 | 100 | 80 | 0.8 | 134.623 | 140.031 | 365.35 | 0.873099 |

Floor 256 uses the matching night ClearExit adaptive arm restricted to the add-on 100-prompt manifest. The other floors come from the add-on sensitivity stage. The scorer, exit schedule and snap settings match.

### Paired floor sensitivity relative to 256

Holm adjustment uses the **ChartQA floor discovery** family.

| Paired contrast | Scored n | Δ Score [95% CI] | Score p | Score Holm p | Left only / right only | Δ Model TTFT ms [95% CI] | Model TTFT ms p | Model TTFT ms Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Floor 128 − floor 256 | 100 | -0.01 [-0.05770631067961164, 0.030303030303030304] | 1.0 | 1.0 | 2 / 3 | 1.363238067626953 [0.7516906864789068, 1.9827819968472007] | 9.999000099990002e-05 | 0.00039996000399960006 |
| Floor 192 − floor 256 | 100 | -0.02 [-0.06060606060606061, 0.019801980198019802] | 0.625 | 1.0 | 1 / 3 | 0.7715789031982422 [0.26532926517054156, 1.2436658999689962] | 0.0017998200179982 | 0.0017998200179982 |
| Floor 320 − floor 256 | 100 | -0.02 [-0.06060606060606061, 0.019801980198019802] | 0.625 | 1.0 | 1 / 3 | 2.560032424926758 [2.0242044661959726, 3.068852701071537] | 9.999000099990002e-05 | 0.00039996000399960006 |
| Floor 384 − floor 256 | 100 | -0.01 [-0.04138543085002904, 0.020202020202020204] | 1.0 | 1.0 | 1 / 2 | 16.318172302246094 [14.937946323394776, 17.573358339747855] | 9.999000099990002e-05 | 0.00039996000399960006 |

## Multiplicity families

| Family | Endpoint | Tests |
| --- | --- | --- |
| Attribution main effects | e2e_ttft_ms | 5 |
| Attribution main effects | score | 5 |
| Attribution main effects | selector_ms | 5 |
| ChartQA floor discovery | model_ttft_ms | 4 |
| ChartQA floor discovery | score | 4 |
| Floor × Snap32 | e2e_ttft_ms | 14 |
| Floor × Snap32 | score | 14 |
| GeoPrune location | e2e_ttft_ms | 1 |
| GeoPrune location | score | 1 |
| GeoPrune location | selector_ms | 1 |
| Glyph AUROC contrasts | AUROC | 316 |
| High-N tail | e2e_ttft_ms | 15 |
| High-N tail | p95_e2e_ms | 15 |
| High-N tail | score | 15 |
| Live controller versus fixed | e2e_ttft_ms | 72 |
| Live controller versus fixed | score | 72 |
| Matrix density interactions | e2e_ttft_ms | 54 |
| Matrix density interactions | score | 54 |
| Matrix primary | e2e_ttft_ms | 75 |
| Matrix primary | score | 75 |
| Matrix within-density contrasts | e2e_ttft_ms | 90 |
| Matrix within-density contrasts | score | 90 |
| OCRBench mechanism | e2e_ttft_ms | 9 |
| OCRBench mechanism | score | 9 |
| OCRBench primary | e2e_ttft_ms | 8 |
| OCRBench primary | score | 8 |
| PixelPrune K replay | e2e_ttft_ms | 12 |
| PixelPrune K replay | score | 12 |
| Qwen8 full-completer comparisons | e2e_ttft_ms | 19 |
| Qwen8 full-completer comparisons | score | 19 |
| Resize budget movement | e2e_ttft_ms | 18 |
| Resize budget movement | score | 18 |
| Selector device timing | selector_ms | 12 |
| internvl3_8b_legacy discovery | model_ttft_ms | 6 |
| internvl3_8b_legacy discovery | score | 6 |
| internvl3_8b_legacy discovery by task | model_ttft_ms | 24 |
| internvl3_8b_legacy discovery by task | score | 24 |
| qwen3_8b_legacy discovery | model_ttft_ms | 11 |
| qwen3_8b_legacy discovery | score | 11 |
| qwen3_8b_legacy discovery by task | model_ttft_ms | 44 |
| qwen3_8b_legacy discovery by task | score | 44 |
| qwen4_four discovery | model_ttft_ms | 17 |
| qwen4_four discovery | score | 17 |
| qwen4_four discovery by task | model_ttft_ms | 68 |
| qwen4_four discovery by task | score | 68 |
| qwen4_six discovery | model_ttft_ms | 5 |
| qwen4_six discovery | score | 5 |
| qwen4_six discovery by task | model_ttft_ms | 30 |
| qwen4_six discovery by task | score | 30 |
