# ClearExit L4 litmus

| Part | Status | Wall time (min) |
|---|---|---:|
| roofline | complete | 2.3 |
| geoprune_space | complete | 6.8 |
| litmus_eval | complete | 64.4 |

## Decoder prefill

- Batch 1, first K above the 5% threshold: 288.
- Batch 2, first K above the 5% threshold: 128.
- Batch 4, first K above the 5% threshold: 64.

## Foreground AUROC on 24 seeded, glyph-annotated synthetic pages

- pre_merger_raw: 0.6816315253575643 after rank-one deflation.
- pre_merger_norm: 0.6601111590862274 after rank-one deflation.
- post_merger: 0.6641162311037382 after rank-one deflation.

[Per-page AUROCs for every deflation rank](geoprune_space/geoprune_space_audit.json)

GeoPrune reproduced the night-01 output and budget on 10/10 DocVQA replay questions.

GeoPrune reproduced the night-01 output and budget on 10/10 OCRBench replay questions.

DocVQA PixelPrune calibration used τ=0.140625 and retained 50.3% on its first 24 images.

ChartQA PixelPrune calibration used τ=0.164063 and retained 50.4% on its first 24 images.

OCRBench PixelPrune calibration used τ=0.523438 and retained 50.3% on its first 24 images.

TextVQA PixelPrune calibration used τ=0.34375 and retained 50.3% on its first 24 images.

Scores are fractions. Paired scores use prompts completed by every method in the dataset. Token counts, ratios and model-side time to first token are arithmetic means over each method’s successful prompts. Timing starts from prepared model inputs and includes visual selection.

## qwen3_4b_main · complete

### DocVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive_resize_50 | 200 / 200 | 0 | 0.924 | 0.924 (200) | 1844.9 | 49.9% | 618.1 |
| naive_resize_adapt_50 | 200 / 200 | 0 | 0.923 | 0.923 (200) | 1868.4 | 50.9% | 628.5 |
| uniform_grid_50 | 200 / 200 | 0 | 0.797 | 0.797 (200) | 1847.3 | 50.0% | 845.5 |
| random_early_50 | 200 / 200 | 0 | 0.670 | 0.670 (200) | 1847.3 | 50.0% | 845.4 |
| pixelprune_tau0 | 200 / 200 | 0 | 0.927 | 0.927 (200) | 2501.9 | 70.1% | 940.9 |
| pixelprune_tau_50 | 200 / 200 | 0 | 0.911 | 0.911 (200) | 1661.2 | 47.0% | 562.6 |

### ChartQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive_resize_50 | 200 / 200 | 0 | 0.780 | 0.780 (200) | 218.6 | 50.6% | 97.9 |
| naive_resize_adapt_50 | 200 / 200 | 0 | 0.815 | 0.815 (200) | 259.8 | 63.4% | 98.9 |
| uniform_grid_50 | 200 / 200 | 0 | 0.530 | 0.530 (200) | 216.2 | 50.1% | 104.4 |
| random_early_50 | 200 / 200 | 0 | 0.515 | 0.515 (200) | 216.2 | 50.1% | 104.0 |
| pixelprune_tau0 | 200 / 200 | 0 | 0.810 | 0.810 (200) | 305.1 | 71.8% | 108.3 |
| pixelprune_tau_50 | 200 / 200 | 0 | 0.785 | 0.785 (200) | 215.2 | 52.9% | 99.0 |

### OCRBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive_resize_50 | 400 / 400 | 0 | 0.820 | 0.820 (400) | 393.7 | 50.2% | 195.4 |
| naive_resize_adapt_50 | 400 / 400 | 0 | 0.843 | 0.843 (400) | 432.8 | 81.4% | 196.9 |
| uniform_grid_50 | 400 / 400 | 0 | 0.555 | 0.555 (400) | 393.3 | 50.1% | 247.9 |
| random_early_50 | 400 / 400 | 0 | 0.450 | 0.450 (400) | 393.3 | 50.1% | 247.4 |
| pixelprune_tau0 | 400 / 400 | 0 | 0.853 | 0.853 (400) | 533.3 | 91.0% | 229.6 |
| pixelprune_tau_50 | 400 / 400 | 0 | 0.642 | 0.642 (400) | 287.4 | 50.4% | 149.0 |

### TextVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive_resize_50 | 200 / 200 | 0 | 0.788 | 0.788 (200) | 373.5 | 50.3% | 115.4 |
| naive_resize_adapt_50 | 200 / 200 | 0 | 0.787 | 0.787 (200) | 380.6 | 51.5% | 115.8 |
| uniform_grid_50 | 200 / 200 | 0 | 0.600 | 0.600 (200) | 371.0 | 50.0% | 136.3 |
| random_early_50 | 200 / 200 | 0 | 0.523 | 0.523 (200) | 371.0 | 50.0% | 135.9 |
| pixelprune_tau0 | 200 / 200 | 0 | 0.825 | 0.825 (200) | 733.1 | 98.8% | 217.3 |
| pixelprune_tau_50 | 200 / 200 | 0 | 0.737 | 0.737 (200) | 415.7 | 56.2% | 135.2 |

## qwen3_4b_ablation · complete

### DocVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| geoprune_pre_merger_50 | 100 / 100 | 0 | 0.903 | 0.903 (100) | 1896.2 | 50.0% | 1272.2 |

### OCRBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| geoprune_pre_merger_50 | 200 / 200 | 0 | 0.790 | 0.790 (200) | 348.8 | 50.1% | 272.6 |

