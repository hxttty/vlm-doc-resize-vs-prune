# Overnight visual token pruning benchmark

Scores are fractions. Paired scores use prompts completed by every method in the dataset. Token counts, ratios and model-side time to first token are arithmetic means over each method’s successful prompts. Timing starts from prepared model inputs and includes visual selection.

## qwen3_4b_ewsg_iso · complete

Projected full-size dataset evaluation time: 0.49 h. This extrapolates observed per-question evaluation time and excludes downloads, model loading, audits and synchronization.

### OCRBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| iso_L11_cur_spec_only_50 | 200 / 200 | 0 | 0.655 | 0.655 (200) | 348.8 | 50.1% | 230.7 |
| iso_L11_ewsg_only_50 | 200 / 200 | 0 | 0.705 | 0.705 (200) | 348.8 | 50.1% | 230.7 |
| iso_L11_cur_full_50 | 200 / 200 | 0 | 0.770 | 0.770 (200) | 348.8 | 50.1% | 233.3 |
| iso_L11_ewsg_full_50 | 200 / 200 | 0 | 0.765 | 0.765 (200) | 348.8 | 50.1% | 232.5 |
| iso_L17_cur_spec_only_50 | 200 / 200 | 0 | 0.790 | 0.790 (200) | 348.8 | 50.1% | 255.9 |
| iso_L17_ewsg_only_50 | 200 / 200 | 0 | 0.775 | 0.775 (200) | 348.8 | 50.1% | 258.9 |

### DocVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| iso_L11_cur_spec_only_50 | 100 / 100 | 0 | 0.593 | 0.593 (100) | 1896.2 | 50.0% | 995.3 |
| iso_L11_ewsg_only_50 | 100 / 100 | 0 | 0.894 | 0.894 (100) | 1896.2 | 50.0% | 995.3 |
| iso_L11_cur_full_50 | 100 / 100 | 0 | 0.907 | 0.907 (100) | 1896.2 | 50.0% | 998.0 |
| iso_L11_ewsg_full_50 | 100 / 100 | 0 | 0.905 | 0.905 (100) | 1896.2 | 50.0% | 997.1 |
| iso_L17_cur_spec_only_50 | 100 / 100 | 0 | 0.899 | 0.899 (100) | 1896.2 | 50.0% | 1144.3 |
| iso_L17_ewsg_only_50 | 100 / 100 | 0 | 0.889 | 0.889 (100) | 1896.2 | 50.0% | 1144.3 |

### ChartQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| iso_L11_cur_spec_only_50 | 100 / 100 | 0 | 0.660 | 0.660 (100) | 216.7 | 50.1% | 120.8 |
| iso_L11_ewsg_only_50 | 100 / 100 | 0 | 0.730 | 0.730 (100) | 216.7 | 50.1% | 118.4 |
| iso_L11_cur_full_50 | 100 / 100 | 0 | 0.770 | 0.770 (100) | 216.7 | 50.1% | 122.4 |
| iso_L11_ewsg_full_50 | 100 / 100 | 0 | 0.770 | 0.770 (100) | 216.7 | 50.1% | 120.2 |
| iso_L17_cur_spec_only_50 | 100 / 100 | 0 | 0.780 | 0.780 (100) | 216.7 | 50.1% | 126.4 |
| iso_L17_ewsg_only_50 | 100 / 100 | 0 | 0.770 | 0.770 (100) | 216.7 | 50.1% | 122.2 |

## qwen3_4b_plateau_fair · complete

Projected full-size dataset evaluation time: 0.84 h. This extrapolates observed per-question evaluation time and excludes downloads, model loading, audits and synchronization.

### OCRBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 400 / 400 | 0 | 0.797 | 0.797 (400) | 433.0 | 81.4% | 412.6 |
| geoprune_adapt_50 | 400 / 400 | 0 | 0.805 | 0.805 (400) | 433.0 | 81.4% | 342.1 |
| previt_grad_adapt_50 | 400 / 400 | 0 | 0.835 | 0.835 (400) | 433.0 | 81.4% | 202.6 |
| clearexit_L5_adapt_50 | 400 / 400 | 0 | 0.833 | 0.833 (400) | 433.0 | 81.4% | 239.1 |

### DocVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 200 / 200 | 0 | 0.873 | 0.873 (200) | 1866.9 | 50.8% | 1359.3 |
| geoprune_adapt_50 | 200 / 200 | 0 | 0.927 | 0.927 (200) | 1866.9 | 50.8% | 1267.0 |
| previt_grad_adapt_50 | 200 / 200 | 0 | 0.913 | 0.913 (200) | 1866.9 | 50.8% | 653.7 |
| clearexit_L5_adapt_50 | 200 / 200 | 0 | 0.925 | 0.925 (200) | 1866.9 | 50.8% | 804.5 |

### ChartQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 200 / 200 | 0 | 0.755 | 0.755 (200) | 258.3 | 62.9% | 128.9 |
| geoprune_adapt_50 | 200 / 200 | 0 | 0.795 | 0.795 (200) | 258.3 | 62.9% | 129.6 |
| previt_grad_adapt_50 | 200 / 200 | 0 | 0.780 | 0.780 (200) | 258.3 | 62.9% | 101.7 |
| clearexit_L5_adapt_50 | 200 / 200 | 0 | 0.810 | 0.810 (200) | 258.3 | 62.9% | 116.2 |

### TextVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 200 / 200 | 0 | 0.778 | 0.778 (200) | 378.6 | 51.2% | 185.4 |
| geoprune_adapt_50 | 200 / 200 | 0 | 0.613 | 0.613 (200) | 378.6 | 51.2% | 178.8 |
| previt_grad_adapt_50 | 200 / 200 | 0 | 0.757 | 0.757 (200) | 378.6 | 51.2% | 121.5 |
| clearexit_L5_adapt_50 | 200 / 200 | 0 | 0.762 | 0.762 (200) | 378.6 | 51.2% | 141.6 |

### MMBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 200 / 200 | 0 | 0.865 | 0.865 (200) | 152.1 | 100.0% | 97.1 |
| geoprune_adapt_50 | 200 / 200 | 0 | 0.865 | 0.865 (200) | 152.1 | 100.0% | 97.1 |
| previt_grad_adapt_50 | 200 / 200 | 0 | 0.865 | 0.865 (200) | 152.1 | 100.0% | 96.9 |
| clearexit_L5_adapt_50 | 200 / 200 | 0 | 0.865 | 0.865 (200) | 152.1 | 100.0% | 96.7 |

### CV-Bench-Count · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 120 / 120 | 0 | 0.708 | 0.708 (120) | 364.9 | 85.3% | 206.3 |
| geoprune_adapt_50 | 120 / 120 | 0 | 0.725 | 0.725 (120) | 364.9 | 85.3% | 202.9 |
| previt_grad_adapt_50 | 120 / 120 | 0 | 0.700 | 0.700 (120) | 364.9 | 85.3% | 145.4 |
| clearexit_L5_adapt_50 | 120 / 120 | 0 | 0.708 | 0.708 (120) | 364.9 | 85.3% | 163.1 |

## qwen3_4b_sensitivity · complete

Projected full-size dataset evaluation time: 0.62 h. This extrapolates observed per-question evaluation time and excludes downloads, model loading, audits and synchronization.

### OCRBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| sens_floor_128 | 200 / 200 | 0 | 0.810 | 0.810 (200) | 376.0 | 76.6% | 220.6 |
| sens_floor_192 | 200 / 200 | 0 | 0.825 | 0.825 (200) | 382.2 | 79.7% | 220.2 |
| sens_floor_320 | 200 / 200 | 0 | 0.835 | 0.835 (200) | 397.0 | 83.6% | 220.0 |
| sens_floor_384 | 200 / 200 | 0 | 0.835 | 0.835 (200) | 405.9 | 85.6% | 222.4 |
| sens_anchor_05 | 200 / 200 | 0 | 0.750 | 0.750 (200) | 348.8 | 50.1% | 222.2 |
| sens_anchor_20 | 200 / 200 | 0 | 0.725 | 0.725 (200) | 348.8 | 50.1% | 222.3 |
| sens_grad_05 | 200 / 200 | 0 | 0.725 | 0.725 (200) | 348.8 | 50.1% | 222.4 |
| sens_grad_20 | 200 / 200 | 0 | 0.775 | 0.775 (200) | 348.8 | 50.1% | 222.0 |

### DocVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| sens_floor_128 | 100 / 100 | 0 | 0.915 | 0.915 (100) | 1914.6 | 50.8% | 932.7 |
| sens_floor_192 | 100 / 100 | 0 | 0.915 | 0.915 (100) | 1915.0 | 51.0% | 933.7 |
| sens_floor_320 | 100 / 100 | 0 | 0.915 | 0.915 (100) | 1915.0 | 51.0% | 933.8 |
| sens_floor_384 | 100 / 100 | 0 | 0.915 | 0.915 (100) | 1915.0 | 51.0% | 934.0 |
| sens_anchor_05 | 100 / 100 | 0 | 0.905 | 0.905 (100) | 1896.2 | 50.0% | 929.2 |
| sens_anchor_20 | 100 / 100 | 0 | 0.907 | 0.907 (100) | 1896.2 | 50.0% | 931.6 |
| sens_grad_05 | 100 / 100 | 0 | 0.915 | 0.915 (100) | 1896.2 | 50.0% | 928.9 |
| sens_grad_20 | 100 / 100 | 0 | 0.906 | 0.906 (100) | 1896.2 | 50.0% | 931.1 |

### ChartQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| sens_floor_128 | 100 / 100 | 0 | 0.800 | 0.800 (100) | 234.3 | 56.6% | 119.7 |
| sens_floor_192 | 100 / 100 | 0 | 0.790 | 0.790 (100) | 235.5 | 57.3% | 119.1 |
| sens_floor_320 | 100 / 100 | 0 | 0.790 | 0.790 (100) | 309.7 | 74.6% | 120.9 |
| sens_floor_384 | 100 / 100 | 0 | 0.800 | 0.800 (100) | 365.4 | 87.3% | 134.6 |
| sens_anchor_05 | 100 / 100 | 0 | 0.780 | 0.780 (100) | 216.7 | 50.1% | 119.8 |
| sens_anchor_20 | 100 / 100 | 0 | 0.760 | 0.760 (100) | 216.7 | 50.1% | 120.0 |
| sens_grad_05 | 100 / 100 | 0 | 0.770 | 0.770 (100) | 216.7 | 50.1% | 119.7 |
| sens_grad_20 | 100 / 100 | 0 | 0.780 | 0.780 (100) | 216.7 | 50.1% | 119.8 |

## qwen3_8b_adapt · complete

Projected full-size dataset evaluation time: 0.59 h. This extrapolates observed per-question evaluation time and excludes downloads, model loading, audits and synchronization.

### OCRBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 250 / 250 | 0 | 0.832 | 0.832 (250) | 448.9 | 81.2% | 665.0 |
| previt_grad_adapt_50 | 250 / 250 | 0 | 0.860 | 0.860 (250) | 448.9 | 81.2% | 323.5 |
| clearexit_adapt_50 | 250 / 250 | 0 | 0.868 | 0.868 (250) | 448.9 | 81.2% | 432.9 |
| clearexit_L8_adapt_50 | 250 / 250 | 0 | 0.864 | 0.864 (250) | 448.9 | 81.2% | 398.9 |

### DocVQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 120 / 120 | 0 | 0.885 | 0.885 (120) | 1895.0 | 51.0% | 2204.3 |
| previt_grad_adapt_50 | 120 / 120 | 0 | 0.939 | 0.939 (120) | 1895.0 | 51.0% | 1089.6 |
| clearexit_adapt_50 | 120 / 120 | 0 | 0.922 | 0.922 (120) | 1895.0 | 51.0% | 1528.3 |
| clearexit_L8_adapt_50 | 120 / 120 | 0 | 0.930 | 0.930 (120) | 1895.0 | 51.0% | 1389.2 |

### ChartQA · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 120 / 120 | 0 | 0.767 | 0.767 (120) | 260.9 | 62.4% | 216.7 |
| previt_grad_adapt_50 | 120 / 120 | 0 | 0.817 | 0.817 (120) | 260.9 | 62.4% | 178.6 |
| clearexit_adapt_50 | 120 / 120 | 0 | 0.800 | 0.800 (120) | 260.9 | 62.4% | 204.7 |
| clearexit_L8_adapt_50 | 120 / 120 | 0 | 0.808 | 0.808 (120) | 260.9 | 62.4% | 199.0 |

### MMBench · complete

| Method | OK / requested | Errors | Score | Paired score (n) | Tokens | Kept | TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| divprune_adapt_50 | 120 / 120 | 0 | 0.900 | 0.900 (120) | 154.8 | 100.0% | 140.6 |
| previt_grad_adapt_50 | 120 / 120 | 0 | 0.900 | 0.900 (120) | 154.8 | 100.0% | 140.6 |
| clearexit_adapt_50 | 120 / 120 | 0 | 0.900 | 0.900 (120) | 154.8 | 100.0% | 141.1 |
| clearexit_L8_adapt_50 | 120 / 120 | 0 | 0.900 | 0.900 (120) | 154.8 | 100.0% | 140.6 |

