# Qwen3-VL-8B floor ablation

Unweighted page means over common successful pages, in frozen panel order.

| Arm | Paired n | Mean score | Mean E2E TTFT (ms) | Live | Shared | OOM |
|---|---:|---:|---:|---:|---:|---:|
| naive_resize_raw_f0_25 | 160 | 0.823 | 540.894 | 106 | 54 | 0 |
| naive_resize_s32_f0_25 | 160 | 0.839 | 544.099 | 42 | 118 | 0 |
| naive_resize_s32_f64_25 | 160 | 0.864 | 544.388 | 37 | 123 | 0 |
| naive_resize_s32_f96_25 | 160 | 0.871 | 544.655 | 36 | 124 | 0 |
| naive_resize_s32_f128_25 | 160 | 0.866 | 545.090 | 55 | 105 | 0 |
| naive_resize_s32_f256_25 | 160 | 0.896 | 559.361 | 60 | 100 | 0 |
| pixelprune_tau_f0_25 | 160 | 0.502 | 885.053 | 78 | 82 | 0 |
| pixelprune_tau_f64_25 | 160 | 0.565 | 884.911 | 74 | 86 | 0 |
| pixelprune_tau_f96_25 | 160 | 0.598 | 885.096 | 77 | 83 | 0 |
| pixelprune_tau_f128_25 | 160 | 0.614 | 886.234 | 87 | 73 | 0 |
| pixelprune_tau_f256_25 | 160 | 0.665 | 904.685 | 94 | 66 | 0 |
| naive_resize_raw_f0_50 | 160 | 0.888 | 1136.470 | 112 | 48 | 0 |
| naive_resize_s32_f0_50 | 160 | 0.905 | 1146.476 | 32 | 128 | 0 |
| naive_resize_s32_f64_50 | 160 | 0.905 | 1146.448 | 43 | 117 | 0 |
| naive_resize_s32_f96_50 | 160 | 0.905 | 1146.506 | 35 | 125 | 0 |
| naive_resize_s32_f128_50 | 160 | 0.905 | 1146.576 | 28 | 132 | 0 |
| naive_resize_s32_f256_50 | 160 | 0.893 | 1148.686 | 30 | 130 | 0 |
| pixelprune_tau_f0_50 | 160 | 0.885 | 1044.015 | 42 | 118 | 0 |
| pixelprune_tau_f64_50 | 160 | 0.892 | 1044.050 | 51 | 109 | 0 |
| pixelprune_tau_f96_50 | 160 | 0.892 | 1043.283 | 34 | 126 | 0 |
| pixelprune_tau_f128_50 | 160 | 0.898 | 1043.309 | 41 | 119 | 0 |
| pixelprune_tau_f256_50 | 160 | 0.898 | 1049.896 | 69 | 91 | 0 |
