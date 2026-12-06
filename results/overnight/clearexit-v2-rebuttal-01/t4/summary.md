# Decoder prefill on Tesla T4

| τ | Device | Call 1 (ms) | Warm mean | Warm median | Warm p95 | All mean | All median | All p95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0000 | cpu | 36.65 | 33.52 | 4.16 | 105.94 | 33.62 | 4.21 | 105.63 |
| 0.0000 | gpu | 210.09 | 2.38 | 1.40 | 4.86 | 8.87 | 1.40 | 10.17 |
| 0.2969 | cpu | 124.46 | 150.22 | 60.61 | 385.30 | 149.41 | 60.83 | 385.09 |
| 0.2969 | gpu | 315.60 | 404.31 | 169.84 | 1026.59 | 401.54 | 170.47 | 1025.68 |

τ=0.0000 CPU/GPU masks 32/32, L4 masks 32/32.
τ=0.2969 CPU/GPU masks 32/32, L4 masks 32/32.

| Model | dtype | B | K_cross | K_plat | Status |
|---|---|---:|---:|---:|---|
| Qwen/Qwen3-VL-4B-Instruct | float16 | 1 | 96 | 64 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | float16 | 2 | 64 | 32 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | float16 | 4 | 64 | 32 | crossed |

0 of 54 points ran out of GPU memory.
