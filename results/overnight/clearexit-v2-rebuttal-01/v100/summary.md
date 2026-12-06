# Decoder prefill on Tesla V100-SXM2-16GB

| τ | Device | Call 1 (ms) | Warm mean | Warm median | Warm p95 | All mean | All median | All p95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0000 | cpu | 12.74 | 34.27 | 4.81 | 109.25 | 33.59 | 4.86 | 108.81 |
| 0.0000 | gpu | 117.91 | 1.23 | 0.95 | 2.09 | 4.88 | 0.95 | 3.67 |
| 0.2969 | cpu | 115.00 | 152.13 | 61.08 | 388.94 | 150.97 | 61.54 | 388.42 |
| 0.2969 | gpu | 321.88 | 412.86 | 176.02 | 1049.28 | 410.02 | 177.04 | 1048.54 |

τ=0.0000 CPU/GPU masks 32/32, L4 masks 32/32.
τ=0.2969 CPU/GPU masks 32/32, L4 masks 32/32.

| Model | dtype | B | K_cross | K_plat | Status |
|---|---|---:|---:|---:|---|
| Qwen/Qwen3-VL-4B-Instruct | float16 | 1 | 352 | 320 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | float16 | 2 | 224 | 192 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | float16 | 4 | 96 | 64 | crossed |

0 of 54 points ran out of GPU memory.
