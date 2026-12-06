# Decoder prefill on NVIDIA L4


| Model | dtype | B | K_cross | K_plat | Status |
|---|---|---:|---:|---:|---|
| Qwen/Qwen3-VL-4B-Instruct | bfloat16 | 1 | 160 | 128 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | bfloat16 | 2 | 128 | 96 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | bfloat16 | 4 | 64 | 32 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | float16 | 1 | 160 | 128 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | float16 | 2 | 128 | 96 | crossed |
| Qwen/Qwen3-VL-4B-Instruct | float16 | 4 | 64 | 32 | crossed |
| Qwen/Qwen3-VL-8B-Instruct | bfloat16 | 1 | 96 | 64 | crossed |
| Qwen/Qwen3-VL-8B-Instruct | bfloat16 | 2 | 64 | 32 | crossed |
| Qwen/Qwen3-VL-8B-Instruct | bfloat16 | 4 | 64 | 32 | crossed |

0 of 162 points ran out of GPU memory.
