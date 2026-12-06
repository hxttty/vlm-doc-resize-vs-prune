#!/usr/bin/env bash
# Bootstrap the dedicated L4 probe environment and pass all arguments to the runner.
set -euo pipefail

smi=$(nvidia-smi)
printf '%s\n' "$smi"
lscpu
free -h
df -h "$HOME"
available_kib=$(df -Pk "$HOME" | awk 'END {print $4}')
if ! [[ $available_kib =~ ^[0-9]+$ ]] || (( available_kib < 25 * 1024 * 1024 )); then
  echo "Need at least 25 GiB free under $HOME (available: $available_kib KiB)." >&2
  exit 1
fi

export HF_HOME="$HOME/hf_cache" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=1
unset TRANSFORMERS_CACHE PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER
venv="$HOME/vlm_venv"
if [[ -L $venv || $venv -ef "$HOME/comfy_venv" ]]; then
  echo "Expected a dedicated directory at $venv." >&2
  exit 1
fi
if [[ ! -x $venv/bin/python ]]; then
  if ! python3 -m venv "$venv" 2>/dev/null; then
    rm -rf "$venv"
    if [[ -x /opt/conda/bin/python ]]; then
      /opt/conda/bin/python -m venv "$venv"
    else
      sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv
      python3 -m venv "$venv"
    fi
  fi
fi
py="$venv/bin/python"
"$py" -c 'import sys; assert sys.prefix != sys.base_prefix and sys.prefix == sys.argv[1], "Invalid probe venv"' "$venv"

# Triton/Liger-Kernel JIT compiles cuda_utils.c and requires Python.h + gcc.
py_inc=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
py_mm=$("$py" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if [[ ! -f "$py_inc/Python.h" ]]; then
  echo "Installing python${py_mm}-dev for Triton/Liger JIT compilation..."
  sudo apt-get update -qq
  sudo apt-get install -y -qq "python${py_mm}-dev" python3-dev build-essential || sudo apt-get install -y -qq python3-dev build-essential
fi

if [[ ! -f $venv/.qwen3vl-ready ]]; then
  driver_cuda=$(sed -nE 's/.*CUDA Version: *([0-9]+\.[0-9]+).*/\1/p' <<< "$smi")
  if ! [[ $driver_cuda =~ ^([0-9]+)\.([0-9]+)$ ]]; then
    echo "Could not read the driver CUDA version from nvidia-smi." >&2
    exit 1
  fi
  driver_level=$(( 10#${BASH_REMATCH[1]} * 100 + 10#${BASH_REMATCH[2]} ))
  comfy_cuda=''
  if [[ -x $HOME/comfy_venv/bin/python ]]; then
    comfy_cuda=$(PYTHONDONTWRITEBYTECODE=1 "$HOME/comfy_venv/bin/python" -I -B -c '
import sys, torch
print("Comfy torch:", torch.__version__, file=sys.stderr)
print(torch.version.cuda)
' ) || comfy_cuda=''
  fi
  torch_args=('torch>=2.6' torchvision)
  if (( driver_level >= 1208 )) && [[ $comfy_cuda != 12.6 ]]; then
    index=cu128
  elif (( driver_level >= 1206 )); then
    index=cu126
  elif (( driver_level >= 1204 )); then
    index=cu124
    torch_args=(torch==2.6.0 torchvision==0.21.0)
  else
    echo "No supported PyTorch CUDA 12 wheel configured for driver CUDA $driver_cuda." >&2
    exit 1
  fi
  echo "Installing PyTorch from $index for driver CUDA $driver_cuda."
  "$py" -m pip install --upgrade pip
  "$py" -m pip install --only-binary=:all: --index-url "https://download.pytorch.org/whl/$index" "${torch_args[@]}"
  "$py" -m pip install 'transformers>=4.57.0' accelerate datasets pillow qwen-vl-utils \
    scipy scikit-learn sentencepiece safetensors huggingface_hub hf_transfer
  if "$py" -c 'import sys
try:
    from transformers import Qwen3VLForConditionalGeneration
except ImportError as error:
    print(error, file=sys.stderr)
    sys.exit(42)'; then
    :
  else
    status=$?
    if (( status != 42 )); then exit "$status"; fi
    "$py" -m pip install --upgrade git+https://github.com/huggingface/transformers.git
    "$py" -c 'from transformers import Qwen3VLForConditionalGeneration'
  fi
  echo "Skipping optional flash-attn installation; using PyTorch SDPA."
fi

"$py" - <<'PY'
import torch, transformers
print("torch:", torch.__version__, "transformers:", transformers.__version__)
print("torch.backends.cuda.flash_sdp_enabled():", torch.backends.cuda.flash_sdp_enabled())
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access GPU 0.")
PY
touch "$venv/.qwen3vl-ready"
cd "$HOME/vlm_probe"
mkdir -p "$HOME/vlm_probe_out"
exec "$py" -u "$HOME/vlm_probe/probes/run_l4_probes.py" --out-dir "$HOME/vlm_probe_out" "$@"
