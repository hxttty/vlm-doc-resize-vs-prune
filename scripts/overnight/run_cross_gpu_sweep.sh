#!/usr/bin/env bash
# Run locally on a disposable Debian/Ubuntu GPU VM with an attached GCS service account.
set -euo pipefail
export LC_ALL=C
id=clearexit-v2-rebuttal-01
bucket="${GCS_BUCKET:?Set GCS_BUCKET}/vlm_overnight/$id"
pack=p0_selector_32_images.tar.gz
tag= wheel=cu126 dry=false
die() { echo "$*" >&2; exit 1; }
while (($#)); do
  case $1 in
    --gpu-tag) tag=${2:?}; shift 2 ;;
    --cuda-wheel) wheel=${2:?}; shift 2 ;;
    --dry-run) dry=true; shift ;;
    *) die "Usage: $0 --gpu-tag v100|t4 [--cuda-wheel cu126|cu128] [--dry-run]" ;;
  esac
done
case "$tag/$wheel" in
  v100/cu126) arch=sm_70 ;;
  t4/cu126|t4/cu128) arch=sm_75 ;;
  *) die "Use v100/cu126, t4/cu126 or t4/cu128" ;;
esac
uri="$bucket/$tag"
if "$dry"; then
  echo "$tag $arch torch==2.11.0 $wheel float16, 54 roofline points, 128 selector calls, $uri/, poweroff"
  exit 0
fi
work="$HOME/$id-$tag"
out="$work/out"
log="$work/run.log"
mkdir -p "$out"
exec 9>"$work/worker.lock"
flock -n 9 || die "Cross-GPU worker lock is busy"
echo "Writing $log and $uri/status.json"
exec >>"$log" 2>&1
set -m
job= notice= restored=false verified_gpu=false worker=$$
copy() { timeout --foreground -k 1 "$1" gcloud storage cp "$2" "$3" --quiet; }
sync_log() {
  cp "$log" "$work/.log.upload" || return 1
  copy "$1" "$work/.log.upload" "$uri/run.log"
}
status() {
  printf '{"run_id":"%s","gpu_tag":"%s","status":"%s","exit_code":%s,"utc":"%s"}\n' \
    "$id" "$tag" "$1" "$2" "$(date -u +%FT%TZ)" > "$work/.status.tmp" || return 1
  mv "$work/.status.tmp" "$work/status.json" || return 1
  copy "$3" "$work/status.json" "$uri/status.json"
}
sync_results() {
  local deadline=$((SECONDS + $1)) remaining
  "$restored" && [[ -f $out/meta.json ]] || return 0
  copy "$1" "$out/meta.json" "$uri/meta.json" || return 1
  remaining=$((deadline - SECONDS))
  ((remaining > 0)) || return 1
  timeout --foreground -k 1 "$remaining" gcloud storage rsync -r "$out" "$uri" \
    --exclude='(^|/)\.|(^|/)meta\.json$|(^|/)checksums\.sha256$' --quiet || return 1
  if [[ -f $out/checksums.sha256 ]]; then
    remaining=$((deadline - SECONDS))
    ((remaining > 0)) && copy "$remaining" "$out/checksums.sha256" "$uri/checksums.sha256"
  fi
}
finish() {
  rc=$?
  trap - EXIT
  trap '' TERM HUP INT
  set +e
  if [[ -n $notice ]]; then kill -TERM -- "-$notice" 2>/dev/null; fi
  if [[ -n $job ]]; then
    kill -TERM -- "-$job" 2>/dev/null
    for ((i=0; i<20; i++)); do kill -0 "$job" 2>/dev/null || break; sleep 0.2; done
    kill -KILL -- "-$job" 2>/dev/null
    wait "$job" 2>/dev/null
  fi
  if ((rc == 143)); then
    sync_results 16 & d=$!
    sync_log 16 & l=$!
    status preempted 143 16 & m=$!
    wait "$d"; wait "$l"; wait "$m"
  else
    sync_results 90 || sync_results 45 || rc=1
    sync_log 30 || sync_log 20 || rc=1
    state=failed
    if ((rc == 0)); then state=completed; fi
    status "$state" "$rc" 20 || status "$state" "$rc" 10 || rc=1
  fi
  if "$verified_gpu"; then sudo -n poweroff || sudo -n shutdown -h now || rc=1; fi
  exit "$rc"
}
run_job() {
  "$@" & job=$!
  local rc=0
  wait "$job" || rc=$?
  job=
  return "$rc"
}
trap finish EXIT
trap 'exit 143' TERM HUP INT
cd "$work"
export CUDA_VISIBLE_DEVICES=0 HF_HOME="$work/hf" HF_HUB_CACHE="$work/hf/hub"
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME
gpu=$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader) || gpu=unavailable
case "$tag/$gpu" in
  v100/*V100*|t4/*T4*) verified_gpu=true ;;
esac
(
  set +m
  while sleep 2; do
    if [[ $(curl -fsS --max-time 2 -H 'Metadata-Flavor: Google' \
      http://metadata.google.internal/computeMetadata/v1/instance/preempted 2>/dev/null) == TRUE ]]; then
      kill -TERM "$worker"
      exit
    fi
  done
) & notice=$!
if ! command -v gcloud >/dev/null; then
  run_job curl -fsSL --retry 3 -o cloud-sdk.tar.gz \
    https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz
  tar -xzf cloud-sdk.tar.gz
  export PATH="$work/google-cloud-sdk/bin:$PATH"
fi
status running null 30
"$verified_gpu" || die "GPU tag $tag differs from nvidia-smi: $gpu"
if gcloud storage ls "$uri/meta.json" >/dev/null 2>&1; then
  run_job gcloud storage rsync -r "$uri" "$out" --skip-if-dest-has-newer-mtime \
    --exclude='(^|/)\.|(^|/)status\.json$|(^|/)run\.log$' --quiet
fi
rm -f "$out/status.json" "$out/run.log"
if [[ ! -f "$out/meta.json" ]]; then
  rm -rf "$out"
  mkdir -p "$out"
fi
restored=true
run_job gcloud storage cp "$bucket/rebuttal_code.tar.gz" "$bucket/pixelprune.tar.gz" \
  "$bucket/bundles.sha256" "$bucket/$pack" .
sha256sum -c bundles.sha256
tar -xzf rebuttal_code.tar.gz
tar -xzf pixelprune.tar.gz
pyver="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ ! -f "/usr/include/python${pyver}/Python.h" ]] || ! command -v gcc >/dev/null 2>&1; then
  run_job sudo -n env DEBIAN_FRONTEND=noninteractive apt-get update -qq
  run_job sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "python${pyver}-dev" python3-dev gcc
fi
if [[ ! -x "$work/venv/bin/python" ]]; then
  if ! python3 -m venv "$work/venv"; then
    run_job sudo -n apt-get update -qq
    run_job sudo -n apt-get install -y python3-venv
    python3 -m venv "$work/venv"
  fi
fi
py="$work/venv/bin/python"
if ! "$py" -c "import torch, torchvision, transformers, accelerate, PIL; assert torch.__version__.split('+')[0]=='2.11.0' and transformers.__version__=='5.26.0'" >/dev/null 2>&1; then
  run_job "$py" -m pip install --upgrade pip
  run_job "$py" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url "https://download.pytorch.org/whl/$wheel"
  run_job "$py" -m pip install 'transformers==5.26.0' 'accelerate>=1' 'Pillow>=10'
fi
"$py" - "$arch" "$wheel" <<'PY'
import sys
import torch
arch, wheel = sys.argv[1:]
caps = torch.cuda.get_device_capability()
compiled = torch.cuda.get_arch_list()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), caps, compiled, flush=True)
if (torch.__version__.split("+")[0] != "2.11.0" or
    "cu" + torch.version.cuda.replace(".", "") != wheel or
    arch != "sm_%d%d" % caps or arch not in compiled):
    sys.exit("Installed wheel does not match the requested GPU architecture")
torch.ones(1, device="cuda").sum().item()
PY
run_job "$py" -u -m exp_v2.rebuttal_suite --part r2_cross_gpu --gpu-tag "$tag" --dtypes float16 \
  --image-tar "$work/$pack" --out-dir "$out" --cache-dir "$HF_HOME" --resume
exit 0
