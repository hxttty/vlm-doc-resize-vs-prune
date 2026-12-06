#!/usr/bin/env bash
# Guest entry point. The launcher owns the per-VM lock and redirects stdout/stderr.
set -euo pipefail
# nohup ignores HUP and a non-interactive launching shell may ignore INT in
# background jobs. Bash cannot trap signals ignored on entry. Reset those
# dispositions inside the detached session before installing the traps.
if [[ ${OVERNIGHT_RESET_SIGNALS:-} != 1 ]] && [[ $(uname -s) == Linux ]]; then
  exec env --default-signal=HUP --default-signal=INT OVERNIGHT_RESET_SIGNALS=1 bash "$0" "$@"
fi
export LC_ALL=C
run_id= poweroff=true
while (($#)); do
  case $1 in
    --run-id) run_id=${2:?missing run ID}; shift 2 ;;
    --no-poweroff) poweroff=false; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$ ]] || { echo "Invalid run ID" >&2; exit 2; }
out="$HOME/vlm_overnight_out/$run_id"
logs="$HOME/vlm_overnight_logs"
log="$logs/$run_id.log"
uri="${GCS_BUCKET:?Set GCS_BUCKET}/vlm_overnight/$run_id"
attempt=${OVERNIGHT_ATTEMPT:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
py="$HOME/vlm_venv/bin/python"
sync_pid= job_pid= notice_pid=
# Give each background job a process group so cleanup also reaches pip, Python
# subprocesses and in-flight gcloud transfers. wait is interruptible by Bash traps.
set -m
stop_group() {
  local pid=$1
  [[ -n $pid ]] || return 0
  kill -TERM -- "-$pid" 2>/dev/null || return 0
  sleep 0.3
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
write_status() {
  printf '{"status":"%s","exit_code":%s,"finish_utc":%s,"attempt":"%s"}\n' \
    "$1" "$2" "$3" "$attempt" > "$logs/$run_id.json.tmp" &&
    mv "$logs/$run_id.json.tmp" "$logs/$run_id.json"
}
upload_status() {
  timeout --foreground -k 1 "$1" gcloud storage cp "$logs/$run_id.json" "$uri/status.json" --quiet
}
sync_data() {
  timeout --foreground -k 1 "$1" gcloud storage rsync -r "$out" "$uri" --quiet
}
sync_log() {
  timeout --foreground -k 1 "$1" gcloud storage cp "$log" "$uri/$run_id.log" --quiet
}
final_sync_and_poweroff() {
  local rc=$? status=failed finished
  trap - EXIT
  trap '' TERM INT HUP
  set +e
  printf '%s %s\n' "$attempt" "$rc" > "$logs/$run_id.exit"
  stop_group "$sync_pid"
  stop_group "$job_pid"
  stop_group "$notice_pid"
  finished="\"$(date -u +%FT%TZ)\""
  if ((rc == 143)); then
    # The remaining Spot notice may be short. Publish the outcome immediately
    # while independently attempting the last checkpoint and log transfers.
    status=preempted
    write_status "$status" "$rc" "$finished"
    upload_status 16 & local marker=$!
    sync_data 18 & local data=$!
    sync_log 18 & local logfile=$!
    wait "$marker"; wait "$data"; wait "$logfile"
  else
    if ! sync_data 180 && ! sync_data 90; then ((rc)) || rc=1; fi
    if ! sync_log 30 && ! sync_log 20; then ((rc)) || rc=1; fi
    ((rc)) || status=completed
    write_status "$status" "$rc" "$finished"
    upload_status 20 || upload_status 20 || { ((rc)) || rc=1; }
  fi
  if "$poweroff"; then sudo -n poweroff || sudo -n shutdown -h now || rc=1; fi
  exit "$rc"
}
trap final_sync_and_poweroff EXIT
trap "exit 143" TERM INT HUP
mkdir -p "$out" "$logs"
touch "$log"
export HF_HOME="$HOME/hf_cache" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false HF_XET_HIGH_PERFORMANCE=1
unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER
suite="$HOME/vlm_overnight/exp_v2/run_overnight_suite.py"

# GCE signals the guest during shutdown. Also watch the guest metadata notice
# directly, so an SSH-launched process need not rely solely on init forwarding TERM.
worker_pid=$$
watch_notice() {
  set +m
  while sleep 2; do
    if [[ $(curl -fsS --max-time 2 -H 'Metadata-Flavor: Google' \
      http://metadata.google.internal/computeMetadata/v1/instance/preempted 2>/dev/null) == TRUE ]]; then
      kill -TERM "$worker_pid"
      return
    fi
  done
}
watch_notice & notice_pid=$!

restore() {
  set +m
  write_status running null null
  upload_status 20 || upload_status 20
  # Control files from previous attempts must never be mirrored back as results.
  timeout --foreground -k 2 600 gcloud storage rsync -r "$uri" "$out" \
    --exclude="^(status\\.json|${run_id//./\\.}\\.log)$" --skip-if-dest-has-newer-mtime --quiet ||
    echo "WARNING: restore incomplete; continuing with available local checkpoints." >&2
}
restore & job_pid=$!
wait "$job_pid"
job_pid=
periodic_sync() {
  set +m
  while sleep 300; do
    sync_data 240 || echo "Periodic checkpoint sync failed" >&2
    sync_log 30 || echo "Periodic log upload failed" >&2
  done
}
periodic_sync & sync_pid=$!

deps_ready() {
  "$py" -c 'import accelerate, datasets, PIL, qwen_vl_utils, scipy, sklearn, sentencepiece, safetensors, huggingface_hub, torch, torchvision, transformers
from packaging.version import Version
assert torch.version.cuda == "12.8" and Version(transformers.__version__) >= Version("4.57")'
}
run_suite() {
  set +m
  set -e
  cd "$HOME/vlm_overnight"
  if [[ ! -x $py ]] || ! deps_ready; then
    sudo -n apt-get -o DPkg::Lock::Timeout=120 update -qq
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y python3-dev python3-venv build-essential
    [[ -x $py ]] || python3 -m venv "$HOME/vlm_venv"
    "$py" -m pip --version
    echo '[OVERNIGHT_PIP_OK]'
    "$py" -m pip install --upgrade pip
    "$py" -m pip install --only-binary=:all: --upgrade --index-url https://download.pytorch.org/whl/cu128 torch torchvision
    "$py" -m pip install 'transformers>=4.57' accelerate datasets pillow qwen-vl-utils scipy scikit-learn sentencepiece safetensors huggingface_hub
    deps_ready
  fi
  "$py" -c 'import torch; print("GPU:", torch.cuda.get_device_name(0)); torch.zeros(1, device="cuda")'
  "$py" -m py_compile "$suite"
  echo '[OVERNIGHT_ENV_OK]'
  exec "$py" -u "$suite" --out-dir "$out" --gcs-sync-uri "$uri" "$@"
}
run_suite "$@" & job_pid=$!
wait "$job_pid"
job_pid=
