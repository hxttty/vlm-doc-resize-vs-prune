#!/usr/bin/env bash
# Launch a detached, resumable run on the existing L4 and its hot HF disk.
set -euo pipefail
export LC_ALL=C
project="${GCP_PROJECT:?Set GCP_PROJECT}"
vm=vlm-paper-l4
zone=asia-east1-a
bucket="${GCS_BUCKET:?Set GCS_BUCKET}/vlm_overnight"
die() { echo "$*" >&2; exit 1; }

guest() {
  local id=$1 parts=$2 attempt=$3
  local out="$HOME/vlm_overnight_out/$id" logs="$HOME/vlm_overnight_logs"
  local uri="$bucket/$id" log="$logs/$id.log" py="$HOME/vlm_venv/bin/python"
  local sync_pid= job_pid= notice_pid= worker_pid=$$ restored=false
  # A process group per job lets a signal interrupt wait and stop descendants.
  set -m
  stop_job() {
    [[ -n $1 ]] || return 0
    kill -TERM -- "-$1" 2>/dev/null || return 0
    sleep 0.3
    kill -KILL -- "-$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
  }
  sync_data() {
    timeout --foreground -k 1 "$1" gcloud storage rsync -r "$out" "$uri" --exclude='(^|/)\.' --quiet
  }
  sync_log() {
    timeout --foreground -k 1 "$1" gcloud storage cp "$log" "$uri/$id.log" --quiet
  }
  marker() {
    printf '{"status":"%s","exit_code":%s,"attempt":"%s","utc":"%s"}\n' \
      "$1" "$2" "$attempt" "$(date -u +%FT%TZ)" > "$logs/$id.json.tmp" &&
      mv "$logs/$id.json.tmp" "$logs/$id.json" &&
      timeout --foreground -k 1 "${3:-15}" gcloud storage cp "$logs/$id.json" "$uri/status.json" --quiet
  }
  finish() {
    local rc=$? status=failed
    trap - EXIT
    trap '' TERM INT HUP
    set +e
    if ((rc == 143)); then
      # Allow the Python SIGTERM handler to commit its current ten-page shard.
      # Bound the entire drain/upload window to 17 seconds, including kill grace.
      local deadline=$((SECONDS + 17))
      if [[ -n $job_pid ]]; then
        kill -TERM -- "-$job_pid" 2>/dev/null
        for ((i=0; i<12; i++)); do
          kill -0 "$job_pid" 2>/dev/null || break
          sleep 0.2
        done
      fi
      stop_job "$sync_pid"
      stop_job "$notice_pid"
      stop_job "$job_pid"
      local remaining=$((deadline - SECONDS - 1))
      ((remaining > 0)) || remaining=1
      marker preempted "$rc" "$remaining" & local m=$!
      (if "$restored"; then sync_data "$remaining"; fi) & local d=$!
      sync_log "$remaining" & local l=$!
      wait "$m"; wait "$d"; wait "$l"
    else
      stop_job "$job_pid"
      stop_job "$sync_pid"
      stop_job "$notice_pid"
      if "$restored"; then sync_data 120 || sync_data 60 || rc=1; fi
      sync_log 30 || sync_log 15 || rc=1
      ((rc)) || status=completed
      marker "$status" "$rc" || marker "$status" "$rc" || rc=1
    fi
    sudo -n poweroff || sudo -n shutdown -h now || rc=1
    exit "$rc"
  }
  # Keep guest's local variables in scope until finish runs.
  trap finish EXIT
  trap 'exit 143' TERM INT HUP
  mkdir -p "$out" "$logs"
  export HF_HOME="$HOME/hf_cache" CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  unset PYTHONHOME PYTHONPATH
  export PYTHONDONTWRITEBYTECODE=1
  marker running null
  (
    set +m
    while sleep 2; do
      if [[ $(curl -fsS --max-time 2 -H 'Metadata-Flavor: Google' \
        http://metadata.google.internal/computeMetadata/v1/instance/preempted 2>/dev/null) == TRUE ]]; then
        kill -TERM "$worker_pid"
        exit 0
      fi
    done
  ) & notice_pid=$!
  (
    set +m
    timeout --foreground -k 5 300 gcloud storage rsync -r "$uri" "$out" --skip-if-dest-has-newer-mtime \
      --exclude="^(status\\.json|${id//./\\.}\\.log)$" --quiet
  ) & job_pid=$!
  wait "$job_pid"
  job_pid=
  restored=true
  (
    set +m
    [[ -x $py ]] || die "Missing the overnight Python environment at $py"
    "$py" -c 'import torch, transformers; print("GPU", torch.cuda.get_device_name(), "torch", torch.__version__, "transformers", transformers.__version__, flush=True)'
    exec "$py" -u -m exp_v2.shield_suite --out-dir "$out" \
      --cache-dir "$HF_HOME" --run-id "$id" --parts "$parts"
  ) & job_pid=$!
  (
    set +m
    while sleep 60; do
      sync_data 90 || echo "Periodic GCS sync failed" >&2
      sync_log 20 || echo "Periodic log upload failed" >&2
    done
  ) & sync_pid=$!
  local rc=0
  wait "$job_pid" || rc=$?
  job_pid=
  exit "$rc"
}
if [[ ${1:-} == --guest ]]; then
  shift
  guest "$@"
fi

root=$(cd "$(dirname "$0")/../.." && pwd -P)
local_py="${LOCAL_PYTHON:-python3}"
export CLOUDSDK_PYTHON="${CLOUDSDK_PYTHON:-$local_py}"
export PATH="$HOME/google-cloud-sdk/bin:$PATH"
ssh_vm() {
  local host=$1; shift
  gcloud compute ssh "$host" --project="$project" --zone="$zone" --quiet --tunnel-through-iap \
    --ssh-flag=-T --ssh-flag=-oBatchMode=yes --ssh-flag=-oConnectTimeout=12 \
    --ssh-flag=-oServerAliveInterval=10 --ssh-flag=-oServerAliveCountMax=3 --command="$1"
}
# rsync calls its remote shell as HOST COMMAND [ARGS]. Keep its binary stream on stdout.
if [[ ${1:-} == --rsync-ssh ]]; then
  shift
  host=$1; shift
  [[ $host == "$vm" || $host == "${GCP_USER:-$USER}@$vm" ]] || die "Unexpected rsync host"
  printf -v quoted '%q ' "$@"
  ssh_vm "${GCP_USER:-$USER}@$vm" "$quoted"
  exit $?
fi
id=clearexit-v2-shield-01 parts=all dry=false
while (($#)); do
  case $1 in
    --run-id) id=${2:?missing run ID}; shift 2 ;;
    --parts) parts=${2:?missing parts}; shift 2 ;;
    --dry-run) dry=true; shift ;;
    --iap|--tunnel-through-iap) shift ;; # IAP is always enabled.
    *) die "Usage: $0 [--run-id ID] [--parts all|p0,p1,p2,p3,p4] [--dry-run]" ;;
  esac
done
[[ $id =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ && $id != clearexit-v2-night-01 && $id != clearexit-v2-addon-01 && $id != clearexit-v2-litmus-01 ]] || die "Invalid or reserved run ID"
part='(p0|p1|p2|p3|p4)'
[[ $parts == all || $parts =~ ^$part(,$part)*$ ]] || die "Invalid --parts"
if "$dry"; then
  printf 'Offline dry run for %s in %s via IAP\nRun %s (%s)\nGCS %s/%s/\nSpot and systemd poweroff fuses 27000s (7.5 h)\n' \
    "$vm" "$zone" "$id" "$parts" "$bucket" "$id"
  exit 0
fi

compute=(gcloud compute instances)
loc=(--project="$project" --zone="$zone" --quiet)
snapshot=$("${compute[@]}" describe "$vm" "${loc[@]}" --format=json)
state=$("$CLOUDSDK_PYTHON" -c '
import json, sys
vm = json.load(sys.stdin)
s = vm["scheduling"]
gpu = vm.get("guestAccelerators", [])
if (vm["machineType"].split("/")[-1] != "g2-standard-8" or
    (gpu and sum(int(a["acceleratorCount"]) for a in gpu if a["acceleratorType"].split("/")[-1] == "nvidia-l4") != 1) or
    s.get("provisioningModel") != "SPOT" or s.get("instanceTerminationAction") != "STOP"):
    sys.exit("Expected the overnight Spot L4 with a STOP termination action")
duration = s.get("maxRunDuration") or 0
seconds = duration.get("seconds", 0) if isinstance(duration, dict) else str(duration).removesuffix("s")
print(vm["status"], int(seconds))' <<< "$snapshot")
read -r power duration <<< "$state"
started=false dispatched=false
cleanup() {
  local rc=$?
  trap - EXIT
  if "$started" && ! "$dispatched"; then
    "${compute[@]}" stop "$vm" "${loc[@]}" || rc=1
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM HUP INT
case $power in
  TERMINATED)
    # Before boot, cap even an interrupted SSH/upload attempt. Replace the shorter litmus fuse before boot.
    if ((duration != 27000)); then
      "${compute[@]}" set-scheduling "$vm" "${loc[@]}" --provisioning-model=SPOT \
        --max-run-duration=27000s --instance-termination-action=STOP --maintenance-policy=TERMINATE
    fi
    "${compute[@]}" start "$vm" "${loc[@]}"
    started=true ;;
  RUNNING) ((duration == 27000)) || die "Running VM has a different Spot fuse (${duration}s); dispatch from TERMINATED to set 27000s." ;;
  *) die "Cannot dispatch while $vm is $power" ;;
esac
host="${GCP_USER:-$USER}@$vm"
ready=false
for ((i=0;i<15;i++)); do
  if ssh_vm "$host" true </dev/null; then ready=true; break; fi
  sleep 3
done
"$ready" || die "IAP SSH readiness timed out"
attempt="$(date -u +%Y%m%dT%H%M%SZ)-$$-$RANDOM"
stage=".shield-upload-$attempt"
ssh_vm "$host" "umask 077; mkdir '$stage'"
cd "$root"
files=(exp_v2/ third_party/PixelPrune/ scripts/overnight/)
shopt -s nullglob
for manifest in results/overnight/clearexit-v2-{night,addon,litmus}-01/*/*/manifest.json; do
  files+=("$manifest")
done
for ds in DocVQA ChartQA OCRBench TextVQA; do
  pred="results/overnight/clearexit-v2-night-01/qwen3_4b_main/$ds/predictions_00000.json"
  [[ ! -s $pred ]] || files+=("$pred")
done
vendor_commit=$(git -C third_party/PixelPrune rev-parse HEAD)
source_commit=$(git rev-parse HEAD 2>/dev/null || true)
COPYFILE_DISABLE=1 rsync -aR --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' \
  -e "bash scripts/overnight/launch_shield_l4.sh --rsync-ssh" "${files[@]}" "$vm:$stage/"

launch=$(cat <<'REMOTE'
set -euo pipefail
mkdir -p "$HOME/vlm_overnight_logs"
logs="$HOME/vlm_overnight_logs"
exec 9>"$logs/worker.lock"
flock -n 9 || { echo 'The overnight worker lock is busy' >&2; exit 75; }
trap 'sudo -n poweroff || sudo -n shutdown -h now' ERR
cd "$HOME/$stage"
test -s exp_v2/shield_suite.py
test -s third_party/PixelPrune/pixelprune/patches/qwen3_vl_hf.py
# Independent of the detached shell, Python process, GCS and SSH connection.
sudo -n systemd-run --unit="shield-poweroff-$attempt" --on-active=27000s --timer-property=AccuracySec=1s \
  /usr/bin/systemctl poweroff
if [[ -f $logs/$id.log ]]; then mv "$logs/$id.log" "$logs/$id.log.$attempt"; fi
setsid nohup env --default-signal=INT --default-signal=HUP bash scripts/overnight/launch_shield_l4.sh \
  --guest "$id" "$parts" "$attempt" </dev/null >"$logs/$id.log" 2>&1 &
echo $! > "$logs/$id.pid"
REMOTE
)
# After dispatch starts, lost acknowledgement is ambiguous. The guest owns its
# lock and shutdown. A busy lock must never stop someone else's active worker.
dispatched=true
ssh_vm "$host" "SHIELD_SOURCE_COMMIT='$source_commit' SHIELD_VENDOR_COMMIT='$vendor_commit' id='$id' parts='$parts' attempt='$attempt' stage='$stage' bash -s" <<< "$launch"
printf 'Dispatched %s on %s (%s). Checkpoints and status: %s/%s/\n' "$id" "$vm" "$zone" "$bucket" "$id"
