#!/usr/bin/env bash
# Launch only the existing shield L4 via IAP. Its boot disk and hot HF cache persist across stops.
set -euo pipefail
export LC_ALL=C
id=clearexit-v2-rebuttal-01
vm=vlm-paper-l4
project="${GCP_PROJECT:?Set GCP_PROJECT}"
zone=asia-east1-a
uri="${GCS_BUCKET:?Set GCS_BUCKET}/vlm_overnight/$id"
pack=p0_selector_32_images.tar.gz
die() { echo "$*" >&2; exit 1; }

if [[ ${1:-} == --guest ]]; then
  poweroff=${2:?} pixel=${3:?}
  host_name=$(curl -fsS --max-time 3 -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/name)
  [[ $host_name == "$vm" ]] || die "Expected $vm"
  set -m
  worker=$$ job= periodic= notice= restored=false
  out="$HOME/vlm_overnight_out/$id"
  log="$HOME/vlm_overnight_logs/$id.log"
  py="$HOME/vlm_venv/bin/python"
  mkdir -p "$out"
  export HF_HOME="$HOME/hf_cache" HF_HUB_CACHE="$HOME/hf_cache/hub" HF_DATASETS_CACHE="$HOME/hf_cache/datasets"
  export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  unset PYTHONHOME PYTHONPATH

  copy() { timeout --foreground -k 1 "$1" gcloud storage cp "$2" "$3" --quiet; }
  sync_log() {
    cp "$log" "$log.upload" || return 1
    copy "$1" "$log.upload" "$uri/$id.log"
  }
  sync_part() {
    local part=$1 deadline=$((SECONDS + $2)) remaining complete=false
    local dir="$out/$part"
    [[ -f $dir/meta.json ]] || return 0
    [[ ! -f $dir/checksums.sha256 ]] || complete=true
    # Publish identity first. A completion checksum is visible only after all of its members.
    copy "$2" "$dir/meta.json" "$uri/$part/meta.json" || return 1
    remaining=$((deadline - SECONDS))
    ((remaining > 0)) || return 1
    timeout --foreground -k 1 "$remaining" gcloud storage rsync -r "$dir" "$uri/$part" \
      --exclude='(^|/)\.|^meta\.json$|^checksums\.sha256$' --quiet || return 1
    if "$complete"; then
      remaining=$((deadline - SECONDS))
      ((remaining > 0)) && copy "$remaining" "$dir/checksums.sha256" "$uri/$part/checksums.sha256"
    fi
  }
  sync_data() {
    local a b p rc=0
    sync_part r1_l4_roofline "$1" & a=$!
    sync_part r1_qwen8_floor "$1" & b=$!
    (if [[ -f $out/$pack ]]; then
       timeout --foreground -k 1 "$1" gcloud storage cp --no-clobber "$out/$pack" "$uri/$pack" --quiet
     fi) & p=$!
    wait "$a" || rc=1
    wait "$b" || rc=1
    wait "$p" || rc=1
    return "$rc"
  }
  status() {
    printf '{"run_id":"%s","status":"%s","exit_code":%s,"utc":"%s"}\n' \
      "$id" "$1" "$2" "$(date -u +%FT%TZ)" > "$out/.status.tmp" || return 1
    mv "$out/.status.tmp" "$out/status.json" || return 1
    copy "$3" "$out/status.json" "$uri/status.json"
  }
  stop_group() {
    [[ -n $1 ]] || return 0
    kill -TERM -- "-$1" 2>/dev/null || return 0
    for ((i=0; i<$2; i++)); do
      kill -0 "$1" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL -- "-$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
  }
  finish() {
    rc=$?
    trap - EXIT
    trap '' TERM HUP INT
    set +e
    stop_group "$notice" 1
    stop_group "$periodic" 2
    stop_group "$job" 25  # Python unwinds the active page and commits its dirty Book shard.
    if ((rc == 143)); then
      status preempted 143 14 & m=$!
      (if "$restored"; then sync_data 14; fi) & d=$!
      sync_log 14 & l=$!
      wait "$m"; wait "$d"; wait "$l"
    else
      if "$restored"; then sync_data 120 || sync_data 60 || rc=1; fi
      sync_log 30 || sync_log 20 || rc=1
      state=failed
      if ((rc == 0)); then state=completed; fi
      status "$state" "$rc" 20 || status "$state" "$rc" 15 || rc=1
    fi
    if [[ $poweroff == yes ]]; then sudo -n poweroff || sudo -n shutdown -h now || rc=1; fi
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
  status running null 30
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
  run_job gcloud storage cp "$uri/rebuttal_code.tar.gz" "$uri/pixelprune.tar.gz" "$uri/bundles.sha256" .
  sha256sum -c bundles.sha256
  tar -xzf rebuttal_code.tar.gz
  tar -xzf pixelprune.tar.gz
  # Restore only this VM's sub-prefixes (avoid negative-lookahead regex in gcloud storage rsync).
  for sub in r1_l4_roofline r1_qwen8_floor; do
    if gcloud storage ls "$uri/$sub/" >/dev/null 2>&1; then
      mkdir -p "$out/$sub"
      run_job gcloud storage rsync -r "$uri/$sub" "$out/$sub" --skip-if-dest-has-newer-mtime \
        --exclude='(^|/)\.' --quiet
    fi
  done
  if [[ ! -f $out/$pack ]] && gcloud storage ls "$uri/$pack" >/dev/null 2>&1; then
    run_job gcloud storage cp "$uri/$pack" "$out/$pack" --quiet
  fi
  restored=true
  (
    set +m
    while sleep 60; do
      sync_data 90 || echo "Periodic checkpoint upload failed"
      sync_log 25 || echo "Periodic log upload failed"
    done
  ) & periodic=$!
  flags=(--cache-dir "$HF_HOME" --resume)
  # Export first so a preemption during either sweep cannot strand the second VM.
  run_job "$py" -u -m exp_v2.rebuttal_suite --part export_p0_images --out-dir "$out" "${flags[@]}"
  run_job gcloud storage cp "$out/$pack" "$uri/$pack" --quiet
  run_job "$py" -u -m exp_v2.rebuttal_suite --part r1_l4_roofline --out-dir "$out/r1_l4_roofline" "${flags[@]}"
  run_job "$py" -u -m exp_v2.rebuttal_suite --part r1_qwen8_floor --out-dir "$out/r1_qwen8_floor" "$pixel" "${flags[@]}"
  exit 0
fi

poweroff=no pixel=--include-pixelprune dry=false
while (($#)); do
  case $1 in
    --poweroff) poweroff=yes ;;
    --include-pixelprune|--no-include-pixelprune) pixel=$1 ;;
    --dry-run) dry=true ;;
    *) die "Usage: $0 [--poweroff] [--no-include-pixelprune] [--dry-run]" ;;
  esac
  shift
done
if "$dry"; then
  echo "$vm ($zone), export_p0_images, r1_l4_roofline, r1_qwen8_floor $pixel, poweroff=$poweroff, $uri/"
  exit 0
fi
root=$(cd "$(dirname "$0")/../.." && pwd -P)
local_py="${LOCAL_PYTHON:-python3}"
if [[ -x $local_py ]]; then export CLOUDSDK_PYTHON="${CLOUDSDK_PYTHON:-$local_py}"; fi
export PATH="$HOME/google-cloud-sdk/bin:$PATH"
loc=(--project="$project" --zone="$zone" --quiet)
host=${GCP_USER:-$USER}@$vm
ssh_vm() {
  gcloud compute ssh "$host" "${loc[@]}" --tunnel-through-iap --ssh-flag=-T --ssh-flag=-oBatchMode=yes \
    --ssh-flag=-oConnectTimeout=12 --command="$1"
}
state=$(gcloud compute instances describe "$vm" "${loc[@]}" --format='value(status,machineType.basename(),scheduling.provisioningModel,scheduling.instanceTerminationAction)')
read -r power machine provisioning action <<< "$state"
[[ $machine == g2-standard-8 && $provisioning == SPOT && $action == STOP ]] || die "Unexpected L4 machine or termination policy"
tmp=$(mktemp -d)
started=false dispatched=false
cleanup() {
  rc=$?
  trap - EXIT
  rm -rf -- "$tmp"
  if "$started" && ! "$dispatched"; then gcloud compute instances stop "$vm" "${loc[@]}" || rc=1; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM HUP INT
cd "$root"
ref=results/overnight/clearexit-v2-shield-01
files=(exp_v2/{__init__,rebuttal_suite,adapters,benchmark_plan,checkpoints,datasets_eval,litmus_suite,scorers,shield_diagnostics,shield_methods,shield_panels,shield_suite,spectral_audit}.py
       scripts/overnight/{launch_rebuttal_l4,run_cross_gpu_sweep}.sh
       "$ref"/{environment.json,panels/{index,sources,panel_160,legacy_32}.json,p0/selector_timing.json}
       "$ref"/calibration/{qwen3_4b_main,qwen3_8b}/frozen.json
       "$ref"/p4/roofline_qwen3_8b.json
       results/overnight/clearexit-v2-litmus-01/roofline/roofline_batch_sweep.csv
       "$ref"/{p4/matrix,p0/legacy}/{manifest.json,predictions_*.json})
COPYFILE_DISABLE=1 tar -czf "$tmp/rebuttal_code.tar.gz" "${files[@]}"
COPYFILE_DISABLE=1 tar --exclude=__pycache__ --exclude='*.pyc' -czf "$tmp/pixelprune.tar.gz" \
  third_party/PixelPrune/{LICENSE,pixelprune}
(cd "$tmp" && shasum -a 256 rebuttal_code.tar.gz pixelprune.tar.gz > bundles.sha256)
gcloud storage cp "$tmp/rebuttal_code.tar.gz" "$tmp/pixelprune.tar.gz" "$tmp/bundles.sha256" \
  scripts/overnight/run_cross_gpu_sweep.sh "$uri/" --quiet
case $power in
  TERMINATED) gcloud compute instances start "$vm" "${loc[@]}"; started=true ;;
  RUNNING) ;;
  *) die "Cannot dispatch while $vm is $power" ;;
esac
ready=false
for ((i=0; i<15; i++)); do
  if ssh_vm true </dev/null; then ready=true; break; fi
  sleep 3
done
"$ready" || die "IAP SSH readiness timed out"
stage=".rebuttal-$(date -u +%Y%m%dT%H%M%SZ)-$$"
ssh_vm "umask 077; mkdir '$stage'"
gcloud compute scp scripts/overnight/launch_rebuttal_l4.sh "$host:$stage/guest.sh" "${loc[@]}" --tunnel-through-iap
# Hold the same flock as shield across the detached worker and its children.
dispatched=true
ssh_vm "set -eu; cd '$stage'; mkdir -p ../vlm_overnight_logs; exec 9>../vlm_overnight_logs/worker.lock
flock -n 9 || { echo 'Overnight worker lock is busy' >&2; exit 75; }
setsid nohup env --default-signal=INT --default-signal=HUP bash guest.sh --guest '$poweroff' '$pixel' \
  </dev/null >>'../vlm_overnight_logs/$id.log' 2>&1 &
echo \$! >'../vlm_overnight_logs/$id.pid'"
echo "Dispatched $id on $vm. Status and results at $uri/"
