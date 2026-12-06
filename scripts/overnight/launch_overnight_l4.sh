#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
if [[ -n "${CLOUDSDK_PYTHON:-}" ]]; then export CLOUDSDK_PYTHON; fi
export PATH="$HOME/google-cloud-sdk/bin:$PATH"
PROJECT="${GCP_PROJECT:?Set GCP_PROJECT}"
BUCKET="${GCS_BUCKET:?Set GCS_BUCKET}/vlm_overnight"
IMAGE=pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261125
IMAGE_PROJECT=deeplearning-platform-release
root=$(cd "$(dirname "$0")/../.." && pwd -P)
run_id=$(date -u +%Y%m%dT%H%M%SZ)
vm=vlm-paper-l4 zone= dry=false poweroff=true iap=false
args=()
die() { echo "$*" >&2; exit 1; }
while (($#)); do
  case $1 in
    --run-id) run_id=${2:?missing run ID}; shift 2 ;;
    --vm) vm=${2:?missing VM name}; shift 2 ;;
    --zone) zone=${2:?missing zone}; shift 2 ;;
    --dry-run) dry=true; shift ;;
    --no-poweroff) poweroff=false; shift ;;
    --iap) iap=true; shift ;;
    --) shift; args+=("$@"); break ;;
    *) args+=("$1"); shift ;;
  esac
done
[[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$ ]] || die "Invalid run ID"
[[ $vm =~ ^[a-z]([a-z0-9-]{0,61}[a-z0-9])?$ ]] || die "Invalid VM name"
[[ -z $zone || $zone =~ ^[a-z]+-[a-z0-9]+-[a-z]$ ]] || die "Invalid zone"
[[ -r $root/exp_v2/run_overnight_suite.py ]] || die "Missing $root/exp_v2/run_overnight_suite.py"
[[ -r $root/scripts/overnight/remote_overnight_worker.sh ]] || die "Missing remote worker"
zones=(us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east1-d
       us-east4-a us-east4-b us-west1-a us-west1-b us-west4-a asia-east1-a asia-northeast1-a)
[[ -z $zone ]] || zones=("$zone")
remote_args=(--run-id "$run_id")
"$poweroff" || remote_args+=(--no-poweroff)
remote_args+=(-- ${args[@]+"${args[@]}"})
if "$dry"; then
  printf 'Offline dry run: %s (%s), run %s\nBackup: %s/%s\nWorker args:' "$vm" "${zone:-auto zone}" "$run_id" "$BUCKET" "$run_id"
  printf ' %q' "${remote_args[@]}"; printf '\n'
  exit 0
fi
compute=(gcloud compute instances --project="$PROJECT" --quiet)
inventory() {
  "${compute[@]}" list --format=json | "$CLOUDSDK_PYTHON" -c '
import json,sys
for vm in json.load(sys.stdin):
    s = vm.get("scheduling", {})
    l4 = sum(int(a["acceleratorCount"]) for a in vm.get("guestAccelerators", [])
             if a["acceleratorType"].split("/")[-1] == "nvidia-l4")
    machine = vm["machineType"].split("/")[-1]
    l4 = l4 or int(machine.startswith("g2-"))
    safe = (machine == "g2-standard-8" and l4 == 1 and s.get("provisioningModel") == "SPOT"
            and str((s.get("maxRunDuration") or {}).get("seconds")) == "28800"
            and s.get("instanceTerminationAction") == "STOP")
    print(vm["name"], vm["zone"].split("/")[-1], vm["status"], l4, int(safe))'
}
snapshot=$(inventory)
matches=$(awk -v vm="$vm" -v zone="$zone" '$1==vm && (zone=="" || $2==zone)' <<< "$snapshot")
occupied() {
  awk -v region="${1%-*}" -v vm="$vm" -v zone="$1" '
    $3=="RUNNING" && $4>0 && !($1==vm && $2==zone) {
      r=$2; sub(/-[^-]+$/,"",r); if(r==region) print $1 " (" $2 ")"
    }' <<< "$snapshot"
}
owned=false
handoff=false
cleanup() {
  local rc=$?
  trap - EXIT
  if "$owned" && ! "$handoff" && "$poweroff"; then
    echo "Stopping $vm after incomplete setup." >&2
    "${compute[@]}" stop "$vm" --zone="$zone" || echo "Check VM state immediately." >&2
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
if [[ -n $matches ]]; then
  [[ $matches != *$'\n'* ]] || die "Multiple VMs named $vm. Specify --zone."
  read -r _ zone state _ safe <<< "$matches"
  [[ $safe == 1 ]] || die "$vm lacks the requested L4 Spot configuration and 8-hour STOP fuse."
  case $state in
    RUNNING) ;;
    TERMINATED)
      busy=$(occupied "$zone")
      [[ -z $busy ]] || die "Regional L4 quota occupied by $busy. Cannot start $vm in $zone."
      "${compute[@]}" start "$vm" --zone="$zone"
      owned=true ;;
    *) die "$vm in $zone is $state; retry after the transition." ;;
  esac
else
  if awk -v vm="$vm" '$1==vm {found=1} END {exit !found}' <<< "$snapshot"; then
    die "$vm exists in another zone. Omit --zone to reuse it."
  fi
  for candidate in "${zones[@]}"; do
    busy=$(occupied "$candidate")
    if [[ -n $busy ]]; then echo "Skipping $candidate: regional L4 in use by $busy" >&2; continue; fi
    echo "Requesting Spot L4 in $candidate" >&2
    if "${compute[@]}" create "$vm" --zone="$candidate" --machine-type=g2-standard-8 \
      --provisioning-model=SPOT --max-run-duration=28800s \
      --instance-termination-action=STOP --maintenance-policy=TERMINATE \
      --boot-disk-size=200GB --boot-disk-type=pd-standard --network-tier=STANDARD \
      --metadata=install-nvidia-driver=True --scopes=https://www.googleapis.com/auth/cloud-platform \
      --image="$IMAGE" --image-project="$IMAGE_PROJECT"; then
      zone=$candidate; owned=true; break
    fi
    # Reconcile ambiguous create failures before attempting another zone.
    snapshot=$(inventory)
    if awk -v vm="$vm" '$1==vm {found=1} END {exit !found}' <<< "$snapshot"; then
      die "Create returned an error but $vm now exists. Rerun to reuse it."
    fi
  done
  "$owned" || die "No eligible zone could provision $vm."
fi

ssh_cmd=(gcloud compute ssh "${GCP_USER:-$USER}@$vm" --project="$PROJECT" --zone="$zone" --quiet
         --ssh-flag=-T --ssh-flag=-oBatchMode=yes --ssh-flag=-oConnectTimeout=15
         --ssh-flag=-oServerAliveInterval=5 --ssh-flag=-oServerAliveCountMax=3)
"$iap" && ssh_cmd+=(--tunnel-through-iap)
"$CLOUDSDK_PYTHON" - "${ssh_cmd[@]}" --command=true <<'PY'
import os, signal, subprocess, sys, time
deadline = time.monotonic() + 180
while time.monotonic() < deadline:
    with subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, start_new_session=True) as p:
        try:
            if p.wait(timeout=min(30, max(0, deadline-time.monotonic()))) == 0:
                break
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    time.sleep(min(3, max(0, deadline-time.monotonic())))
else:
    sys.exit("SSH readiness timed out after 180 seconds")
PY
attempt="$(date -u +%Y%m%dT%H%M%SZ)-$$-$RANDOM"
quoted=$("$CLOUDSDK_PYTHON" -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' "${remote_args[@]}")
# Stage separately. A competing launch cannot overwrite a live worker or its log.
stage=".overnight-upload-$attempt"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' -C "$root" -cf - exp_v2 scripts/overnight/remote_overnight_worker.sh |
  "${ssh_cmd[@]}" --command="set -eu; cd ~; mkdir '$stage'; tar -xf - -C '$stage'"
launch=$(cat <<'REMOTE'
set -eu
cd "$HOME"
trap 'rm -rf -- "$stage"' EXIT
mkdir -p vlm_overnight_logs vlm_overnight
exec 9>vlm_overnight_logs/worker.lock
flock -n 9 || { echo 'Another overnight worker owns this VM' >&2; exit 75; }
test -r "$stage/exp_v2/run_overnight_suite.py"
if [ -d vlm_overnight/exp_v2 ]; then mv vlm_overnight/exp_v2 "$stage/previous"; fi
mv "$stage/exp_v2" vlm_overnight/
mv "$stage/scripts/overnight/remote_overnight_worker.sh" vlm_overnight/
log="$HOME/vlm_overnight_logs/$id.log"
if [ -e "$log" ]; then mv "$log" "$log.previous-$OVERNIGHT_ATTEMPT"; fi
REMOTE
)
# Once dispatch begins a lost SSH acknowledgement is ambiguous. The guest
# owns shutdown from here, with the Compute Engine fuse as its backstop.
handoff=true
"${ssh_cmd[@]}" --command="stage=$stage; id=$run_id; export OVERNIGHT_ATTEMPT=$attempt
$launch
setsid nohup bash ~/vlm_overnight/remote_overnight_worker.sh $quoted </dev/null >\"\$log\" 2>&1 &
echo \$! > ~/vlm_overnight_logs/$run_id.pid"
printf 'VM: %s (%s)\nRUN_ID: %s\nBackup: %s/%s\n' "$vm" "$zone" "$run_id" "$BUCKET" "$run_id"
printf 'VM status: %q compute instances describe %q --project=%q --zone=%q --format=%q\n' "$HOME/google-cloud-sdk/bin/gcloud" "$vm" "$PROJECT" "$zone" 'value(status)'
printf 'Fetch: %q --run-id %q\n' "$root/scripts/overnight/fetch_overnight_results.sh" "$run_id"
monitor=$(cat <<'REMOTE'
cd "$HOME/vlm_overnight_logs" || exit 1
pid=$(cat "$id.pid") || exit 1
for ((elapsed=0; elapsed<=90; elapsed+=5)); do
  if [[ -e $id.json ]] && grep -Fq "\"attempt\":\"$attempt\"" "$id.json" && ! grep -q '"status":"running"' "$id.json"; then
    cat "$id.json"; tail -40 "$id.log"
    grep -q '"status":"completed"' "$id.json"; exit $?
  fi
  if [[ -f $id.exit ]] && read -r owner rc < "$id.exit" && [[ $owner == "$attempt" ]]; then
    if ((rc)); then tail -60 "$id.log"; echo "Worker exited with code $rc" >&2; exit 1; fi
    sleep 5; continue
  fi
  if ! kill -0 "$pid" 2>/dev/null; then tail -60 "$id.log"; exit 1; fi
  tail -3 "$id.log"
  if grep -Fxq '[OVERNIGHT_HEALTHY]' "$id.log"; then echo "Model loaded and equivalence check passed! Safe to close Mac lid."; exit 0; fi
  if ((elapsed>=60)) && grep -Fxq '[OVERNIGHT_ENV_OK]' "$id.log"; then
    echo "GPU & Python env verified; model loading and equivalence check in progress."; exit 0
  fi
  if ((elapsed>=60)) && grep -Fxq '[OVERNIGHT_PIP_OK]' "$id.log"; then
    echo "Worker alive; pip verified, dependency installation in progress."; exit 0
  fi
  ((elapsed==90)) || sleep 5
done
tail -40 "$id.log"; echo "Startup unconfirmed; detached worker may still be bootstrapping." >&2; exit 1
REMOTE
)
if ! "${ssh_cmd[@]}" --command="id=$run_id attempt=$attempt bash -s" <<< "$monitor"; then
  echo "Checking GCS in case the worker already powered off." >&2
  if ! gcloud storage cat "$BUCKET/$run_id/status.json" | "$CLOUDSDK_PYTHON" -c '
import json,sys
s=json.load(sys.stdin); print(s)
sys.exit(0 if s.get("attempt")==sys.argv[1] and s.get("status")=="completed" else 1)' "$attempt"; then
    gcloud storage cat "$BUCKET/$run_id/$run_id.log" | tail -60 || true
    die "Healthy startup could not be verified. Use the status and fetch commands above."
  fi
fi
