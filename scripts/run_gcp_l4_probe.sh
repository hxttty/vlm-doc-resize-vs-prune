#!/usr/bin/env bash
# Usage: run_gcp_l4_probe.sh [--dry-run] [--keep-running] [probe arguments ...]
set -euo pipefail
if [[ -n "${CLOUDSDK_PYTHON:-}" ]]; then export CLOUDSDK_PYTHON; fi
export PATH="$HOME/google-cloud-sdk/bin:$PATH"
PROJECT="${GCP_PROJECT:?Set GCP_PROJECT}"
ZONE="${GCP_ZONE:-us-central1-a}"
INSTANCE="${GCP_INSTANCE:?Set GCP_INSTANCE}"
USER_HOST="${GCP_USER_HOST:-${USER}@${INSTANCE}}"
location=(--project="$PROJECT" --zone="$ZONE" --quiet)
ssh_cmd=(gcloud compute ssh "$USER_HOST" "${location[@]}" --ssh-flag=-T
  --ssh-flag=-oBatchMode=yes --ssh-flag=-oConnectTimeout=8)

dry_run=false
keep_running=false
fetch_needed=false
args=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=true ;;
    --keep-running) keep_running=true ;;
    *) args+=("$arg") ;;
  esac
done

vm_status() {
  gcloud compute instances describe "$INSTANCE" "${location[@]}" --format='value(status)'
}

stop_vm() {
  local attempt state
  for attempt in 1 2 3; do
    gcloud compute instances stop "$INSTANCE" "${location[@]}" || echo "Stop attempt $attempt failed." >&2
    state=$(vm_status) || state=UNKNOWN
    if [[ $state == TERMINATED ]]; then break; fi
    if (( attempt < 3 )); then sleep 3; fi
  done
  echo "Final VM status ($INSTANCE): $state"
  [[ $state == TERMINATED ]]
}

cleanup() {
  local rc=$? state
  trap - EXIT
  trap '' INT TERM HUP
  set +e
  if "$fetch_needed"; then
    echo "Fetching probe output to $results"
    if ! "${ssh_cmd[@]}" --ssh-flag=-oServerAliveInterval=10 --ssh-flag=-oServerAliveCountMax=3 \
        --command='tar -C "$HOME/vlm_probe_out" -cf - .' | tar -C "$results" -xf -; then
      echo "Result transfer failed. Check partial files in $results." >&2
      if (( rc == 0 )); then rc=1; fi
    fi
  fi
  if "$dry_run" || "$keep_running"; then
    if ! state=$(vm_status); then
      state=UNKNOWN
      if (( rc == 0 )); then rc=1; fi
    fi
    echo "Final VM status ($INSTANCE): $state"
  elif ! stop_vm; then
    echo "Could not confirm shutdown of $INSTANCE. Check Compute Engine immediately." >&2
    if (( rc == 0 )); then rc=1; fi
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

root=$(cd "$(dirname "$0")/.." && pwd -P)
for file in probes/run_l4_probes.py scripts/remote_setup_and_run.sh; do
  if [[ ! -f $root/$file || ! -r $root/$file ]]; then
    echo "Missing or unreadable local input: $root/$file" >&2
    exit 1
  fi
done
if "$dry_run"; then
  echo "Local inputs present. Checking VM status."
  exit 0
fi

stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
results="$root/results/$stamp"
log="$root/logs/$stamp.log"
mkdir -p "$root/logs" "$root/results"
mkdir "$results"
status=$(vm_status)
if [[ $status != RUNNING ]]; then
  gcloud compute instances start "$INSTANCE" "${location[@]}"
fi

# Include gcloud startup and SSH negotiation in the same 120-second deadline.
"$CLOUDSDK_PYTHON" - "${ssh_cmd[@]}" --command=true <<'PY'
import os, signal, subprocess, sys, time
deadline = time.monotonic() + 120
while time.monotonic() < deadline:
    with subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, start_new_session=True) as child:
        try:
            if child.wait(timeout=min(15, max(0, deadline - time.monotonic()))) == 0:
                break
        except subprocess.TimeoutExpired:
            pass
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    time.sleep(min(3, max(0, deadline - time.monotonic())))
else:
    sys.exit("SSH did not become ready within 120 seconds.")
PY

# Stage a complete snapshot before replacing the previous probe tree.
COPYFILE_DISABLE=1 tar -C "$root" -cf - probes scripts/remote_setup_and_run.sh |
  "${ssh_cmd[@]}" --command='
    set -eu
    mkdir -p "$HOME/vlm_probe"
    cd "$HOME/vlm_probe"
    stage=$(mktemp -d .upload.XXXXXXXX)
    trap '\''rm -rf -- "$stage"'\'' EXIT
    tar -xf - -C "$stage"
    test -f "$stage/probes/run_l4_probes.py"
    if [ -e probes ]; then mv probes "$stage/previous-probes"; fi
    mv "$stage/probes" probes
    mv "$stage/scripts/remote_setup_and_run.sh" .
  '

# Preserve earlier outputs on the VM; each download belongs to one invocation.
"${ssh_cmd[@]}" --command="set -eu; cd ~; if [ -e vlm_probe_out ]; then
  mv -T vlm_probe_out vlm_probe_out.previous-$stamp; fi; mkdir vlm_probe_out"
fetch_needed=true
remote_command=$("$CLOUDSDK_PYTHON" -c 'import shlex, sys
print("exec bash ~/vlm_probe/remote_setup_and_run.sh " + shlex.join(sys.argv[1:]))' \
  ${args[@]+"${args[@]}"})
echo "Streaming probe output to $log"
set +e
"${ssh_cmd[@]}" --ssh-flag=-oServerAliveInterval=30 --ssh-flag=-oServerAliveCountMax=120 \
  --command="$remote_command" 2>&1 | tee "$log"
statuses=("${PIPESTATUS[@]}")
if (( statuses[0] != 0 )); then exit "${statuses[0]}"; fi
exit "${statuses[1]}"
