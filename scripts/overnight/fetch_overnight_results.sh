#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
if [[ -n "${CLOUDSDK_PYTHON:-}" ]]; then export CLOUDSDK_PYTHON; fi
export PATH="$HOME/google-cloud-sdk/bin:$PATH"
PROJECT="${GCP_PROJECT:?Set GCP_PROJECT}"
BUCKET="${GCS_BUCKET:?Set GCS_BUCKET}/vlm_overnight"
root=$(cd "$(dirname "$0")/../.." && pwd -P)
run_id=
case $# in
  0) ;;
  2) [[ $1 == --run-id && -n $2 ]] || { echo "Usage: $0 [--run-id ID]" >&2; exit 2; }; run_id=$2 ;;
  *) echo "Usage: $0 [--run-id ID]" >&2; exit 2 ;;
esac
# Report VM state even if a first checkpoint has not reached the bucket yet.
vm_rc=0
if rows=$(gcloud compute instances list --project="$PROJECT" --filter='name=(vlm-paper-l4 vlm-probe-l4)' \
    --format='value(name,zone.basename(),status)'); then
  for vm in vlm-paper-l4 vlm-probe-l4; do
    awk -v vm="$vm" '$1==vm {print $1, $2, $3; found=1} END {if(!found) print vm, "ABSENT"}' <<< "$rows"
  done
else
  echo "Could not verify VM states in $PROJECT." >&2; vm_rc=1
fi
if [[ -z $run_id ]]; then
  # Sort by the newest status-object timestamp, including user-named runs.
  listing=$(gcloud storage ls -l "$BUCKET/*/status.json")
  run_id=$(awk -v prefix="$BUCKET/" '$1~/^[0-9]+$/ && index($3,prefix)==1 {
    split(substr($3,length(prefix)+1),p,"/"); if ($2>=latest) {latest=$2; id=p[1]}
  } END {print id}' <<< "$listing")
  [[ -n $run_id ]] || { echo "No run status found under $BUCKET/" >&2; exit 1; }
fi
[[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$ ]] || { echo "Invalid run ID" >&2; exit 2; }
dest="$root/results/overnight/$run_id"
mkdir -p "$dest"
gcloud storage rsync -r "$BUCKET/$run_id" "$dest" --quiet
printf 'Results: %s\n' "$dest"
for file in status.json summary_overnight.md; do
  if [[ -f $dest/$file ]]; then printf '\n%s\n' "$file"; cat "$dest/$file"; fi
done
exit "$vm_rc"
