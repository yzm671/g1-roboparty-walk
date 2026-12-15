#!/usr/bin/env bash
# V8. The third and fourth arguments identify the original V3 and selected V6-A runs.
set -euo pipefail
umask 077
mode=${1:?}
root=${2:?}
base=${3:?}
parent=${4:?}
assets=${5:?}
cpu=${6:?}
source "$root/env.sh"
py="$UV_PROJECT_ENVIRONMENT/bin/python"
export CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=1
checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
work="$root/outputs/g1_v8"
if [[ $mode == registered ]]; then
    dest=${7:?}
    uuid=${8:?}
    cd "$dest"
    exec > >(tee -a "$dest/run.log") 2>&1
    trap 'rc=$?; echo "$rc" > "$dest/exit_code"; if [[ -n "${sampler:-}" ]]; then kill "$sampler" 2>/dev/null || true; fi' EXIT
    "$py" -B - <<'PY'
from pathlib import Path
import hashlib
import json
for name, expected in json.loads(Path("preflight.json").read_text())["files"].items():
    assert hashlib.sha256((Path("code") / name).read_bytes()).hexdigest() == expected, name
PY
    [[ $(df --output=avail -B1 "$root" | tail -1) -gt 3221225472 ]]
    [[ $uuid == GPU-* && $uuid == "$(cat "$dest/gpu_uuid")" ]]
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
    util=$(nvidia-smi -i "$uuid" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    if (( free <= 40000 || util != 0 )); then
        echo "GPU availability changed while waiting for registration. Recheck device availability."
        exit 1
    fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
    nvidia-smi -i "$uuid" --query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu --format=csv -l 10 > "$dest/gpu.csv" &
    sampler=$!
    "$py" -B "$dest/code/v8_run.py" gpu "$root" "$base" "$parent" "$assets" "$dest"
    exit 0
fi
if [[ $mode == prepare ]]; then
    [[ $(cat "$cpu/exit") == 0 && $(cat "$assets/blind.exit") == 0 ]]
    dest=$(mktemp -d "$root/logs/g1_v8_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
    echo "Checking CPU reports and GPU launch arguments in $dest"
    mkdir "$dest/code"
    git -C "$checkout" archive HEAD | tar xf - -C "$dest/code"
    cd "$dest"
    "$py" -B "$dest/code/v8_run.py" prepare "$root" "$base" "$parent" "$assets" "$cpu" "$dest" "$checkout" | tee "$dest/checked_inputs.log"
    printf '%s\n' "$dest" > "$work/latest_run.tmp"
    mv "$work/latest_run.tmp" "$work/latest_run"
    exit 0
fi
[[ $mode == launch && -n ${TMUX:-} ]]
dest=${7:?}
cd "$dest"
[[ $dest == "$(cat "$work/latest_run")" && ! -e $dest/run.log ]]
exec 9> "$work/registration.lock"
flock -n 9 || { echo 'A V8 registration is active.'; exit 1; }
uuid=$(cat "$dest/gpu_uuid")
cat "$dest/gpu_uuid"
tail -1 "$dest/checked_inputs.log"
echo "G1 V8 crossover curriculum. A1550. One GPU. Smoke 128x16, probe 4096x12, formal 4096x25 to 1575. No automatic extension."
echo "Formal training requires a complete dev replay and a passing original walk at the probe."
echo "Run directory: $dest"
echo 'Enter your own key only at the hidden trainreg prompt. Check the details before confirming.'
unset CUDA_VISIBLE_DEVICES
cmd=(bash "$dest/code/run_v8.sh" registered "$root" "$base" "$parent" "$assets" "$cpu" "$dest" "$uuid")
trainreg --metadata "$dest/task_metadata.json" run -- "${cmd[@]}"
[[ $(cat "$dest/exit_code") == 0 ]]
export CUDA_VISIBLE_DEVICES=""
trap 'echo $? > "$dest/final_status"' EXIT
if [[ -s "$dest/paused.json" ]]; then
    echo 'Paused at the development checkpoint. Inspect paused.json before any further work.'
    cat "$dest/paused.json"
    exit 0
fi
echo 'GPU pipeline finished. Starting CPU evaluation.'
nice -n 10 "$py" -B "$dest/code/v8_run.py" final "$root" "$base" "$parent" "$assets" "$dest" 2>&1 | tee "$dest/final.log"
