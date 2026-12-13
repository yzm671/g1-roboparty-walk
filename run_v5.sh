#!/usr/bin/env bash
# V5 training. Pass the matched V4 run as argument 6 to prepare.
set -euo pipefail
umask 077
mode=${1:?}
root=${2:?}
parent=${3:?}
assets=${4:?}
cpu=${5:?}
source "$root/env.sh"
py="$UV_PROJECT_ENVIRONMENT/bin/python"
export CUDA_VISIBLE_DEVICES="" LP_NUM_THREADS=1
checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
work="$root/outputs/g1_multi_v5"
if [[ $mode == registered ]]; then
    dest=${6:?}
    uuid=${7:?}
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
    [[ $uuid == GPU-* && $uuid == "$(cat "$dest/gpu_uuid")" ]]
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 20000 )); then
        echo "GPU memory changed while waiting for registration. Recheck device availability."
        exit 1
    fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
    nvidia-smi -i "$uuid" --query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu --format=csv -l 10 > "$dest/gpu.csv" &
    sampler=$!
    "$py" -B "$dest/code/v5_run.py" gpu "$root" "$parent" "$assets" "$dest"
    exit 0
fi
if [[ $mode == prepare ]]; then
    control=${6:?}
    [[ $(cat "$cpu/exit") == 0 && $(cat "$assets/blind.exit") == 0 ]]
    dest=$(mktemp -d "$root/logs/g1_multi_v5_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
    echo "Checking CPU reports and GPU launch arguments in $dest"
    mkdir "$dest/code"
    git -C "$checkout" archive HEAD | tar xf - -C "$dest/code"
    cd "$dest"
    "$py" -B "$dest/code/v5_run.py" validate "$root" "$parent" "$assets" "$dest" | tee "$dest/checked_args.log"
    "$py" -B "$dest/code/v4_preflight.py" "$root" "$parent" "$assets" "$cpu" "$dest" "$checkout" --control "$control" | tee "$dest/checked_inputs.log"
    printf '%s\n' "$dest" > "$work/latest_run.tmp"
    mv "$work/latest_run.tmp" "$work/latest_run"
    exit 0
fi
[[ $mode == launch && -n ${TMUX:-} ]]
dest=${6:?}
cd "$dest"
[[ $dest == "$(cat "$work/latest_run")" && ! -e $dest/run.log ]]
exec 9> "$work/registration.lock"
flock -n 9 || { echo 'A V5 registration is active.'; exit 1; }
uuid=$(cat "$dest/gpu_uuid")
cat "$dest/checked_args.log"
tail -1 "$dest/checked_inputs.log"
echo "G1 V5 from 1300, one GPU, 4096 environments, up to 200 updates, reviews every 50."
echo "Run directory: $dest"
echo 'Enter your own key only at the hidden trainreg prompt. Check the details before confirming.'
unset CUDA_VISIBLE_DEVICES
cmd=(bash "$dest/code/run_v5.sh" registered "$root" "$parent" "$assets" "$cpu" "$dest" "$uuid")
trainreg --metadata "$dest/task_metadata.json" run -- "${cmd[@]}"
[[ $(cat "$dest/exit_code") == 0 ]]
export CUDA_VISIBLE_DEVICES=""
trap 'echo $? > "$dest/final_status"' EXIT
echo 'GPU pipeline finished. Starting CPU evaluation.'
nice -n 10 "$py" -B "$dest/code/v5_final.py" "$root" "$parent" "$assets" "$dest" 2>&1 | tee "$dest/final.log"
