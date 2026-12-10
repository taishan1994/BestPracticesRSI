#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --inside-container ]]; then
    gpu=$2
    original_pm=$(nvidia-smi -i "$gpu" --query-gpu=persistence_mode --format=csv,noheader,nounits)
    restore_pm=0
    restore_sm=0
    restore_mem=0
    restore() {
        if (( restore_mem )); then nvidia-smi -i "$gpu" --reset-memory-clocks || true; fi
        if (( restore_sm )); then nvidia-smi -i "$gpu" --reset-gpu-clocks || true; fi
        if (( restore_pm )); then nvidia-smi -i "$gpu" --persistence-mode=0 || true; fi
    }
    trap restore EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    if [[ "$original_pm" == Disabled ]]; then
        nvidia-smi -i "$gpu" --persistence-mode=1
        restore_pm=1
    fi
    nvidia-smi -i "$gpu" --lock-gpu-clocks=2430,2430
    restore_sm=1
    nvidia-smi -i "$gpu" --lock-memory-clocks=12481,12481
    restore_mem=1
    python /benchmark/compare_attention.py --baseline /baseline --candidate /candidate \
        --cases-dir /cases --device 0 --warmup 5 --clock-gpu-uuid "$gpu" \
        --require-sm-mhz 2422 --require-mem-mhz 12481 --csv /output/attention-compare.csv
    exit
fi

if (( $# != 4 )); then
    echo "Usage: bash $0 GPU_UUID BASELINE_SOURCE CANDIDATE_SOURCE NEW_OUTPUT_DIR" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
reference="$here/../2026-11-23"
gpu=$1
[[ "$gpu" == GPU-* ]] || { echo "Pass the physical GPU UUID" >&2; exit 2; }
baseline=$(realpath -- "$2")
candidate=$(realpath -- "$3")
python3 "$here/verify_acceptance.py" --baseline-source "$baseline" --candidate-source "$candidate" >/dev/null
image=${FA4_IMAGE:-local/fa4-sm120:1.0.0}
lock=${FA4_GPU_LOCK:-/tmp/attention-acceptance-$gpu.lock}
exec 9>"$lock"
flock -n 9
test "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" = "$gpu"
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
mkdir -- "$4"
output=$(realpath -- "$4")

docker run --rm --network none --cap-add SYS_ADMIN --gpus "device=$gpu" --shm-size 2g \
    -e "CUDA_VISIBLE_DEVICES=$gpu" -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$reference/cases:/cases:ro" -v "$baseline:/baseline:ro" -v "$candidate:/candidate:ro" \
    -v "$reference/reproduce/compare_attention.py:/benchmark/compare_attention.py:ro" \
    -v "$here/run_locked.sh:/benchmark/run_locked.sh:ro" -v "$output:/output" \
    --entrypoint bash "$image" /benchmark/run_locked.sh --inside-container "$gpu"
python3 "$here/verify_acceptance.py" --csv "$output/attention-compare.csv" >"$output/acceptance.json"
