#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/rsi-pro6000-kld"
gpu=GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c
image=sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57
exec 9>gpu0.lock
flock -n 9
root=$(mktemp -d final-validation/process-boost.XXXXXX)
printf '%s\n' "$root"
monitor=
trap 'if [ -n "$monitor" ]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi' EXIT
i=0
for mode in default 1 0 0 1 default; do
    i=$((i+1))
    test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | xargs)" -le 50
    test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
    env_args=()
    if [ "$mode" != default ]; then env_args=(--env "CUDA_AUTO_BOOST=$mode"); fi
    run="$root/$i-$mode"
    mkdir "$run"
    nvidia-smi -i "$gpu" --query-gpu=timestamp,pstate,utilization.gpu,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.sw_power_cap --format=csv,nounits --loop-ms=100 > "$run/telemetry.csv" 9>&- &
    monitor=$!
    docker run --rm -i --pull never --network none --cpus 4 --gpus "device=$gpu" --ipc private \
        --user "$(id -u):$(id -g)" --env HOME=/tmp --env OMP_NUM_THREADS=4 \
        --env "CUDA_VISIBLE_DEVICES=$gpu" "${env_args[@]}" --entrypoint python3 "$image" - \
        > "$run/workload.log" 2>&1 <<'PY'
import os
import time
import torch
assert torch.cuda.device_count() == 1
matrix = torch.randn((256, 256), device='cuda', dtype=torch.bfloat16)
out = torch.empty_like(matrix)
torch.mm(matrix, matrix, out=out)
torch.cuda.synchronize()
print(os.environ.get('CUDA_AUTO_BOOST', 'default'), 'start_ns', time.time_ns(), flush=True)
end = time.monotonic() + 3
while time.monotonic() < end:
    for _ in range(128):
        torch.mm(matrix, matrix, out=out)
    torch.cuda.synchronize()
print(os.environ.get('CUDA_AUTO_BOOST', 'default'), 'end_ns', time.time_ns(), flush=True)
PY
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    monitor=
    echo "$i $mode"
    awk -F, 'NR>1 && $3+0>=20 { count[$4]++; if ($8 ~ / Not Active/) pwr++ } END { for (f in count) print f, count[f]; print "without_power_cap",pwr }' "$run/telemetry.csv"
done