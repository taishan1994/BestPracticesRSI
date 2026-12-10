#!/usr/bin/env bash
set -euo pipefail

root="$HOME/rsi-pro6000-kld"
gpu=GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c
image=sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57
out="$root/${1:-r173}"
role_a=${2:-r161}
role_b=${3:-r172}

cd "$root"
exec 9>gpu0.lock
flock -w 600 9
for run in "$role_a" "$role_b"; do
    grep -qx PASS "$run/check.log"
    grep -qx 'RESULT: OK' "$run/benchmark.log"
    grep -qx "gpu=$gpu" "$run/runtime.txt"
done
test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | xargs)" -le 50
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"

mkdir "$out"
sha256sum "$role_a/cooperative_decode.so" "$role_b/cooperative_decode.so" > "$out/binary-sha256.txt"
docker run --rm --pull never --network none --cpus 4 --gpus "device=$gpu" \
    -e OMP_NUM_THREADS=4 -e KLD_BLOCKS_PER_SM=2 -e PYTHONPATH=/r161/bench -w /r161/bench \
    --mount "type=bind,src=$root/source-r172/compare_prefix.py,dst=/compare_prefix.py,readonly" \
    --mount "type=bind,src=$root/r161,dst=/r161,readonly" \
    --mount "type=bind,src=$root/r172,dst=/r172,readonly" \
    --entrypoint python3 "$image" /compare_prefix.py --native "/$role_a" "/$role_b" --exact-native \
    > "$out/paired.json" 2> "$out/stderr.log"
