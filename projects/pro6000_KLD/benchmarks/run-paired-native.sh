#!/usr/bin/env bash
# Interleave frozen, already graded runs on the allocated GPU 0.
set -euo pipefail

root="$HOME/rsi-pro6000-kld"
comparators=$(cd -- "$(dirname -- "$0")" && pwd -P)
gpu=GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c
image=sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57
blocks=${KLD_PAIR_BLOCKS:-2}
exact=${KLD_PAIR_EXACT:-0}
if (( $# < 3 )) || [[ ! $1 =~ ^[a-zA-Z0-9_-]+$ || ! $blocks =~ ^[1-4]$ || ! $exact =~ ^[01]$ ]]; then
    printf 'Usage: %s OUTPUT PARENT CANDIDATE [CANDIDATE...]\n' "$0" >&2
    exit 2
fi
out=$1
shift

cd "$root"
first=$1
mounts=(--mount "type=bind,src=$comparators/compare_prefix.py,dst=/compare_prefix.py,readonly")
paths=()
binaries=()
for run in "$@"; do
    [[ $run =~ ^[a-zA-Z0-9_-]+$ ]]
    grep -qx PASS "$run/check.log"
    grep -qx 'RESULT: OK' "$run/benchmark.log"
    grep -qx "gpu=$gpu" "$run/runtime.txt"
    mounts+=(--mount "type=bind,src=$root/$run,dst=/$run,readonly")
    paths+=("/$run")
    binaries+=("$run/cooperative_decode.so")
done
options=()
balanced=${KLD_PAIR_BALANCED_SAMPLES:-}
shared_storage=${KLD_PAIR_SHARED_STORAGE:-0}
candidate_blocks=${KLD_PAIR_CANDIDATE_BLOCKS:-}
[[ $shared_storage =~ ^[01]$ ]]
if [[ -n $candidate_blocks ]]; then
    [[ $candidate_blocks =~ ^[1-4]$ && -n $balanced ]]
    options+=(--candidate-blocks-per-sm "$candidate_blocks")
fi
if [[ -n $balanced ]]; then
    [[ $balanced =~ ^[1-9][0-9]*$ && $# == 2 ]]
    options+=(--balanced-samples "$balanced")
fi
if [[ $shared_storage == 1 ]]; then options+=(--shared-decode-storage); fi
if [[ $exact == 1 ]]; then
    options+=(--exact-native)
    IFS=, read -r -a extra_contexts <<< "${KLD_PAIR_EXACT_CONTEXTS:-}"
    for context in "${extra_contexts[@]}"; do
        [[ $context =~ ^[1-9][0-9]*$ ]]
        options+=(--exact-context "$context")
    done
fi

exec 9>gpu0.lock
flock -w 600 9
test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | xargs)" -le 50
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
mkdir "$out"
sha256sum "${binaries[@]}" > "$out/binary-sha256.txt"
printf 'image=%s\ngpu=%s\nblocks_per_sm=%s\nexact_native=%s\nextra_contexts=%s\nbalanced_samples=%s\nshared_storage=%s\ncandidate_blocks_per_sm=%s\n' \
    "$image" "$gpu" "$blocks" "$exact" "${KLD_PAIR_EXACT_CONTEXTS:-}" "$balanced" "$shared_storage" "$candidate_blocks" > "$out/runtime.txt"
docker run --rm --pull never --network none --cpus 4 --gpus "device=$gpu" \
    -e OMP_NUM_THREADS=4 -e "KLD_BLOCKS_PER_SM=$blocks" -e "PYTHONPATH=/$first/bench" -w "/$first/bench" \
    "${mounts[@]}" --entrypoint python3 "$image" \
    /compare_prefix.py --native "${paths[@]}" "${options[@]}" > "$out/paired.json" 2> "$out/stderr.log"
