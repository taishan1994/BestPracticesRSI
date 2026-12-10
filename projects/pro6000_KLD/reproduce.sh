#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^r(184|223)$ || ! $2 =~ ^GPU-[[:xdigit:]-]+$ || ! ${3:-original} =~ ^(original|l2)$ ]]; then
    printf 'Usage: %s {r184|r223} GPU-UUID [original|l2]\n' "$0" >&2
    exit 2
fi

project=$(cd -- "$(dirname -- "$0")" && pwd -P)
variant="$project/runs/$1"
gpu=$2
protocol=${3:-original}
image=${KLD_IMAGE:-sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57}
revision=abdcfe5932140a10da8cb27795000e34f6734425
upstream="https://raw.githubusercontent.com/Infatoshi/kernelbench.com/$revision/benchmarks/mega/problems/02_kimi_linear_decode"
output=$(mktemp -d "$PWD/kld-$1-$protocol.XXXXXX")
mkdir "$output/fixture" "$output/bench"
printf 'Evidence directory: %s\n' "$output"

while read -r digest file; do
    if [[ -n ${KLD_FIXTURE_DIR:-} ]]; then
        cp "${KLD_FIXTURE_DIR%/}/$file" "$output/fixture/$file"
    else
        curl --fail --silent --show-error --location "$upstream/$file" --output "$output/fixture/$file"
    fi
done < "$project/fixture.sha256"
(cd "$output/fixture" && sha256sum --check "$project/fixture.sha256")

cp "$output"/fixture/{baseline,benchmark,check,reference,shapes}.py "$output/fixture/problem.yaml" "$output/bench/"
cp "$variant"/bench/*.py "$output/bench/"
python3 "$variant/build_candidate.py" --full-decode "$output/fixture" "$output/bench/solution.py"
ln -s "$variant/source" "$output/source"
(cd "$output" && sha256sum --check "$variant/source-sha256.txt")
if [[ ${KLD_PREPARE_ONLY:-0} == 1 ]]; then
    exit 0
fi

flags=$(<"$variant/compile-flags.txt")
blocks=$(sed -n 's/^blocks_per_sm=//p' "$variant/runtime.txt")
scorer=benchmark.py
if [[ $protocol == l2 ]]; then
    python3 "$project/runs/final-validation/prepare_cache_control.py" "$output/bench/benchmark.py" "$output/bench/benchmark_l2.py"
    scorer=benchmark_l2.py
fi
printf 'candidate=%s\nimage=%s\ngpu=%s\nrevision=%s\nprotocol=%s\nblocks_per_sm=%s\n' \
    "$1" "$image" "$gpu" "$revision" "$protocol" "$blocks" > "$output/runtime.txt"

test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | xargs)" -le 50
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
docker run --rm --pull never --network none --cpus 4 --gpus "device=$gpu" --ipc private \
    --mount "type=bind,src=$output,dst=/out" \
    --mount "type=bind,src=$variant/source,dst=/src,readonly" \
    --user "$(id -u):$(id -g)" --env HOME=/tmp \
    --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
    --env "KLD_BLOCKS_PER_SM=$blocks" --env "KLD_COMPILE_FLAGS=$flags" \
    --env KLD_FULL_LIBRARY=/out/cooperative_decode.so --env "KLD_SCORER=$scorer" \
    --entrypoint bash "$image" -c '
        set -euo pipefail
        read -r -a flags <<< "$KLD_COMPILE_FLAGS"
        nvcc -O3 "${flags[@]}" -arch=sm_120 --shared -Xcompiler=-fPIC \
            /src/cooperative_decode.cu -o /out/cooperative_decode.so > /out/compile.log 2>&1
        sha256sum /out/cooperative_decode.so > /out/binary-sha256.txt
        cd /out/bench
        python3 check.py > /out/check.log 2>&1
        python3 "$KLD_SCORER" > /out/benchmark.log 2>&1
    '
grep -x 'PASS' "$output/check.log"
grep -x 'RESULT: OK' "$output/benchmark.log"
tail -n 5 "$output/benchmark.log"
