#!/usr/bin/env bash
set -euo pipefail

root="$HOME/rsi-pro6000-kld"
scripts=$(cd -- "$(dirname -- "$0")" && pwd -P)
revision=abdcfe5932140a10da8cb27795000e34f6734425
fixture="$root/fixture-$revision"
gpu=GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c
image=sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57
cd "$root"
(cd "$fixture"; sha256sum --check "$root/fixture.sha256")
printf '%s\n' \
    '74b9386ba11a1dfd953ca316e637b19596b91e0400057d2179e12f3de6d52652  r184/cooperative_decode.so' \
    '2dfb1bcdcdf33553b4cbc57e99f076fd7934982eef84b370e3d375d623672f44  r223/cooperative_decode.so' \
    | sha256sum --check -

exec 9>gpu0.lock
flock -w 600 9
test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | xargs)" -le 50
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"

parents=(r184 r223 r223 r184 r184 r223 r223 r184 r184 r223)
for index in "${!parents[@]}"; do
    parent=${parents[index]}
    run="r$((239+index))"
    blocks=$(sed -n 's/^blocks_per_sm=//p' "$parent/runtime.txt")
    [[ $blocks =~ ^[1-4]$ ]]
    mkdir "$run" "$run/bench"
    cp "$parent"/bench/{solution,packed_gemv,cooperative_kda,cooperative_moe,kda_prefix,cooperative_decode}.py "$run/bench/"
    cp "$fixture"/{baseline,benchmark,check,reference,shapes}.py "$fixture/problem.yaml" "$run/bench/"
    python3 "$scripts/prepare_cache_control.py" "$run/bench/benchmark.py" "$run/bench/benchmark_l2.py"
    sha256sum "$parent/cooperative_decode.so" "$run/bench/benchmark.py" "$run/bench/benchmark_l2.py" > "$run/binary-sha256.txt"
    printf 'image=%s\ngpu=%s\nrevision=%s\nparent=%s\nblocks_per_sm=%s\nround=%s\ncache_control=l2-sweep-before-each-timed-window\n' \
        "$image" "$gpu" "$revision" "$parent" "$blocks" "$((index/2+1))" > "$run/runtime.txt"
    do_check=0
    if (( index < 2 )); then do_check=1; fi
    docker run --rm --pull never --network none --cpus 4 --gpus "device=$gpu" --ipc private \
        --mount "type=bind,src=$root/$run,dst=/out" \
        --mount "type=bind,src=$root/$parent/cooperative_decode.so,dst=/opt/kld.so,readonly" \
        --user "$(id -u):$(id -g)" --env HOME=/tmp --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
        --env KLD_FULL_LIBRARY=/opt/kld.so --env "KLD_BLOCKS_PER_SM=$blocks" --env "FINAL_CHECK=$do_check" \
        --entrypoint sh "$image" -c '
          set -eu
          cd /out/bench
          if [ "$FINAL_CHECK" = 1 ]; then python3 check.py > /out/check.log 2>&1; fi
          python3 benchmark_l2.py > /out/benchmark.log 2>&1
        '
    grep -qx 'RESULT: OK' "$run/benchmark.log"
    printf '%s %s ' "$run" "$parent"
    grep '^peak_fraction:' "$run/benchmark.log"
done
