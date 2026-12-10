#!/usr/bin/env bash
# Run only on the scoped laboratory host. No production containers are touched.
set -euo pipefail
root="$HOME/rsi-pro6000-kld"
revision=abdcfe5932140a10da8cb27795000e34f6734425
image=sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
gpu=GPU-7149f118-fb9f-974f-b47b-bb6840ce6660
round=$1
fixture="$root/fixture-$revision"
if [[ $round == r0 ]]; then
  bench="$fixture"
  output="$root/r0"
  args=(-I /bench/benchmark.py --child baseline /out/baseline.json /bench)
elif [[ $round == r1 || $round == r2 || $round == r3 ]]; then
  bench="$root/$round/bench"
  output="$root/$round/evidence"
else
  exit 2
fi

mkdir -p "$output"
exec 9>"$root/gpu3.lock"
flock -w 600 9
memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ $memory =~ ^[0-9]+$ && $memory -le 50 ]]
run() {
  docker run --rm --network none --gpus "device=$gpu" --shm-size 512m --cpus 4 --ipc private \
    --mount "type=bind,src=$bench,dst=/bench,readonly" \
    --mount "type=bind,src=$output,dst=/out" --user "$(id -u):$(id -g)" \
    --env HOME=/tmp --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
    --env PYTHONUNBUFFERED=1 --env PYTHONPATH=/bench \
    --workdir /out --entrypoint python3 "$image" "$@"
}
if [[ $round == r0 ]]; then
  run "${args[@]}" > "$output/baseline-omp4.log" 2>&1
  cat "$output/baseline.json"
elif [[ ${2:-} == diagnostic ]]; then
  run /bench/benchmark.py > "$output/diagnostic-benchmark.log" 2>&1
  cat "$output/diagnostic-benchmark.log"
elif [[ $round == r2 && ${2:-} == screen ]]; then
  run /bench/screen_indexed_moe.py > "$output/screen.json" 2> "$output/screen.log"
  cat "$output/screen.json"
else
  # check.py discovers the harness and candidate relative to its current directory.
  run -c 'import shutil, os, pathlib, runpy, sys; p=pathlib.Path("/tmp/kld-check"); shutil.copytree("/bench",p); os.chdir(p); sys.path.insert(0,str(p)); runpy.run_path(str(p/"check.py"),run_name="__main__")' \
    > "$output/check.log" 2>&1
  run /bench/benchmark.py > "$output/benchmark.log" 2>&1
  cat "$output/check.log" "$output/benchmark.log"
fi
