#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
baseline=qwen4-pro6000-gpu0
service=$baseline
cells=(1 16 64 256)
reference=
run_label=pr72211-random-8k
if [[ $# == 2 && $1 == --tuned-c64 ]]; then
  reference=$(realpath -e -- "$2")
  [[ "$reference" == "$PWD"/runs/pr72211-random-8k-* ]]
  service=qwen4-pro6000-gpu0-moe-triton
  cells=(64)
  run_label=pr72211-tuned-c64
elif [[ $# != 0 ]]; then
  echo "Usage: $0 [--tuned-c64 OFFICIAL_RESULT_DIR]" >&2
  exit 2
fi
model="$PWD/models/Qwen4-35B-A3B-FP8"
deps="$PWD/benchmarks/speed-bench/client-deps"
base=http://127.0.0.1:18000
out=$(mktemp -d "$PWD/runs/$run_label-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "vLLM PR 72211 random 8k evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test -s reports/qwen4-fp8-source-identity.json
test "$(docker inspect --format '{{.State.Running}}' "$baseline")" = true
if [[ -n "$reference" ]]; then
  test -s "$reference/summary.json"
  test "$(docker inspect --format '{{.State.Running}}' "$service")" = false
fi
image=$(docker inspect --format '{{.Config.Image}}' "$service")
[[ "$image" =~ @sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286$ ]]
docker inspect "$service" >"$out/container.json"
python3 - "$out/container.json" "$reference" <<'PY'
import json
import sys
from pathlib import Path

container, = json.loads(Path(sys.argv[1]).read_text())
command = list(container["Config"]["Cmd"])
if sys.argv[2]:
    ref, = json.loads((Path(sys.argv[2]) / "container.json").read_text())
    for flag, value in (("--moe-backend", "triton"), ("--max-num-batched-tokens", "16384")):
        i = command.index(flag)
        if command[i + 1] != value:
            raise SystemExit(f"Unexpected candidate value for {flag}")
        del command[i:i + 2]
    if (command != ref["Config"]["Cmd"]
            or any(container[k] != ref[k] for k in ("Image", "Mounts"))
            or container["Config"]["Entrypoint"] != ref["Config"]["Entrypoint"]
            or sorted(container["Config"]["Env"]) != sorted(ref["Config"]["Env"])):
        raise SystemExit("Candidate differs from the measured official reference beyond planned changes")
for name,value in (
    ("--tensor-parallel-size", "1"), ("--max-model-len","auto"),
    ("--kv-cache-dtype","nvfp4"), ("--attention-config.indexer_kv_dtype","fp8"),
):
    if command[command.index(name)+1] != value:
        raise SystemExit(f"Unexpected value for {name}")
spec = json.loads(command[command.index("--speculative-config")+1])
if spec != {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":True}:
    raise SystemExit("Expected official MTP3")
if not {"--enable-prefix-caching", "--disable-flashinfer-autotune"} <= set(command):
    raise SystemExit("Expected the official prefix cache and autotune settings")
if {"--moe-backend","--max-num-batched-tokens"} & set(command):
    raise SystemExit("Expected the default batch budget and MoE backend")
if container["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]:
    raise SystemExit("Expected GPU 0 only")
PY
cp "$0" "$out/runner.sh"
sha256sum "$out/runner.sh" reports/qwen4-fp8-source-identity.json >"$out/sources.sha256"
if [[ -n "$reference" ]]; then
  sha256sum "$reference/summary.json" "$reference/c64/result.json" >>"$out/sources.sha256"
fi
nvidia-smi -i 0 --query-gpu=name,driver_version,power.limit --format=csv,noheader >"$out/gpu0.csv"

await_ready() {
  local deadline=$((SECONDS+2400))
  until curl -fsS --max-time 5 "$base/v1/models" >/dev/null 2>&1; do
    test "$(docker inspect --format '{{.State.Running}}' "$service")" = true
    (( SECONDS < deadline )) || { echo "Official benchmark server failed readiness" >&2; exit 1; }
    sleep 10
  done
}

restore() {
  local result=$?
  trap - EXIT
  if [[ "$service" != "$baseline" && "$(docker inspect --format '{{.State.Running}}' "$service")" == true ]]; then
    docker stop --timeout 30 "$service" >>"$out/restore.log" 2>&1 || result=1
  fi
  if [[ "$(docker inspect --format '{{.State.Running}}' "$baseline")" != true ]]; then
    docker start "$baseline" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}

trap restore EXIT
for concurrency in "${cells[@]}"; do
  folder="$out/c$concurrency"
  mkdir "$folder"
  prompts=$((4*concurrency > 32 ? 4*concurrency : 32))
  warmups=$((concurrency < 8 ? concurrency : 8))
  docker stop --timeout 30 "$baseline" >"$folder/restart.log"
  deadline=$((SECONDS+90))
  until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
    (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
    sleep 3
  done
  docker start "$service" >>"$folder/restart.log"
  await_ready
  args=(bench serve --backend openai --base-url "$base" --endpoint /v1/completions
        --model /model --tokenizer /model --dataset-name random
        --random-input-len 8192 --random-output-len 1024 --random-range-ratio 0 --ignore-eos
        --num-prompts "$prompts" --max-concurrency "$concurrency" --num-warmups "$warmups"
        --seed 0 --trust-remote-code --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
        --save-result --save-detailed --result-dir /results --result-filename result.json)
  printf '%q ' vllm "${args[@]}" >"$folder/client-command.txt"
  printf '\n' >>"$folder/client-command.txt"
  if [[ -n "$reference" ]]; then
    cmp "$reference/c64/client-command.txt" "$folder/client-command.txt"
  fi
  curl -fsS --max-time 5 "$base/metrics" >"$folder/before.prom"
  docker run --rm --pull=never --network host -v "$model:/model:ro" -e PYTHONPATH=/bench-deps -v "$deps:/bench-deps:ro" -v "$folder:/results" --entrypoint vllm "$image" "${args[@]}" 2>&1 | tee "$folder/bench.log"
  curl -fsS --max-time 5 "$base/metrics" >"$folder/after.prom"
done

python3 - "$out" "$reference" "${cells[@]}" <<'PY'
import json
import math
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
prefix_hits = re.compile(r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})? ([0-9.eE+-]+)$", re.M)
results = []
for c in map(int, sys.argv[3:]):
    folder = root / f"c{c}"
    sample = json.loads((folder / "result.json").read_text())
    n = max(32, 4*c)
    expected = {"max_concurrency": c, "num_prompts": n, "completed": n, "failed": 0}
    if any(sample[key] != value for key,value in expected.items()) or any(sample["errors"]):
        raise SystemExit(f"Unexpected completion counts at C{c}")
    for name, length in (("input",8192),("output",1024)):
        if (sample[f"{name}_lens"] != [length]*n or sample[f"total_{name}_tokens"] != n*length):
            raise SystemExit(f"Unexpected {name} lengths at C{c}")
    if not math.isclose(sample["output_throughput"], n*1024/sample["duration"]):
        raise SystemExit(f"Output throughput did not match duration at C{c}")
    counts = []
    for stage in ("before","after"):
        matches = prefix_hits.findall((folder / f"{stage}.prom").read_text())
        if not matches:
            raise SystemExit("Expected server prefix-cache counters")
        counts.append(sum(int(float(x)) for x in matches))
    results.append({"concurrency":c,"requests":n,"output_tok_s":sample["output_throughput"],
                    "mean_ttft_ms":sample["mean_ttft_ms"],"mean_tpot_ms":sample["mean_tpot_ms"],
                    "prefix_hit_delta_including_warmups":counts[1]-counts[0]})
    print(json.dumps(results[-1]),flush=True)
(root / "summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
if sys.argv[2]:
    reference = Path(sys.argv[2])
    control, = (row for row in json.loads((reference / "summary.json").read_text()) if row["concurrency"] == 64)
    tuned, = results
    if (control["requests"] != tuned["requests"]
            or any(row["prefix_hit_delta_including_warmups"] != 0 for row in (control, tuned))):
        raise SystemExit("The comparison requires matched request counts and zero added prefix hits")
    pair = {"reference": reference.name, "control": control, "tuned": tuned,
            "output_throughput_change_pct": (tuned["output_tok_s"]/control["output_tok_s"]-1)*100}
    (root / "comparison.json").write_text(json.dumps(pair,indent=2,allow_nan=False)+"\n")
PY
echo "vLLM PR 72211 random 8k summary: $out/summary.json"
