#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 2 && "$1" =~ ^mean-sla-bt16k-verification-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
reference="$PWD/runs/$1"
anchor="$reference/seed-1003/candidate"
candidate_type=$2
depth=3
case "$candidate_type" in
  bt24k) budget=24576; mode=anchor ;;
  prefill-graph|prefill-chunk4k|prefill-autotune|moe-triton|gdn-triton) budget=16384; mode=$candidate_type ;;
  mtp4) budget=16384; mode=anchor; depth=4 ;;
  *) echo "Unsupported candidate type" >&2; exit 2 ;;
esac
control=qwen4-pro6000-gpu0
candidate="qwen4-pro6000-gpu0-$candidate_type"
out=$(mktemp -d "$PWD/runs/mean-sla-$candidate_type-screen-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'Anchor screening evidence: %s\n' "$out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
head -4 "$reference/runner.sha256" | sha256sum -c -
test -s "$anchor/points/pair-points.json"
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
test "$(docker inspect --format '{{.State.Running}}' qwen4-pro6000-gpu0-bt16k)" = false
if docker inspect "$candidate" >/dev/null 2>&1; then
  echo "Anchor candidate already exists" >&2
  exit 1
fi
QWEN_IMAGE=$(docker inspect --format '{{.Config.Image}}' qwen4-pro6000-gpu0-bt16k)
export QWEN_IMAGE
grep '  configs/serve-qwen4-gpu0.sh$' runs/deployment-20261207T100037Z-kk1OIe/protocol.sha256 | sha256sum -c -
python3 - "$out" "$candidate" "$budget" "$mode" "$depth" <<'PY'
import json
import re
import shlex
import sys
from pathlib import Path

root, name, budget, mode, depth = sys.argv[1:]
root = Path(root)
args = ["--max-num-batched-tokens", budget]
if mode == "prefill-graph":
    server_log = Path("runs/mean-sla-bt16k-frontier-20261207T174321Z-fSeDnH/server.log")
    values = re.findall(r"'prefill_cudagraph_capture_token_sizes': (\[[^\]]*\])",
                        server_log.read_text(errors="replace"))
    sizes = json.loads(values[-1])
    if max(sizes) != 512:
        raise SystemExit("The measured 16,384 control has unexpected prefill graph sizes")
    graph = {"prefill_cudagraph_capture_token_sizes": sizes + [1024, 2048, 4096, 8192]}
    args.extend(("--compilation-config", json.dumps(graph, separators=(",", ":"))))
elif mode == "prefill-chunk4k":
    args.extend(("--long-prefill-token-threshold", "4096"))
elif mode == "moe-triton":
    args.extend(("--moe-backend", "triton"))
(root / "candidate-arguments.json").write_text(json.dumps(args, indent=2) + "\n")
text = Path("configs/serve-qwen4-gpu0.sh").read_text()
text = text.replace("NAME=qwen4-pro6000-gpu0\n", f"NAME={name}\n")
text = text.replace("--max-model-len auto ", f"--max-model-len auto {shlex.join(args)} ")
if mode == "prefill-autotune":
    if text.count("--disable-flashinfer-autotune ") != 1:
        raise SystemExit("Expected the launcher to disable FlashInfer autotuning")
    text = text.replace("--disable-flashinfer-autotune ", "", 1)
if mode == "gdn-triton":
    text = text.replace("-e VLLM_USE_RUST_FRONTEND=1 ",
                        "-e VLLM_USE_RUST_FRONTEND=1 -e VLLM_GDN_DECODE_KERNEL=triton ")
if depth == "4":
    text = text.replace('"num_speculative_tokens":3', '"num_speculative_tokens":4', 1)
(root / "serve.sh").write_text(text)
PY
grep -Fx "NAME=$candidate" "$out/serve.sh"
grep -Fq -- "--max-num-batched-tokens $budget" "$out/serve.sh"

restore() {
  local result=$?
  trap - EXIT
  if [[ -s "$out/container-id" ]]; then
    if [[ "$(docker inspect --format '{{.State.Running}}' "$candidate")" == true ]]; then
      docker stop --timeout 30 "$candidate" >>"$out/restore.log" 2>&1 || result=1
    fi
    docker logs --timestamps "$candidate" >"$out/server.log" 2>&1 || true
  fi
  if [[ "$(docker inspect --format '{{.State.Running}}' "$control")" != true ]]; then
    docker start "$control" >>"$out/restore.log" 2>&1 || result=1
  fi
  exit "$result"
}
trap restore EXIT
docker stop --timeout 30 "$control" >"$out/control-stop.log"
deadline=$((SECONDS+90))
until [[ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')" -ge 90000 ]]; do
  (( SECONDS < deadline )) || { echo "GPU 0 did not return to idle memory" >&2; exit 1; }
  sleep 3
done
bash "$out/serve.sh" >"$out/container-id"
docker inspect "$candidate" >"$out/candidate-container.json"
python3 - "$anchor/container.json" "$out/candidate-container.json" "$out/candidate-arguments.json" "$depth" "$mode" <<'PY'
import json
import sys
from pathlib import Path

old, new = [json.loads(Path(path).read_text())[0] for path in sys.argv[1:3]]
args = json.loads(Path(sys.argv[3]).read_text())
expected = list(old["Config"]["Cmd"])
position = expected.index("--max-num-batched-tokens") + 1
if expected[position] != "16384":
    raise SystemExit("Expected measured 16,384 token control")
expected[position - 1:position + 1] = args
command = list(new["Config"]["Cmd"])
if sys.argv[5] == "prefill-autotune":
    expected.remove("--disable-flashinfer-autotune")
if sys.argv[4] == "4":
    offset = expected.index("--speculative-config") + 1
    spec = json.loads(expected[offset])
    if spec["num_speculative_tokens"] != 3:
        raise SystemExit("Expected MTP3 control")
    spec["num_speculative_tokens"] = 4
    expected[offset] = json.dumps(spec, separators=(",", ":"))
    command[offset] = json.dumps(json.loads(command[offset]), separators=(",", ":"))
if expected != command or any(old[k] != new[k] for k in ("Image", "Mounts")):
    raise SystemExit("The candidate serving arguments do not match the proposed change")
expected_env = list(old["Config"]["Env"])
if sys.argv[5] == "gdn-triton":
    if any(item.startswith("VLLM_GDN_DECODE_KERNEL=") for item in expected_env):
        raise SystemExit("Expected the reference GDN environment to use the built-in default")
    expected_env.append("VLLM_GDN_DECODE_KERNEL=triton")
if sorted(expected_env) != sorted(new["Config"]["Env"]) or old["Config"]["Entrypoint"] != new["Config"]["Entrypoint"]:
    raise SystemExit("Runtime environment changed")
if old["HostConfig"]["DeviceRequests"] != new["HostConfig"]["DeviceRequests"]:
    raise SystemExit("GPU assignment changed")
PY
if [[ "$depth" == 4 ]]; then
  label=mtp4
else
  label="mtp3-$candidate_type"
fi
MEAN_SLA_MTP_DEPTH="$depth" MEAN_SLA_BATCH_TOKENS="$budget" MEAN_SLA_BATCH_MODE="$mode" MEAN_SLA_INHERIT_LOCK=1 \
  bash configs/run-mean-sla-frontier.sh 2>&1 | tee "$out/candidate.log"
run=$(sed -n "s/^Mean SLA $label evidence: //p" "$out/candidate.log")
[[ "$run" == "$PWD"/runs/mean-sla-"$label"-* ]]
python3 - "$anchor" "$run" "$out/comparison.json" <<'PY'
import json
import runpy
import sys
from pathlib import Path

control, candidate, output = map(Path, sys.argv[1:])
folders = [control / "points", candidate / "frontier"]
inputs = [json.loads((folder / "pair-points.json").read_text()) for folder in folders]
if any(run["seed"] != 1003 for run in inputs):
    raise SystemExit("The screening requests do not share seed 1003")
metrics = runpy.run_path("benchmarks/compare-mean-sla-frontiers.py")
rows = []
for length, concurrency in ((1, 8), (1024, 47)):
    throughput, latency, limit = metrics["SCENARIOS"][length]
    a, b = [run["scenarios"][str(length)] for run in inputs]
    for folder, row in zip(folders, (a, b)):
        metrics["validate_point"](folder / f"o{length}-c{concurrency}.json",
                                  row, length, latency, limit)
    rows.append({"output_tokens": length, "control": a, "candidate": b,
                 "throughput_change_pct": 100 * (b[throughput] / a[throughput] - 1)})
output.write_text(json.dumps({"seed": 1003, "scenarios": rows}, indent=2) + "\n")
print(f"Anchor comparison: {output}")
PY
