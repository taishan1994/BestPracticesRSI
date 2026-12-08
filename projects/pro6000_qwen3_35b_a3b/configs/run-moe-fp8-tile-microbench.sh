#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 0 || ( $# == 1 && "$1" == --persistent ) ]]
mode=tile
if [[ $# == 1 ]]; then
  mode=persistent
fi
control=qwen4-pro6000-gpu0
trace="$PWD/runs/mean-sla-moe-triton-profile-20261207T225933Z-JallrE"
out=$(mktemp -d "$PWD/runs/moe-fp8-$mode-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Triton FP8 MoE $mode evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 10800 9
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
image=$(docker inspect --format '{{.Config.Image}}' "$control")
[[ "$image" =~ @sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286$ ]]
base=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe
name='E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128,128].json'
grep -Fq "Using configuration from $base/configs/$name for MoE layer." "$trace/server.log"
docker cp "$control:$base/fused_moe.py" "$out/fused_moe.py"
docker cp "$control:$base/configs/$name" "$out/tuned.json"
printf '%s  %s\n' 42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b "$out/fused_moe.py" |
  sha256sum -c -
printf '%s  %s\n' 2e50377b5472825ba41d4c3470e83f0970aae26ec41d90bbc315875c21869530 "$out/tuned.json" |
  sha256sum -c -
cp "$0" "$out/runner.sh"
cp benchmarks/moe-fp8-tile-microbench.py "$out/client.py"
sha256sum "$out/"{runner.sh,client.py,fused_moe.py,tuned.json} >"$out/sources.sha256"
command=(/evidence/client.py /evidence/tuned.json /evidence/result.json.next)
if [[ "$mode" == persistent ]]; then
  cp benchmarks/moe-persistent-launch.py "$out/persistent.py"
  sha256sum "$out/persistent.py" >>"$out/sources.sha256"
  command=(/evidence/persistent.py "${command[@]}")
fi

restore() {
  local result=$?
  trap - EXIT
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
docker run --rm --pull=never --network none --gpus '"device=0"' --entrypoint python3 -v "$out:/evidence" "$image" "${command[@]}" >"$out/bench.log" 2>&1
python3 -m json.tool "$out/result.json.next" >/dev/null
mv "$out/result.json.next" "$out/result.json"
echo "Triton FP8 MoE tile result: $out/result.json"
