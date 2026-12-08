#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -le 1 ]]
variant=${1:-warps8}
case "$variant" in
  warps8|residual-evict-first) ;;
  *) printf 'Unknown HC combine variant: %s\n' "$variant" >&2; exit 2 ;;
esac
control=qwen4-pro6000-gpu0
source=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/hc.py
out=$(mktemp -d "$PWD/runs/hc-combine-$variant-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "HC combine operator evidence: $out"

exec 9>runs/gpu0-baseline.lock
flock -w 7200 9
test "$(docker inspect --format '{{.State.Running}}' "$control")" = true
image=$(docker inspect --format '{{.Config.Image}}' "$control")
[[ "$image" =~ @sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286$ ]]
docker cp "$control:$source" "$out/original.py"
printf '%s  %s\n' b0bd17ccabd09ef9df6c366c8de7af04b491728d146b7bb694f2255173dba450 \
  "$out/original.py" | sha256sum -c -
python3 - "$out" "$variant" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
original = (root / "original.py").read_text()
if sys.argv[2] == "warps8":
    match = '''        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
'''
    replacement = match + "        num_warps=8 if N >= 8192 else 4,\n"
else:
    # The adjacent HC streams share block/gate inputs. Each uses its own
    # residual slice once, so that slice can have lower cache priority.
    match = """    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
"""
    replacement = match.replace(
        "    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)",
        """    res = tl.load(
        res_ptr + row * stride_res + offs, mask_inner, other=0.0,
        eviction_policy="evict_first",
    )""",
    )
if original.count(match) != 1:
    raise SystemExit("Unexpected HC combine-and-normalize source in the pinned image")
(root / "candidate.py").write_text(original.replace(match, replacement))
PY
diff -u "$out/original.py" "$out/candidate.py" >"$out/kernel.diff" || test "$?" -eq 1
cp "$0" "$out/runner.sh"
sha256sum "$out/original.py" "$out/candidate.py" benchmarks/hc-combine-microbench.py "$out/runner.sh" >"$out/sources.sha256"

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
docker run --rm --network none --gpus '"device=0"' --entrypoint python3 \
  -v "$out:/evidence" -v "$PWD/benchmarks/hc-combine-microbench.py:/bench.py:ro" \
  "$image" /bench.py /evidence /evidence/result.json.next >"$out/bench.log" 2>&1
python3 -m json.tool "$out/result.json.next" >/dev/null
mv "$out/result.json.next" "$out/result.json"
echo "HC combine result: $out/result.json"
