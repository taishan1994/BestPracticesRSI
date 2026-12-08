#!/usr/bin/env bash
# Run the pinned InferenceX standalone workload against an experimental endpoint.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash $0 SERVER_URL LOCAL_TOKENIZER_DIR NEW_RESULT_DIR" >&2
  exit 2
fi
url=$1
tokenizer=$(realpath "$2")
out=$3
deadline=${EXPERIMENT_DEADLINE:-2026-12-04T07:00:00+08:00}
duration=${AGENTX_DURATION_SECONDS:-1200}
seed=${AGENTX_RANDOM_SEED:-42}
concurrency=${AGENTX_CONCURRENCY:-20}
warmup_pressure=${AGENTX_WARMUP_REQUESTS_PER_LANE:-}
warmup_reserve=${AGENTX_WARMUP_RESERVE_SECONDS:-900}
case "$url" in
  http://*:28180|http://*:28181|http://*:28182) ;;
  *) echo "Use a dedicated experimental API port: 28180, 28181, or 28182." >&2; exit 2 ;;
esac
[[ "$duration" =~ ^[1-9][0-9]*$ && "$concurrency" =~ ^[1-9][0-9]*$ && "$seed" =~ ^[0-9]+$ ]] || {
  echo "Duration and concurrency must be positive integers, and seed must be nonnegative." >&2; exit 2;
}
[[ -z "$warmup_pressure" || "$warmup_pressure" =~ ^[1-9][0-9]*$ ]] || {
  echo "AgentX cache-pressure requests per lane must be a positive integer." >&2; exit 2;
}
[[ "$warmup_reserve" =~ ^[1-9][0-9]*$ ]] || {
  echo "The warmup and drain time reserve must be a positive integer." >&2; exit 2;
}
[[ -f "$tokenizer/tokenizer_config.json" ]] || {
  echo "Local tokenizer is missing tokenizer_config.json." >&2; exit 2;
}
version=$(python -c "from importlib.metadata import version; print(version('agentx-harness'))")
[[ "$version" == 1.0.14 ]] || {
  echo "Expected agentx-harness 1.0.14, found $version." >&2; exit 2;
}
remaining=$(( $(date -d "$deadline" +%s) - $(date +%s) - 300 ))
(( remaining >= duration + warmup_reserve )) || {
  echo "Insufficient time for warmup, profiling, drain, and cleanup before the deadline." >&2; exit 2;
}
mkdir -- "$out"
args=(
  profile --scenario agentx --url "$url" --endpoint /v1/chat/completions
  --model "${SERVED_MODEL_NAME:-moonshotai/Kimi-K3.1-Pro}"
  --tokenizer "$tokenizer" --tokenizer-trust-remote-code
  --public-dataset semianalysis_cc_traces_weka_062126
  --concurrency "$concurrency" --random-seed "$seed" --benchmark-duration "$duration"
  --export-level records
  --output-artifact-dir "$out/aiperf_artifacts"
)
if [[ -n "$warmup_pressure" ]]; then
  args+=(--warmup-requests-per-lane "$warmup_pressure")
fi
printf '%q ' agentx "${args[@]}" > "$out/command.sh"
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  printf '%s' '--api-key "$VLLM_API_KEY"' >> "$out/command.sh"
  args+=(--api-key "$VLLM_API_KEY")
fi
printf '\n' >> "$out/command.sh"
printf 'agentx-harness=%s\nstarted=%s\ncutoff=%s\nwarmup_reserve_seconds=%s\n' \
  "$version" "$(date -Is)" "$deadline" "$warmup_reserve" > "$out/run.txt"
set +e
timeout --signal=TERM --kill-after=20s "${remaining}s" agentx "${args[@]}" 2>&1 | tee --output-error=exit-nopipe "$out/agentx.log"
statuses=("${PIPESTATUS[@]}")
set -e
printf 'finished=%s\nstatus=%s\ntee_status=%s\n' "$(date -Is)" "${statuses[0]}" "${statuses[1]}" >> "$out/run.txt"
if (( statuses[0] != 0 )); then exit "${statuses[0]}"; fi
exit "${statuses[1]}"
