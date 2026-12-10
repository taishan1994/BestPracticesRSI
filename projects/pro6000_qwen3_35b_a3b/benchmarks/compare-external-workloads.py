"""Compare the two frozen Qwen4 serving recipes on external benchmarks."""

import argparse
import json
import math
from pathlib import Path


ARMS = ("baseline", "candidate")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def change_pct(before, after):
    if before is None or after is None or before <= 0:
        return None
    return (after / before - 1) * 100


def cache_audit(path, enabled):
    readings = {}
    for boundary in ("before", "after"):
        lines = (path / f"{boundary}.prom").read_text(encoding="utf-8").splitlines()
        settings = [line for line in lines if line.startswith("vllm:cache_config_info{")]
        if not settings or any(f'enable_prefix_caching="{enabled}"' not in line for line in settings):
            raise ValueError(f"Unexpected prefix-cache configuration in {path}")
        values = {}
        for metric in ("hits", "queries"):
            counters = [float(line.rsplit(None, 1)[1]) for line in lines
                        if line.startswith(f"vllm:prefix_cache_{metric}_total")]
            values[metric] = sum(counters) if counters else None
        readings[boundary] = values
    hits = {key: value["hits"] for key, value in readings.items()}
    if (enabled and any(value is None for value in hits.values())) or (not enabled and any(hits.values())):
        raise ValueError(f"Unexpected prefix-cache counters in {path}: {readings}")
    delta = {}
    for key in ("hits", "queries"):
        before, after = (readings[boundary][key] for boundary in ("before", "after"))
        delta[key] = after - before if before is not None and after is not None else None
        if delta[key] is not None and delta[key] < 0:
            raise ValueError(f"Prefix cache counter reset during {path}: {readings}")
    hit_pct = (100 * delta["hits"] / delta["queries"]
               if delta["hits"] is not None and delta["queries"] else None)
    return {"enabled": enabled, **readings, "delta": delta, "hit_pct": hit_pct}


def lil_prefill(raw, context):
    row = raw["prefill"].get(str(context))
    if not row:
        return None
    ttft = row["ttft_seconds"]
    return {"input_tok_s": row["tok_per_sec"], "ttft_ms": 1000 * ttft,
            "prompt_tokens": row["prompt_tokens"], "configured_output_limit_tokens": 1,
            "serial_qps_from_ttft": 1 / ttft if ttft > 0 else None, "samples": row["samples"]}


def lil_decode(raw, context, concurrency):
    rows = [row for row in raw["results"] if row["context_tokens"] == context and row["concurrency"] == concurrency]
    if not rows:
        return {"valid_for_requested_concurrency": False, "failure_reason": "cell_missing_from_export"}
    row, = rows
    flagged = any(row[key] for key in ("capacity_limited", "underfilled", "warmup_timed_out", "loop_detected"))
    seconds = row["measurement_seconds"]
    completed = [sample for sample in row["request_samples"] if sample["completed"] and sample["output_tokens"] > 0]
    complete_count = row["completed_request_count"]
    measured_inputs = (sum(sample["input_tokens"] for sample in completed)
                       if complete_count and len(completed) == complete_count
                       and all(sample["input_tokens"] > 0 for sample in completed) else None)
    return {"output_tok_s": row["aggregate_tps"] if row["aggregate_tps"] >= 0 else None,
            "input_tok_s_completed_requests": measured_inputs / seconds if measured_inputs is not None and seconds > 0 else None,
            "input_tokens_completed_requests": measured_inputs, "output_tokens_in_window": row["client_output_tokens"],
            "measurement_seconds": seconds, "completed_qps": complete_count / seconds if seconds > 0 else None,
            "ttft_ms": 1000 * row["ttft_avg"], "ttft_p90_ms": 1000 * row["ttft_p90"],
            "tpot_ms": 1000 * row["inter_token_latency_avg"], "tpot_p90_ms": 1000 * row["inter_token_latency_p90"],
            "latency_ms": 1000 * row["request_latency_avg"] if complete_count else None,
            "latency_p90_ms": 1000 * row["request_latency_p90"] if complete_count else None,
            "effective_concurrency": row["effective_concurrency"], "input_seq_len_avg": row["input_seq_len_avg"],
            "output_seq_len_avg": row["output_seq_len_avg"],
            "queue_sample_fraction": row["queue_fraction"], "model_steps_s": row["server_steps_per_s"],
            "effective_output_tokens_per_step": row["server_accept_len_effective"],
            "capacity_limited": row["capacity_limited"], "underfilled": row["underfilled"],
            "warmup_timed_out": row["warmup_timed_out"], "failure_reason": row["failure_reason"],
            "errors": row["num_errors"], "completed_requests": complete_count,
            "valid_for_requested_concurrency": not flagged and not row["failure_reason"]
            and row["aggregate_tps"] > 0 and row["num_errors"] == 0}


def lil(data):
    for raw in data.values():
        meta = raw["metadata"]
        if (meta["version"], meta["prefill_mode"], meta["duration_per_test"]) != ("0.7.9", "standalone_cold", 30):
            raise ValueError("Local Inference Lab settings diverged from the frozen protocol")
    prefill = []
    decode = []
    for context in (32768, 131072):
        cells = {arm: lil_prefill(raw, context) for arm, raw in data.items()}
        before, after = (cells[arm] for arm in ARMS)
        delta = change_pct(before["input_tok_s"], after["input_tok_s"]) if before and after else None
        row = {"context": context, **cells, "throughput_delta_pct": delta}
        if "original" in cells:
            row["r41_vs_r0_pct"] = change_pct((cells["original"] or {}).get("input_tok_s"), (after or {}).get("input_tok_s"))
        prefill.append(row)
    for context in (0, 65536, 131072):
        for concurrency in (1, 8, 16):
            cells = {arm: lil_decode(raw, context, concurrency) for arm, raw in data.items()}
            comparable = all(cells[arm]["valid_for_requested_concurrency"] for arm in ARMS)
            delta = change_pct(*(cells[arm]["output_tok_s"] for arm in ARMS)) if comparable else None
            row = {"context": context, "requested_concurrency": concurrency, **cells, "throughput_delta_pct": delta}
            if "original" in cells:
                matched = all(cells[arm]["valid_for_requested_concurrency"] for arm in ("original", "candidate"))
                row["r41_vs_r0_pct"] = (change_pct(cells["original"]["output_tok_s"], cells["candidate"]["output_tok_s"])
                                         if matched else None)
            decode.append(row)
    return {"prefill": prefill, "decode": decode}


def agentx_profile(path):
    profile, = path.glob("aiperf_artifacts/**/profile_export_aiperf.json")
    raw = read_json(profile)
    specs = {
        "input_seq_len_avg": ("input_sequence_length", "tokens", "avg"),
        "output_seq_len_avg": ("output_sequence_length", "tokens", "avg"),
        "input_tok_s": ("input_token_throughput", "tokens/sec", "avg"),
        "output_tok_s": ("output_token_throughput", "tokens/sec", "avg"),
        "input_tokens": ("total_usage_prompt_tokens", "tokens", "avg"),
        "output_tokens": ("total_usage_completion_tokens", "tokens", "avg"),
        "qps": ("request_throughput", "requests/sec", "avg"),
        "export_duration_sec": ("benchmark_duration", "sec", "avg"),
        "ttft_p95_ms": ("time_to_first_token", "ms", "p95"),
        "latency_ms": ("request_latency", "ms", "avg"),
        "latency_p95_ms": ("request_latency", "ms", "p95"),
    }
    result = {}
    for name, (key, unit, stat) in specs.items():
        metric = raw.get(key)
        if metric is not None and metric["unit"] != unit:
            raise ValueError(f"Unexpected {key} unit in {profile}: {metric['unit']}")
        result[name] = metric.get(stat) if metric is not None else None
    return result


def agentx(data, paths):
    for arm, row in data.items():
        workload = row["workload"]
        if (workload["concurrency"], workload["duration_sec"], workload["warmup_requests_per_lane"]) != (20, 900, 10):
            raise ValueError(f"Unexpected AgentX workload for {arm}: {workload}")
        dataset = workload["dataset"]
        if (dataset["loader"], dataset["num_dataset_entries"]) != ("semianalysis_cc_traces_weka_062126", 393):
            raise ValueError(f"AgentX replay corpus differs in {arm}: {dataset}")
        if row["profile_cancelled"] or workload["submission_valid"] is False:
            raise ValueError(f"AgentX profile did not pass runner validation: {arm}")
        ttft = row["latencies_ms"]["ttft"]["mean"]
        tpot = row["latencies_ms"]["tpot_from_first_to_last_content_and_output_length"]["mean"]
        row["mean_sla"] = {"ttft_ms": ttft, "tpot_ms": tpot,
                           "pass": all(v is not None and math.isfinite(v) and v <= limit
                                       for v, limit in ((ttft, 10000), (tpot, 50)))}
        row["profile_metrics"] = agentx_profile(paths[arm])
    return {**data, "output_throughput_delta_pct": change_pct(*(data[arm]["harness_output_tok_s"] for arm in ARMS))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("suite", choices=("lil", "agentx"))
    parser.add_argument("--original-run", type=Path, help="Include the R0 recipe from a separate run")
    args = parser.parse_args()
    paths = {arm: args.run / f"{args.suite}-{arm}" for arm in ARMS}
    if args.original_run:
        paths = {"original": args.original_run / f"{args.suite}-baseline", **paths}
    enabled = args.suite == "agentx"
    filename = "summary.json" if enabled else "results.json"
    for path in paths.values():
        if not (path / "completed").is_file() or (path / "benchmark-exit-code").read_text().strip() != "0":
            raise ValueError(f"Benchmark arm did not complete: {path}")
    data = {arm: read_json(path / filename) for arm, path in paths.items()}
    comparison = agentx(data, paths) if enabled else lil(data)
    if enabled and args.original_run:
        comparison["r41_vs_r0_pct"] = change_pct(data["original"]["harness_output_tok_s"], data["candidate"]["harness_output_tok_s"])
    compatibility = {arm: read_json(path / "compatibility.json") for arm, path in paths.items()
                     if (path / "compatibility.json").is_file()}
    print(json.dumps({"suite": args.suite, "run": str(args.run),
                      **({"original_run": str(args.original_run), "original_provenance": read_json(
                          args.original_run / "reference/adaptation.json")} if args.original_run else {}),
                      "references": {arm: (path / "reference.txt").read_text().strip() for arm, path in paths.items()},
                      "cache": {arm: cache_audit(path, enabled) for arm, path in paths.items()},
                      "compatibility": compatibility,
                      **comparison}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
