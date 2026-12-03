#!/usr/bin/env python3
"""Summarize one AgentX profile and retain the provenance of its metrics."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def percentile_stats(values):
    if not values:
        return {"count": 0, **dict.fromkeys(("p50", "p90", "p95", "p99"))}
    ordered = sorted(values)
    stats = {"count": len(ordered)}
    for percent in (50, 90, 95, 99):
        position = (len(ordered) - 1) * percent / 100
        lower, upper = math.floor(position), math.ceil(position)
        stats[f"p{percent}"] = ordered[lower] + (
            ordered[upper] - ordered[lower]
        ) * (position - lower)
    return stats


def metric(metrics, key, unit, field="value"):
    item = metrics.get(key)
    if item is None:
        return None
    if item["unit"] != unit:
        raise ValueError(f"{key}: expected unit {unit}, got {item['unit']}")
    value = item.get(field)
    if value is not None and (
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
    ):
        raise ValueError(f"{key}: invalid {field}: {value!r}")
    return value


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(profile, records, gpu_count, ttft_limit, tpot_limit):
    ttft, tpot, itl = [], [], []
    request_counts = Counter()
    error_types = Counter()
    earliest, latest = None, None
    untimed = 0
    total_tokens = eligible_tokens = eligible_requests = 0
    token_records = 0
    with records.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            meta = row["metadata"]
            phase = meta["benchmark_phase"]
            if phase.lower() != "profiling":
                continue
            start, end = meta.get("request_start_ns"), meta.get("request_end_ns")
            if type(start) is int and type(end) is int and 0 < start <= end:
                earliest = start if earliest is None else min(earliest, start)
                latest = end if latest is None else max(latest, end)
            else:
                untimed += 1
            if row["error"] is not None or meta.get("was_cancelled"):
                error_type = (row["error"] or {}).get("type") or "UnknownError"
                if meta.get("was_cancelled"):
                    request_counts["cancelled"] += 1
                elif "timeout" in error_type.casefold():
                    request_counts["timeout"] += 1
                else:
                    request_counts["other_error"] += 1
                error_types[error_type] += 1
                continue
            request_counts["succeeded"] += 1
            metrics = row["metrics"]
            first = metric(metrics, "time_to_first_token", "ms")
            latency = metric(metrics, "request_latency", "ms")
            tokens = metric(metrics, "output_sequence_length", "tokens")
            native_itl = metric(metrics, "inter_token_latency", "ms")
            if first is not None:
                ttft.append(first)
            if native_itl is not None:
                itl.append(native_itl)
            if tokens is None:
                continue
            if int(tokens) != tokens:
                raise ValueError(f"{records}:{number}: non-integer output length {tokens}")
            token_records += 1
            total_tokens += tokens
            if first is None or latency is None or tokens <= 1:
                continue
            if latency < first:
                raise ValueError(f"{records}:{number}: request latency is smaller than TTFT")
            per_token = (latency - first) / (tokens - 1)
            tpot.append(per_token)
            if ttft_limit is not None and first <= ttft_limit and per_token <= tpot_limit:
                eligible_requests += 1
                eligible_tokens += tokens

    requests = sum(request_counts.values())
    if not requests:
        raise ValueError(f"{records}: no profiling requests")
    elapsed = (latest - earliest) / 1e9 if earliest is not None and not untimed else None
    throughput = metric(profile, "output_token_throughput", "tokens/sec", "avg")
    complete_tokens = token_records == request_counts["succeeded"]
    sla = None
    if ttft_limit is not None:
        sla = {
            "ttft_limit_ms": ttft_limit,
            "tpot_limit_ms": tpot_limit,
            "passing_requests": eligible_requests,
            "request_pass_rate": eligible_requests / requests,
            "output_goodput_tok_s": eligible_tokens / elapsed if elapsed else None,
            "goodput_excludes_requests_without_either_latency_metric": True,
        }
    return {
        "profile_cancelled": profile.get("was_cancelled"),
        "gpu_count": gpu_count,
        "requests": {
            "total": requests,
            **{name: request_counts[name] for name in
               ("succeeded", "timeout", "cancelled", "other_error")},
            "error_types": dict(error_types),
            "without_timestamps": untimed,
            "successful_with_output_token_count": token_records,
        },
        "latencies_ms": {
            "ttft": percentile_stats(ttft),
            "tpot_from_full_request_time_and_output_length": percentile_stats(tpot),
            "itl_aiperf_per_request_average": percentile_stats(itl),
        },
        "harness_output_tok_s": throughput,
        "harness_output_tok_s_per_gpu": throughput / gpu_count if throughput is not None else None,
        "elapsed_with_drain_sec": elapsed,
        "completion_tok_s_with_drain": total_tokens / elapsed if elapsed and complete_tokens else None,
        "sla_including_all_profile_requests": sla,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="profile_export_aiperf.json")
    parser.add_argument("--records", type=Path, help="defaults to profile_export.jsonl beside profile")
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--ttft-limit-ms", type=float)
    parser.add_argument("--tpot-limit-ms", type=float)
    args = parser.parse_args()
    if args.gpus <= 0:
        parser.error("--gpus must be positive")
    limits = (args.ttft_limit_ms, args.tpot_limit_ms)
    if limits != (None, None) and not all(x is not None and math.isfinite(x) and x > 0 for x in limits):
        parser.error("supply both positive, finite SLA limits or neither")
    records = args.records or args.profile.with_name("profile_export.jsonl")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    report = summarize(profile, records, args.gpus, *limits)
    report["provenance"] = {
        "benchmark_id": profile.get("benchmark_id"),
        "aiperf_version": profile.get("aiperf_version"),
        "run_info": profile.get("run_info"),
        "profile_sha256": sha256(args.profile),
        "records_sha256": sha256(records),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
