#!/usr/bin/env python3
"""Summarize one AgentX profile and retain the provenance of its metrics."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean


PHASE_COMPLETE = re.compile(
    r"Phase profiling \(profiling\) complete \| completed=([\d,]+), "
    r"cancelled=([\d,]+), errors=([\d,]+) \| .*?grace_period_timeout=(True|False)"
)


def percentile_stats(values):
    if not values:
        return {"count": 0, **dict.fromkeys(("mean", "p50", "p90", "p95", "p99"))}
    ordered = sorted(values)
    stats = {"count": len(ordered), "mean": mean(ordered)}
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


def profiling_phase(log, exported_requests):
    if not log.is_file():
        return None
    with log.open(encoding="utf-8", errors="replace") as stream:
        matches = [match for line in stream if (match := PHASE_COMPLETE.search(line))]
    if len(matches) != 1:
        return None
    completed, cancelled, errors = (
        int(value.replace(",", "")) for value in matches[0].groups()[:3]
    )
    return {
        "completed": completed,
        "cancelled": cancelled,
        "errors_reported_by_phase_runner": errors,
        "grace_period_timeout": matches[0][4] == "True",
        "issued_without_export_record": completed + cancelled - exported_requests,
    }


def summarize(profile, records, gpu_count, ttft_limit, tpot_limit):
    ttft, tpot, itl = [], [], []
    request_counts = Counter()
    error_types = Counter()
    skipped_records = 0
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
            if meta.get("context_overflow_skip"):
                skipped_records += 1
                continue
            start, end = meta.get("request_start_ns"), meta.get("request_end_ns")
            if type(start) is int and type(end) is int and 0 < start <= end:
                earliest = start if earliest is None else min(earliest, start)
                latest = end if latest is None else max(latest, end)
            else:
                untimed += 1
            error = row.get("error")
            if error is not None or meta.get("was_cancelled"):
                error_type = (error or {}).get("type") or "UnknownError"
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
    skipped = metric(profile, "skipped_context_overflow_count", "requests", "avg") or 0
    if int(skipped) != skipped:
        raise ValueError("Expected an integer skipped context overflow count")
    skipped = max(int(skipped), skipped_records)
    offered = requests + skipped
    elapsed = (latest - earliest) / 1e9 if earliest is not None and not untimed else None
    throughput = metric(profile, "output_token_throughput", "tokens/sec", "avg")
    complete_tokens = token_records == request_counts["succeeded"]
    sla = None
    if ttft_limit is not None:
        sla = {
            "ttft_limit_ms": ttft_limit,
            "tpot_limit_ms": tpot_limit,
            "passing_requests": eligible_requests,
            "request_pass_rate": eligible_requests / offered,
            "output_goodput_tok_s": eligible_tokens / elapsed if elapsed else None,
            "goodput_excludes_requests_without_either_latency_metric": True,
        }
    return {
        "profile_cancelled": profile.get("was_cancelled"),
        "gpu_count": gpu_count,
        "requests": {
            "total": requests,
            "skipped_context_overflow": skipped,
            **{name: request_counts[name] for name in
               ("succeeded", "timeout", "cancelled", "other_error")},
            "error_types": dict(error_types),
            "without_timestamps": untimed,
            "successful_with_output_token_count": token_records,
        },
        "latencies_ms": {
            "ttft": percentile_stats(ttft),
            "tpot_from_first_to_last_content_and_output_length": percentile_stats(tpot),
            "itl_aiperf_per_request_average": percentile_stats(itl),
        },
        "harness_output_tok_s": throughput,
        "harness_output_tok_s_per_gpu": throughput / gpu_count if throughput is not None else None,
        "harness_output_tok_s_per_user": metric(
            profile, "output_token_throughput_per_user", "tokens/sec/user", "avg"
        ),
        "harness_e2e_p90_tok_s_per_user": metric(
            profile, "e2e_normalized_interactivity_p90", "tokens/sec/user", "avg"
        ),
        "elapsed_with_drain_sec": elapsed,
        "formal_start_ns": earliest if not untimed else None,
        "formal_end_ns": latest if not untimed else None,
        "successful_requests_per_sec_with_drain": request_counts["succeeded"] / elapsed if elapsed else None,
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
    phase = profiling_phase(args.profile.parent.parent / "agentx.log", report["requests"]["total"])
    if phase is not None:
        report["harness_profiling_phase"] = phase
    config = profile.get("input_config") or {}
    phases = config.get("phases") or []
    profiling = next((phase for phase in phases if phase.get("name") == "profiling"), {})
    metadata = profile.get("metadata") or {}
    report["workload"] = {
        "dataset": metadata.get("dataset"),
        "concurrency": profiling.get("concurrency"),
        "duration_sec": profiling.get("duration"),
        "warmup_requests_per_lane": profiling.get("warmup_requests_per_lane"),
        "submission_valid": metadata.get("submission_valid"),
    }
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
