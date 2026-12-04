#!/usr/bin/env python3
"""Summarize timestamped GPU and Prometheus samples from one AgentX window."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from statistics import mean, median


METRICS = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_fraction": "vllm:kv_cache_usage_perc",
    "prefill_s": "vllm:request_prefill_time_seconds_sum",
    "prefill_count": "vllm:request_prefill_time_seconds_count",
    "decode_s": "vllm:request_decode_time_seconds_sum",
    "decode_count": "vllm:request_decode_time_seconds_count",
    "transfer_s": "vllm:nixl_xfer_time_seconds_sum",
    "transfer_count": "vllm:nixl_xfer_time_seconds_count",
    "transfer_bytes": "vllm:nixl_bytes_transferred_sum",
    "transfer_failures": "vllm:nixl_num_failed_transfers_total",
    "expired_requests": "vllm:nixl_num_kv_expired_reqs_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}
NAMES = {value: key for key, value in METRICS.items()}


def prometheus(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in NAMES:
            key = NAMES[name]
            result[key] = result.get(key, 0.0) + float(line.rsplit(maxsplit=1)[1])
    return result


def distribution(values):
    if not values:
        return None
    return {"samples": len(values), "mean": mean(values), "median": median(values),
            "min": min(values), "max": max(values)}


def report(telemetry, port, start, end, local_timezone):
    snapshots = []
    for path in sorted(telemetry.glob(f"*-{port}.prom")):
        stamp = path.name.split("-", 1)[0]
        sample_time = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        if sample_time <= end:
            snapshots.append((sample_time, path))
    window = [prometheus(path) for timestamp, path in snapshots if start <= timestamp <= end]
    gpu = []
    with (telemetry / "gpu.csv").open(newline="", encoding="utf-8") as stream:
        for stamp, _, usage, *_ in csv.reader(stream):
            timestamp = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=local_timezone)
            if start <= timestamp <= end:
                gpu.append(int(usage))

    before = [sample for sample in snapshots if sample[0] <= start]
    deltas = {}
    counter_seconds = None
    if before and snapshots and snapshots[-1][0] > before[-1][0]:
        first, last = prometheus(before[-1][1]), prometheus(snapshots[-1][1])
        counter_seconds = (snapshots[-1][0] - before[-1][0]).total_seconds()
        for key in first.keys() & last.keys() - {"running", "waiting", "kv_fraction"}:
            if last[key] >= first[key]:
                deltas[key] = last[key] - first[key]

    def ratio(top, bottom):
        return deltas.get(top, 0) / deltas[bottom] if top in deltas and deltas.get(bottom, 0) else None

    return {
        "window_utc": [start.isoformat(), end.isoformat()],
        "prometheus_counter_window_seconds": counter_seconds,
        "gpu_util_percent": distribution(gpu),
        "gpu_samples_at_95_or_more_fraction": sum(value >= 95 for value in gpu) / len(gpu) if gpu else None,
        "scheduler": {key: distribution([sample[key] for sample in window if key in sample])
                      for key in ("running", "waiting", "kv_fraction")},
        "counters": deltas,
        "mean_prefill_seconds": ratio("prefill_s", "prefill_count"),
        "mean_decode_seconds": ratio("decode_s", "decode_count"),
        "mean_nixl_transfer_seconds": ratio("transfer_s", "transfer_count"),
        "dspark_draft_acceptance_fraction": ratio("accepted_tokens", "draft_tokens"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("port", type=int, choices=(28180, 28181, 28182))
    parser.add_argument("start_ns", type=int)
    parser.add_argument("end_ns", type=int)
    parser.add_argument("--gpu-utc-offset", type=float, default=8)
    args = parser.parse_args()
    if args.start_ns <= 0 or args.end_ns <= args.start_ns:
        parser.error("Expected positive, increasing window timestamps")
    start = datetime.fromtimestamp(args.start_ns / 1e9, timezone.utc)
    end = datetime.fromtimestamp(args.end_ns / 1e9, timezone.utc)
    print(json.dumps(report(args.telemetry, args.port, start, end,
                            timezone(timedelta(hours=args.gpu_utc_offset))), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
