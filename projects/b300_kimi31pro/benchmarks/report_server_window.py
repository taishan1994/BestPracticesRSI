#!/usr/bin/env python3
"""Summarize timestamped GPU and Prometheus samples from one AgentX window."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from statistics import mean, median


METRICS = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_fraction": "vllm:kv_cache_usage_perc",
    "queue_s": "vllm:request_queue_time_seconds_sum",
    "queue_count": "vllm:request_queue_time_seconds_count",
    "prefill_s": "vllm:request_prefill_time_seconds_sum",
    "prefill_count": "vllm:request_prefill_time_seconds_count",
    "decode_s": "vllm:request_decode_time_seconds_sum",
    "decode_count": "vllm:request_decode_time_seconds_count",
    "preemptions": "vllm:num_preemptions_total",
    "transfer_s": "vllm:nixl_xfer_time_seconds_sum",
    "transfer_count": "vllm:nixl_xfer_time_seconds_count",
    "transfer_bytes": "vllm:nixl_bytes_transferred_sum",
    "transfer_failures": "vllm:nixl_num_failed_transfers_total",
    "expired_requests": "vllm:nixl_num_kv_expired_reqs_total",
    "prefix_queries": "vllm:prefix_cache_queries_total",
    "prefix_hits": "vllm:prefix_cache_hits_total",
    "external_prefix_queries": "vllm:external_prefix_cache_queries_total",
    "external_prefix_hits": "vllm:external_prefix_cache_hits_total",
    "offload_load_bytes": "vllm:kv_offload_load_bytes_sum",
    "offload_load_count": "vllm:kv_offload_load_bytes_count",
    "offload_store_bytes": "vllm:kv_offload_store_bytes_sum",
    "offload_store_count": "vllm:kv_offload_store_bytes_count",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
    "iteration_steps": "vllm:iteration_tokens_total_count",
    "iteration_tokens": "vllm:iteration_tokens_total_sum",
}
NAMES = {value: key for key, value in METRICS.items()}
SCHEDULER_GAUGES = ("running", "waiting", "kv_fraction", "waiting_capacity", "waiting_deferred")
MOONCAKE_COUNTERS = {
    "vllm:mooncake_store_operation_total": "count",
    "vllm:mooncake_store_operation_keys_total": "keys",
    "vllm:mooncake_store_operation_bytes_total": "bytes",
    "vllm:mooncake_store_operation_failed_keys_total": "failed_keys",
}


def prometheus(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        key = NAMES.get(name)
        if name == "vllm:iteration_tokens_total_bucket" and re.search(r'\ble="64(?:\.0)?"', line):
            key = "iteration_steps_through_64"
        if name == "vllm:num_requests_waiting_by_reason":
            reason = re.search(r'\breason="(capacity|deferred)"', line)
            if reason:
                key = f"waiting_{reason[1]}"
        if name in MOONCAKE_COUNTERS:
            operation = re.search(r'\boperation="([^"]+)"', line)
            status = re.search(r'\bstatus="([^"]+)"', line)
            if operation and status:
                key = f"mooncake_{MOONCAKE_COUNTERS[name]}:{operation[1]}:{status[1]}"
        if name == "vllm:prompt_tokens_cached_by_source_total":
            source = re.search(r'\bsource="([^"]+)"', line)
            if source:
                key = f"cached_prompt_tokens:{source[1]}"
        if key is not None:
            result[key] = result.get(key, 0.0) + float(line.rsplit(maxsplit=1)[1])
    return result


def distribution(values):
    if not values:
        return None
    return {"samples": len(values), "mean": mean(values), "median": median(values),
            "min": min(values), "max": max(values)}


def backend_report(path, start, end):
    """Summarize leased workers whose metrics are on a private Docker network."""
    samples = {}
    with path.open(encoding="utf-8") as stream:
        for row in stream:
            stamp, metric = row.split("\t", 1)
            timestamp = datetime.fromisoformat(stamp)
            if not start <= timestamp <= end:
                continue
            name = metric.split("{", 1)[0].split(" ", 1)[0]
            source = re.search(r'\bsource="([^"]+)"', metric)
            series = samples.setdefault((name, source[1] if source else None), {})
            series[timestamp] = series.get(timestamp, 0) + float(metric.rsplit(maxsplit=1)[1])

    stamps = sorted({stamp for series in samples.values() for stamp in series})
    gauges = {}
    deltas = {}
    for (name, source), series in samples.items():
        key = f"{name}:{source}" if source else name
        if not name.endswith("_total"):
            gauges[key] = distribution(list(series.values()))
            continue
        readings = [value for _, value in sorted(series.items())]
        if len(readings) > 1 and all(a <= b for a, b in zip(readings, readings[1:])):
            deltas[key] = readings[-1] - readings[0]
    return {
        "first_utc": stamps[0].isoformat() if stamps else None,
        "last_utc": stamps[-1].isoformat() if stamps else None,
        "scrapes": len(stamps),
        "gauges": gauges,
        "counter_deltas": deltas,
    }


def roce_report(path, start, end):
    readings = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            stamp = datetime.fromisoformat(row["timestamp_utc"])
            if start <= stamp <= end:
                counters = tuple(int(row[name]) for name in (
                    "tx_words", "rx_words", "tx_discards", "rx_errors"
                ))
                readings.setdefault(row["interface"], []).append((stamp, counters))

    result = {}
    for interface, samples in readings.items():
        rates = {"tx_gbps": [], "rx_gbps": []}
        totals = {"tx_bytes": 0, "rx_bytes": 0, "tx_discards": 0, "rx_errors": 0}
        seconds = 0
        for (previous_time, previous), (current_time, current) in zip(samples, samples[1:]):
            elapsed = (current_time - previous_time).total_seconds()
            deltas = [after - before for before, after in zip(previous, current)]
            if elapsed <= 0 or min(deltas) < 0:
                continue
            tx_words, rx_words, tx_discards, rx_errors = deltas
            tx_bytes, rx_bytes = tx_words * 4, rx_words * 4
            rates["tx_gbps"].append(tx_bytes * 8 / elapsed / 1e9)
            rates["rx_gbps"].append(rx_bytes * 8 / elapsed / 1e9)
            totals["tx_bytes"] += tx_bytes
            totals["rx_bytes"] += rx_bytes
            totals["tx_discards"] += tx_discards
            totals["rx_errors"] += rx_errors
            seconds += elapsed
        result[interface] = {
            "samples": len(samples),
            "measured_seconds": seconds,
            "counter_deltas": totals if seconds else None,
            **{name: distribution(values) for name, values in rates.items()},
        }
    return result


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
        for key in first.keys() & last.keys() - set(SCHEDULER_GAUGES):
            if last[key] >= first[key]:
                deltas[key] = last[key] - first[key]

    def ratio(top, bottom):
        return deltas.get(top, 0) / deltas[bottom] if top in deltas and deltas.get(bottom, 0) else None

    iteration_steps = deltas.get("iteration_steps")
    steps_through_64 = deltas.get("iteration_steps_through_64")
    return {
        "window_utc": [start.isoformat(), end.isoformat()],
        "prometheus_counter_window_seconds": counter_seconds,
        "gpu_util_percent": distribution(gpu),
        "gpu_samples_at_95_or_more_fraction": sum(value >= 95 for value in gpu) / len(gpu) if gpu else None,
        "scheduler": {key: distribution([sample[key] for sample in window if key in sample])
                      for key in SCHEDULER_GAUGES},
        "counters": deltas,
        "mean_queue_seconds": ratio("queue_s", "queue_count"),
        "mean_prefill_seconds": ratio("prefill_s", "prefill_count"),
        "mean_decode_seconds": ratio("decode_s", "decode_count"),
        "mean_nixl_transfer_seconds": ratio("transfer_s", "transfer_count"),
        "local_prefix_hit_fraction": ratio("prefix_hits", "prefix_queries"),
        "external_prefix_hit_fraction": ratio("external_prefix_hits", "external_prefix_queries"),
        "dspark_draft_acceptance_fraction": ratio("accepted_tokens", "draft_tokens"),
        "engine_iterations": {
            "steps": iteration_steps,
            "steps_with_more_than_64_tokens": (
                iteration_steps - steps_through_64
                if iteration_steps is not None and steps_through_64 is not None
                and iteration_steps >= steps_through_64 else None
            ),
            "mean_tokens_per_step": ratio("iteration_tokens", "iteration_steps"),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("port", type=int, choices=range(28180, 28185))
    parser.add_argument("start_ns", type=int)
    parser.add_argument("end_ns", type=int)
    parser.add_argument("--gpu-utc-offset", type=float, default=8)
    parser.add_argument("--backend-tsv", type=Path)
    parser.add_argument("--roce-csv", type=Path)
    args = parser.parse_args()
    if args.start_ns <= 0 or args.end_ns <= args.start_ns:
        parser.error("Expected positive, increasing window timestamps")
    start = datetime.fromtimestamp(args.start_ns / 1e9, timezone.utc)
    end = datetime.fromtimestamp(args.end_ns / 1e9, timezone.utc)
    result = report(args.telemetry, args.port, start, end,
                    timezone(timedelta(hours=args.gpu_utc_offset)))
    if args.backend_tsv is not None:
        result["backend_scrape"] = backend_report(args.backend_tsv, start, end)
    if args.roce_csv is not None:
        result["roce_ports"] = roce_report(args.roce_csv, start, end)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
