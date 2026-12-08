"""Summarize CUDA kernel timing and launch shapes in a Kineto trace."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import re
from statistics import quantiles


def read_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def merge_intervals(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, stop))
        elif stop > merged[-1][1]:
            merged[-1] = (merged[-1][0], stop)
    return merged


def union_duration(intervals):
    return sum(stop - start for start, stop in merge_intervals(intervals))


def describe_execution(events, kernel_intervals):
    transfers = defaultdict(lambda: defaultdict(list))
    transfer_bytes = Counter()
    step_shapes = Counter()
    sync_calls = Counter()
    sync_time = Counter()
    for event in events:
        if event.get("ph") != "X":
            continue
        category, name = event.get("cat"), event["name"]
        if category in ("gpu_memcpy", "gpu_memset"):
            args = event["args"]
            start, duration = event["ts"], event["dur"]
            if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
                raise ValueError(f"Invalid GPU transfer timing: {name}")
            device = args["device"]
            transfers[device][name].append((start, start + duration))
            transfer_bytes[device, name] += args.get("bytes", 0)
        elif category == "user_annotation":
            match = re.match(r"execute_(\d+)_context_(\d+).*_generation_(\d+)", name)
            if match:
                step_shapes[tuple(map(int, match.groups()))] += 1
        elif category in ("cuda_runtime", "cuda_driver") and "Synchronize" in name:
            sync_calls[name] += 1
            sync_time[name] += event["dur"]
    devices = []
    for device in sorted(kernel_intervals.keys() | transfers.keys()):
        kernels = kernel_intervals.get(device, [])
        by_type = transfers.get(device, {})
        copy_intervals = [interval for copies in by_type.values() for interval in copies]
        active = merge_intervals(kernels + copy_intervals)
        gaps = [start - previous_end for (_, previous_end), (start, _) in zip(active, active[1:])]
        kernel_time, copy_time = union_duration(kernels), union_duration(copy_intervals)
        active_time = sum(stop - start for start, stop in active)
        overlap = max(0, kernel_time + copy_time - active_time)
        devices.append({
            "trace_device": device,
            "activity_span_ms": (active[-1][1] - active[0][0]) / 1000,
            "kernel_union_ms": kernel_time / 1000,
            "transfer_union_ms": copy_time / 1000,
            "kernel_transfer_overlap_ms": overlap / 1000,
            "transfer_without_kernel_ms": max(0, copy_time - overlap) / 1000,
            "observed_gpu_gap_ms": sum(gaps) / 1000,
            "gpu_gap_over_100_us_count": sum(gap > 100 for gap in gaps),
            "gpu_gap_p95_us": quantiles(gaps, n=100, method="inclusive")[94] if len(gaps) > 1 else next(iter(gaps), 0),
            "transfers": [
                {"name": name, "events": len(intervals), "bytes": transfer_bytes[device, name],
                 "union_ms": union_duration(intervals) / 1000}
                for name, intervals in sorted(by_type.items())
            ],
        })
    return {
        "devices": devices,
        "iteration_shapes": [
            {"scheduled_tokens": tokens, "context_requests": context, "generation_requests": generation,
             "steps": count}
            for (tokens, context, generation), count in step_shapes.most_common()
        ],
        "host_cuda_synchronization": [
            {"name": name, "calls": count, "duration_sum_ms": sync_time[name] / 1000}
            for name, count in sync_calls.most_common()
        ],
    }


def summarize(trace, top):
    durations = Counter()
    launch_shapes = defaultdict(Counter)
    device_intervals = defaultdict(list)
    graphs = Counter()
    for event in trace["traceEvents"]:
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        start = event["ts"]
        duration = event["dur"]
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError(f'Invalid CUDA kernel timing for {event["name"]}')
        args = event["args"]
        name, device = event["name"], args["device"]
        durations[name] += duration
        shape = tuple(args.get("grid", ())), tuple(args.get("block", ()))
        launch_shapes[name][shape] += 1
        device_intervals[device].append((start, start + duration))
        if args.get("graph id", 0):
            graphs[device] += 1
    total = durations.total()
    if total <= 0:
        raise ValueError("No CUDA kernel timing in trace")

    return {
        "execution": describe_execution(trace["traceEvents"], device_intervals),
        "collective_kernel_events": sum(launch_shapes[name].total() for name in durations
                                        if re.search(r"nccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all",
                                                     name, re.IGNORECASE)),
        "kernel_duration_sum_ms": total / 1000,
        "distinct_kernel_names": len(durations),
        "devices": [
            {
                "trace_device": device,
                "kernel_events": len(intervals),
                "graph_kernel_events": graphs[device],
                "kernel_span_ms": (max(end for _, end in intervals) - min(start for start, _ in intervals)) / 1000,
                "kernel_active_union_ms": union_duration(intervals) / 1000,
            }
            for device, intervals in sorted(device_intervals.items())
        ],
        "top_kernels": [
            {
                "name": name,
                "duration_sum_ms": duration / 1000,
                "duration_sum_pct": 100 * duration / total,
                "launches": launch_shapes[name].total(),
                "most_common_shapes": [
                    {"grid": grid, "block": block, "launches": count}
                    for (grid, block), count in launch_shapes[name].most_common(4)
                ],
            }
            for name, duration in durations.most_common(top)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    report = summarize(read_trace(args.trace), args.top)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
