"""Assign raw CUPTI operations to the outer profiler iterations; no timing rerun."""
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

run = Path(__file__).resolve().parent
calls = defaultdict(list)
iteration = None
for row in csv.DictReader((run / "_cuda_gpu_trace_nvtx-name.csv").open()):
    name = row["Name"]
    profile = re.match(r"profile_T(\d+)_iteration(\d+)", name)
    if profile:
        iteration = tuple(map(int, profile.groups()))
        calls[iteration]  # Preserve an empty call if a diagnostic changes.
        continue  # The outer L2 flush is intentionally excluded from forward.
    if iteration is None:
        continue
    operation = name.split("/", 1)[-1]
    grouped = "cutlass::Kernel2<cutlass_80_tensorop_bf16" in operation
    if grouped:
        index = sum(item["operation"].startswith("grouped_gemm_")
                    for item in calls[iteration])
        operation = ("grouped_gemm_gate_up" if index == 0 else
                     "grouped_gemm_down" if index == 1 else "grouped_gemm_extra")
    else:
        for pattern in ("count_routes", "prepare_metadata", "gather_scatter",
                        "silu_multiply", "combine", "Device-to-Host",
                        "Host-to-Device", "memset"):
            if pattern in operation:
                operation = pattern
                break
    calls[iteration].append({"operation": operation, "duration_ns": int(row["Duration (ns)"]),
                             "start_ns": int(row["Start (ns)"]), "full_name": name})

report = {"kind": "diagnostic_profile_breakdown",
          "source_trace": "_cuda_gpu_trace_nvtx-name.csv",
          "attribution": "Explicit outer profile_T iteration boundaries assign memory operations lacking a forward_T NVTX prefix; per-call synchronization remains in the profile. GPU span is first-to-last forward activity, not an official event or score.",
          "iterations": [], "median_by_shape": {}}
for (t, index), events in calls.items():
    by_stage = defaultdict(int)
    for event in events:
        by_stage[event["operation"]] += event["duration_ns"]
    start = min(event["start_ns"] for event in events)
    end = max(event["start_ns"] + event["duration_ns"] for event in events)
    grouped_ms = sum(duration for operation, duration in by_stage.items()
                     if operation.startswith("grouped_gemm_")) / 1e6
    report["iterations"].append({"T": t, "iteration": index,
        "gpu_span_ms": (end - start) / 1e6,
        "gpu_activity_ms": sum(by_stage.values()) / 1e6,
        "grouped_gemm_ms": grouped_ms,
        "unoccupied_or_overhead_ms": ((end - start) - sum(by_stage.values())) / 1e6,
        "stages_ms": {name: duration / 1e6 for name, duration in by_stage.items()}})
for t in sorted({key[0] for key in calls}):
    items = [item for item in report["iterations"] if item["T"] == t]
    report["median_by_shape"][str(t)] = {
        key: statistics.median(item[key] for item in items)
        for key in ("gpu_span_ms", "gpu_activity_ms", "grouped_gemm_ms",
                    "unoccupied_or_overhead_ms")}
(run / "breakdown.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report["median_by_shape"], indent=2))
