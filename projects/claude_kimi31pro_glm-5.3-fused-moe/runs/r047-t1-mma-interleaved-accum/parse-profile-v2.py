"""Extract only kernel timing/resource facts from the frozen R047 NSYS trace."""
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics


run = Path(__file__).resolve().parent
formal = json.loads((run / "probe-v1.json").read_text())
phase_path = run / "phase-nsys-v1.json"
trace_path = run / "nsys-phase-v1.sqlite"
report_path = run / "profile-analysis-v2.json"
phase = json.loads(phase_path.read_text())
launcher = json.loads((run / "nsys-v1.log.launcher.json").read_text())
assert launcher["exit_code"] == 0 and phase["status"] == "completed"
assert len(formal["correctness_records"]) == 18
assert all(item["passed"] and item["finite"] for item in formal["correctness_records"])
assert not formal["passed"]
assert phase["profile_calls"] == 10 and len(phase["phase_samples"]) == 10
assert phase["guard"]["passed"]
assert phase["guard"]["finite"] and phase["guard"]["bad_elements"] == 0
assert phase["probe_source_sha256"] == "c1ccfa8bbc61d7e4cad1605ced7611d15cccdd47b4980f776072ce6518164575"
assert phase["probe_driver_sha256"] == "b5419779584f641c697d7e60046a7acfeb457df2b02b5df011a303ef06292f53"
assert not report_path.exists(), "Do not overwrite prior diagnostic analyses"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


connection = sqlite3.connect("file:" + str(trace_path) + "?mode=ro", uri=True)
strings = dict(connection.execute("select id, value from StringIds"))
columns = [row[1] for row in connection.execute(
    "pragma table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")]
name_column = "nameId" if "nameId" in columns else "name"
kernel_rows = {}
for row in connection.execute(
        "select correlationId,start,end,streamId,demangledName,shortName,"
        "gridX,blockX,registersPerThread from CUPTI_ACTIVITY_KIND_KERNEL"):
    correlation, start, end, stream, name, short_name, grid, block, registers = row
    assert correlation not in kernel_rows, "Correlation IDs must be unique"
    demangled = strings[name]
    if "mma_kernel<(bool)1>" in demangled:
        kind = "w1_mma"
    elif "mma_kernel<(bool)0>" in demangled:
        kind = "w2_mma"
    elif "::combine_one(" in demangled:
        kind = "combine"
    elif "::FillFunctor<" in demangled:
        kind = "l2_flush"
    else:
        kind = "other"
    kernel_rows[correlation] = {
        "kind": kind, "start_ns": start, "end_ns": end,
        "duration_ns": end - start, "stream": stream,
        "demangled_name": demangled, "short_name": strings[short_name],
        "grid_x": grid, "block_x": block, "registers_per_thread": registers,
    }

ranges = list(connection.execute(
    "select start,end,globalTid,text from NVTX_EVENTS "
    "where text='r047-forward' order by start"))
assert len(ranges) == 10, "Capture must contain ten marked target forwards"
calls = []
for index, (range_start, range_end, thread, text) in enumerate(ranges):
    assert range_start <= range_end
    calls.append({"index": index, "nvtx_start_ns": range_start,
                  "nvtx_end_ns": range_end, "kernel_records": []})
    correlations = list(connection.execute(
        f"select correlationId,{name_column} from CUPTI_ACTIVITY_KIND_RUNTIME "
        "where globalTid=? and start>=? and end<=? order by start",
        (thread, range_start, range_end)))
    for correlation, api_name_id in correlations:
        record = kernel_rows.get(correlation)
        if record is not None:
            calls[-1]["kernel_records"].append(record)
    records = calls[-1]["kernel_records"]
    assert [item["kind"] for item in records] == ["w1_mma", "w2_mma", "combine"], (
        f"Unexpected target kernel sequence in call {index}: "
        f"{[item['kind'] for item in records]}")
    assert all(item["grid_x"] == 576 and item["block_x"] == 256
               for item in records[:2])
    assert records[2]["grid_x"] == 1 and records[2]["block_x"] == 256
    assert records[0]["registers_per_thread"] == 42
    assert records[1]["registers_per_thread"] == 40
    assert records[2]["registers_per_thread"] == 37
    for left, right in zip(records, records[1:]):
        assert left["end_ns"] <= right["start_ns"]
    assert len({item["stream"] for item in records}) == 1

assert all(item["kind"] != "other" for item in kernel_rows.values())
assert len(kernel_rows) == 40, "Unexpected global kernel count in capture"
assert sum(item["kind"] == "l2_flush" for item in kernel_rows.values()) == 10
scoped_ids = {id(item) for call in calls for item in call["kernel_records"]}
assert sum(item["kind"] != "l2_flush" for item in kernel_rows.values()
           if id(item) not in scoped_ids) == 0


def summarize(values):
    return {"count": len(values), "min_ns": min(values), "median_ns": statistics.median(values),
            "max_ns": max(values), "mean_ns": statistics.mean(values),
            "population_stddev_ns": statistics.pstdev(values)}


summary = {}
for kind in ("w1_mma", "w2_mma", "combine"):
    values = [item["duration_ns"] for call in calls for item in call["kernel_records"]
              if item["kind"] == kind]
    assert len(values) == 10
    summary[kind] = summarize(values)
    summary[kind]["duration_samples_ns"] = values
    summary[kind]["logical_selected_weight_bytes_per_call"] = (
        9 * 4096 * 4096 * 2 if kind == "w1_mma" else
        9 * 2048 * 4096 * 2 if kind == "w2_mma" else 0)
    summary[kind]["logical_bytes_per_median_second"] = (
        summary[kind]["logical_selected_weight_bytes_per_call"]
        / (summary[kind]["median_ns"] * 1e-9) if summary[kind]["median_ns"] else None)
    summary[kind]["logical_rate_is_not_a_dram_counter"] = True

for call in calls:
    records = call["kernel_records"]
    call["sum_target_kernel_duration_ns"] = sum(item["duration_ns"] for item in records)
    call["target_kernel_span_ns"] = records[-1]["end_ns"] - records[0]["start_ns"]
    call["inter_kernel_gaps_ns"] = [right["start_ns"] - left["end_ns"]
                                     for left, right in zip(records, records[1:])]

report = {
    "scope": "R047 NSYS per-call diagnostic; not H19b timing, DRAM counters, or an official score",
    "analysis_method": "Correlate CUDA runtime launches with each of ten r047-forward NVTX ranges, then join the GPU kernel records by correlationId",
    "source_hashes": {name: sha(run / name) for name in (
        "nsys-v1.log", "nsys-v1.log.launcher.json", "phase-nsys-v1.json",
        "nsys-phase-v1.nsys-rep", "nsys-phase-v1.sqlite")},
    "analysis_script_sha256": sha(Path(__file__)),
    "profile_source_sha256": phase["probe_source_sha256"],
    "profile_driver_sha256": phase["probe_driver_sha256"],
    "profile_analysis_driver_sha256": phase["profile_driver_sha256"],
    "device_uuid": phase["device_uuid"],
    "capture_call_count": len(calls),
    "captured_kernel_count_by_kind": {kind: sum(
        item["kind"] == kind for item in kernel_rows.values())
        for kind in ("l2_flush", "w1_mma", "w2_mma", "combine")},
    "kernel_launch_resources": {
        kind: {key: next(item[key] for call in calls for item in call["kernel_records"]
                         if item["kind"] == kind)
               for key in ("grid_x", "block_x", "registers_per_thread")}
        for kind in ("w1_mma", "w2_mma", "combine")},
    "kernel_summary": summary,
    "per_call_target_kernel_samples": [
        {**{key: value for key, value in call.items() if key != "kernel_records"},
         "kernel_durations_ns": [item["duration_ns"] for item in call["kernel_records"]],
         "kernel_start_ns": [item["start_ns"] for item in call["kernel_records"]],
         "kernel_end_ns": [item["end_ns"] for item in call["kernel_records"]]}
        for call in calls],
    "per_call_sum_target_kernel_duration_ns": summarize([
        call["sum_target_kernel_duration_ns"] for call in calls]),
    "per_call_target_kernel_span_ns": summarize([
        call["target_kernel_span_ns"] for call in calls]),
    "clock_samples": phase["phase_samples"],
    "clock_before_after_all_equal": all(
        sample["before"] == sample["after"] for sample in phase["phase_samples"]),
    "formal_pair_clocks_sm_mhz": sorted({
        item["before"][0] for item in formal["rounds"] if item["valid"]
    }),
    "profile_clock_change_warning": "Use the per-call clocks saved in this report. They need not match any formal paired round. Never substitute these durations for the formal median or derive an official score from this capture.",
    "formal_pair_context": {
        "baseline_median_ms": formal["timing"]["c010_median_ms"],
        "r047_median_ms": formal["timing"]["gemv_median_ms"],
        "time_ratio": formal["timing"]["gemv_over_baseline_time_ratio"],
        "valid_round_count": formal["timing"]["valid_rounds"],
        "absolute_gate_ms": 0.350,
        "absolute_gate_passed": False,
    },
    "memory_counter_permission": "R046 NCU returned ERR_NVGPUCTRPERM on this physical GPU; R047 did not obtain hardware counters. Logical selected-weight byte rates here are source-derived minima, not actual DRAM traffic or cache hit rates.",
    "limits": "This capture does not prove stalls, bandwidth saturation, occupancy utilization, MFU, or the complete host-side overhead. The NVTX CPU range ends before asynchronous GPU completion, so do not equate its duration with the CUDA-event forward time. R047/W1 has a different FP32 summation order, so bitwise equality with C010 is informational, not a gate.",
}
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({key: report[key] for key in (
    "capture_call_count", "captured_kernel_count_by_kind", "kernel_summary",
    "per_call_sum_target_kernel_duration_ns", "per_call_target_kernel_span_ns",
    "clock_before_after_all_equal", "analysis_script_sha256")}, indent=2))
