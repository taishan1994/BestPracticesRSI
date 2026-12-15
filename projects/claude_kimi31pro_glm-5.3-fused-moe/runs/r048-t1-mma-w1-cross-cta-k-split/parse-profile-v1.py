"""Extract actual four-kernel timing/grid facts from the frozen R048 NSYS trace."""
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
formal = json.loads((run / "probe-v1.json").read_text())
phase = json.loads((run / "phase-nsys-v1.json").read_text())
launcher = json.loads((run / "nsys-v1.log.launcher.json").read_text())
profile_audit = json.loads((run / "profile-source-audit-v1.json").read_text())
nsys_log = (run / "nsys-v1.log").read_text()
export_helper = run / "export-profile-v1.py"
trace_path = run / "nsys-phase-v1.sqlite"
report_path = run / "profile-analysis-v1.json"
assert not report_path.exists()
assert launcher["exit_code"] == 0
assert launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == phase["device_uuid"]
assert launcher["log"] == str(run / "nsys-v1.log")
assert phase["status"] == "completed" and len(phase["phase_samples"]) == 10
# NSYS --stats=true already exported SQLite. The separate export helper
# stopped before run_logged.py, and must not overwrite that trace.
assert "Generated:\n" in nsys_log
generated = [line.strip() for line in nsys_log.rsplit("Generated:\n", 1)[1].splitlines() if line.strip()]
assert generated == [str(run / "nsys-phase-v1.nsys-rep"), str(trace_path)]
assert not (run / "nsys-export-v1.log").exists()
assert not (run / "nsys-export-v1.log.launcher.json").exists()
export_source = export_helper.read_text()
assert "assert not (run / \"nsys-phase-v1.sqlite\").exists()" in export_source
assert "runpy.run_path(str(tools / \"run_logged.py\")" in export_source
sqlite_provenance = {
    "source": "automatic_export_by_nsys_profile_stats_true",
    "raw_nsys_log_generated_entries": generated,
    "explicit_export_executed": False,
    "export_preflight_status": "stopped_before_run_logged_by_existing_sqlite_guard",
    "export_helper_sha256": hashlib.sha256(export_source.encode()).hexdigest(),
    "export_helper_not_reexecuted": True,
    "sqlite_open_mode": "read-only URI",
    "sqlite_overwritten_by_analysis": False,
    "gpu_memory_stats_skipped": "does not contain GPU memory data",
    "skipped_stats_are_not_zero_traffic": True,
}
assert len(formal["correctness_records"]) == 18
assert all(item["passed"] and item["finite"] and item["bad_elements"] == 0
           for item in formal["correctness_records"])
assert phase["guard"]["passed"] and phase["guard"]["finite"] and phase["guard"]["bad_elements"] == 0
assert formal["cuda_sha256"] == phase["probe_source_sha256"]
assert formal["source_sha256"] == phase["probe_driver_sha256"]
assert phase["profile_driver_sha256"] == profile_audit["generated_sha256"]
assert profile_audit["formal_raw_sha256"] == hashlib.sha256((run / "probe-v1.json").read_bytes()).hexdigest()
assert trace_path.is_file() and (run / "nsys-phase-v1.nsys-rep").is_file()
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
raw_names = ("nsys-v1.log", "phase-nsys-v1.json", "nsys-phase-v1.nsys-rep", "nsys-phase-v1.sqlite")
raw_hashes_before = {name: sha(run / name) for name in raw_names}
connection = sqlite3.connect("file:" + str(trace_path) + "?mode=ro", uri=True)
strings = dict(connection.execute("select id, value from StringIds"))
columns = [row[1] for row in connection.execute(
    "pragma table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")]
name_column = "nameId" if "nameId" in columns else "name"
kernel_rows = {}
for row in connection.execute(
        "select correlationId,start,end,streamId,demangledName,shortName,"
        "gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread "
        "from CUPTI_ACTIVITY_KIND_KERNEL"):
    correlation, start, end, stream, name, short_name = row[:6]
    grid_x, grid_y, grid_z, block_x, block_y, block_z, registers = row[6:]
    assert correlation not in kernel_rows, "Correlation IDs must be unique"
    demangled = strings[name]
    if "mma_kernel<(bool)1>" in demangled:
        kind = "w1_mma"
    elif "::w1_finish(" in demangled:
        kind = "w1_finish"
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
        "grid": [grid_x, grid_y, grid_z], "block": [block_x, block_y, block_z],
        "registers_per_thread": registers,
    }
ranges = list(connection.execute(
    "select start,end,globalTid,text from NVTX_EVENTS "
    "where text='r048-forward' order by start"))
assert len(ranges) == 10, f"Unexpected NVTX count: {len(ranges)}"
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
    assert [item["kind"] for item in records] == ["w1_mma", "w1_finish", "w2_mma", "combine"], (
        f"Unexpected target kernel sequence in call {index}: {[item['kind'] for item in records]}")
    assert [item["grid"] for item in records] == [
        [576, 2, 1], [9, 1, 1], [576, 1, 1], [1, 1, 1]]
    assert [item["block"] for item in records] == [
        [256, 1, 1], [256, 1, 1], [256, 1, 1], [256, 1, 1]]
    assert [item["registers_per_thread"] for item in records] == [44, 38, 40, 37]
    for left, right in zip(records, records[1:]):
        assert left["end_ns"] <= right["start_ns"]
    assert len({item["stream"] for item in records}) == 1
assert all(item["kind"] != "other" for item in kernel_rows.values())
assert len(kernel_rows) == 50, f"Unexpected total kernel count: {len(kernel_rows)}"
scoped_ids = {id(item) for call in calls for item in call["kernel_records"]}
assert sum(item["kind"] == "l2_flush" for item in kernel_rows.values()) == 10
assert not [item for item in kernel_rows.values()
            if item["kind"] != "l2_flush" and id(item) not in scoped_ids]


def summarize(values):
    return {"count": len(values), "min_ns": min(values), "median_ns": statistics.median(values),
            "max_ns": max(values), "mean_ns": statistics.mean(values),
            "population_stddev_ns": statistics.pstdev(values)}


summary = {}
for kind in ("w1_mma", "w1_finish", "w2_mma", "combine"):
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
summary["w1_mma"]["fp32_partial_store_bytes_per_call"] = 294912
summary["w1_finish"]["declared_partial_read_and_bf16_hidden_write_bytes_per_call"] = 294912 + 36864
for call in calls:
    records = call["kernel_records"]
    call["sum_target_kernel_duration_ns"] = sum(item["duration_ns"] for item in records)
    call["target_kernel_span_ns"] = records[-1]["end_ns"] - records[0]["start_ns"]
    call["inter_kernel_gaps_ns"] = [right["start_ns"] - left["end_ns"]
                                     for left, right in zip(records, records[1:])]
report = {
    "scope": "R048 NSYS four-kernel diagnostic; not H20b timing, DRAM counters, native54 or an official score",
    "analysis_method": "Correlate CUDA runtime launches inside ten r048-forward NVTX ranges with GPU kernel rows by correlationId",
    "source_hashes": {name: sha(run / name) for name in (
        "nsys-v1.log", "nsys-v1.log.launcher.json", "phase-nsys-v1.json",
        "nsys-phase-v1.nsys-rep", "nsys-phase-v1.sqlite")},
    "sqlite_provenance": sqlite_provenance,
    "phase_driver_path": str(tools / "t1_mma_w1_split_phase_profile.py"),
    "phase_driver_sha256": phase["profile_driver_sha256"],
    "analysis_script_sha256": sha(Path(__file__)),
    "profile_source_sha256": phase["probe_source_sha256"],
    "profile_driver_sha256": phase["probe_driver_sha256"],
    "profile_analysis_driver_sha256": phase["profile_driver_sha256"],
    "device_uuid": phase["device_uuid"], "capture_call_count": len(calls),
    "captured_kernel_count_by_kind": {kind: sum(item["kind"] == kind for item in kernel_rows.values())
                                      for kind in ("l2_flush", "w1_mma", "w1_finish", "w2_mma", "combine")},
    "kernel_launch_resources": {kind: {key: next(item[key] for call in calls for item in call["kernel_records"]
                                                   if item["kind"] == kind)
                                       for key in ("grid", "block", "registers_per_thread")}
                                for kind in ("w1_mma", "w1_finish", "w2_mma", "combine")},
    "kernel_summary": summary,
    "per_call_target_kernel_samples": calls,
    "all_kernel_records": list(kernel_rows.values()),
    "per_call_sum_target_kernel_duration_ns": summarize([call["sum_target_kernel_duration_ns"] for call in calls]),
    "per_call_target_kernel_span_ns": summarize([call["target_kernel_span_ns"] for call in calls]),
    "clock_samples": phase["phase_samples"],
    "clock_before_after_all_equal": all(sample["before"] is not None and sample["before"] == sample["after"]
                                       for sample in phase["phase_samples"]),
    "clock_locking_claimed": False,
    "formal_pair_clocks_sm_mhz": sorted({item["before"][0] for item in formal["rounds"] if item["valid"]}),
    "formal_pair_context": {
        "baseline_median_ms": formal["timing"]["c010_median_ms"],
        "r048_median_ms": formal["timing"]["gemv_median_ms"],
        "time_ratio": formal["timing"]["gemv_over_baseline_time_ratio"],
        "valid_round_count": formal["timing"]["valid_rounds"],
        "absolute_gate_ms": 0.350,
        "formal_speed_gate_passed": formal["timing"]["H16_speed_passed"],
    },
    "clock_window_warning": "Do not substitute these diagnostic durations for formal medians or combine them with another round's clocks.",
    "memory_counter_permission": "R046 NCU returned ERR_NVGPUCTRPERM on this physical GPU; R048 did not obtain hardware counters. Logical selected-weight bytes and partial bytes are source-derived, not actual DRAM traffic or cache counters.",
    "limits": "No measured stall, cache-hit, active-occupancy, DRAM bandwidth or MFU claim. NVTX CPU ranges end before asynchronous GPU completion and do not equal CUDA-event elapsed time. Runtime grids and registers are observed kernel-launch records, not occupancy utilization measurements.",
}
report_path.write_text(json.dumps(report, indent=2) + "\n")
connection.close()
assert {name: sha(run / name) for name in raw_names} == raw_hashes_before
print(json.dumps({key: report[key] for key in (
    "capture_call_count", "captured_kernel_count_by_kind", "kernel_launch_resources",
    "kernel_summary", "per_call_sum_target_kernel_duration_ns", "per_call_target_kernel_span_ns",
    "clock_before_after_all_equal", "formal_pair_context", "analysis_script_sha256")}, indent=2))
