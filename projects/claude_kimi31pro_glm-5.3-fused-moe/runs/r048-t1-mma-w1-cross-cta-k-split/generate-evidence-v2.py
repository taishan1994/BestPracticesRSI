"""Fix v3 raw log hash field; preserve v1 and use a new R048 producer log."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
manifest_path = run / "evidence-manifest-v1.json"
producer_log = run / "evidence-generator-v2.log"
producer_launcher = run / "evidence-generator-v1.log.launcher.json"
assert not manifest_path.exists()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


raw = json.loads((run / "probe-v1.json").read_text())
profile = json.loads((run / "profile-analysis-v1.json").read_text())
build = json.loads((run / "probe-build-result-v1.json").read_text())
unit = json.loads((run / "unit-v4-result.json").read_text())
sources = json.loads((run / "source-audit-v5.json").read_text())
sass = json.loads((run / "sass-analysis-unit-v4.json").read_text())
diagnosis = (run / "diagnosis-after.md").read_text()

assert raw["kind"] == "t1_bf16_mma_w1_cross_cta_split_probe"
assert raw["variant"] == "mma8w1ksplit2" and raw["passed"] is False
assert raw["status"] == "completed"
assert raw["device_uuid"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
records = raw["correctness_records"]
assert len(records) == 18
assert all(item["passed"] and item["finite"] and item["bad_elements"] == 0
           for item in records)
assert len({(item["implementation"], item["seed"], item["case"])
            for item in records}) == 18
probe_records = [item for item in records if item["implementation"] == "gemv"]
assert len(probe_records) == 9
assert raw["timing"]["H16_numeric_passed"]
assert not raw["timing"]["H16_speed_passed"]
assert raw["timing"]["valid_rounds"] == raw["timing"]["paired_rounds"] == 5
assert len(raw["rounds"]) == 5
assert all(item["valid"] and item["before"] == item["after"] == [2272, 12481]
           for item in raw["rounds"])
for item in raw["rounds"]:
    assert set(item["measurements"]) == {"c010", "gemv"}
    for measurement in item["measurements"].values():
        assert len(measurement["samples"]) == 15
        assert all(math.isfinite(value) and value > 0
                   for value in measurement["samples"])
sample_count = sum(len(measurement["samples"])
                   for item in raw["rounds"]
                   for measurement in item["measurements"].values())
assert sample_count == 150
assert raw["timing"]["gemv_over_baseline_time_ratio"] > 0.90
assert raw["timing"]["gemv_median_ms"] > 0.350

# Resolve the successful source chain to exact frozen and canonical bytes.
assert sources["version"] == 5 and sources["workspace_bytes"] == 405504
assert raw["cuda_sha256"] == sources["cuda_sha256"] == sha(
    tools / "t1_packed_mma_w1_split_probe.cu") == sha(run / "cuda-source-v3.cu")
assert raw["source_sha256"] == sources["driver_sha256"] == sha(
    tools / "t1_packed_mma_w1_split_probe.py") == sha(run / "driver-source-v2.py")
assert sources["unit_sha256"] == sha(
    root / "tests/test_t1_mma_w1_split_probe.py") == sha(run / "unit-source-v4.py")
assert sha(run / "driver-source-v1.py") == sha(run / "driver-source-v2.py")
assert not (run / "source-audit-v6.json").exists()
assert sources["tolerance_or_reference_changed"] is False
assert sources["k_routes_gemm_shared_expert_reduced"] is False

# Preserve the actual failing units, not just the final unit's success.
unit_failures = []
for version, fixture, seconds in (
        (1, "unit-attempt-v1.py", 50.395),
        (2, "unit-attempt-v2.py", 52.745),
        (3, "unit-attempt-v3.py", 52.959)):
    result = json.loads((run / f"unit-v{version}-result.json").read_text())
    launcher = json.loads((run / f"unit-v{version}.log.launcher.json").read_text())
    assert result.get("exit_code", 1) == launcher["exit_code"] == 1
    assert result["test_count"] == 1 and result["h20b"] == "not_evaluated"
    assert result["official_correctness_cases_run"] == 0
    assert result["paired_timing_samples"] == 0
    log = run / f"unit-v{version}.log"
    expected_log_hash = (sha(log) if version == 2 else
                         result["raw_log_sha256"] if version == 3 else
                         result["unit_log_sha256"])
    assert sha(log) == expected_log_hash
    assert f"Ran 1 test in {seconds:.3f}s" in log.read_text()
    assert (run / fixture).is_file()
    for artifact in (result["object"], result["shared_object"]):
        path = run / artifact["path"]
        assert sha(path) == artifact["sha256"]
        assert path.stat().st_size == artifact["bytes"]
    unit_failures.append(result)
assert unit_failures[0]["partial_values_compared_before_error"] == 0
assert unit_failures[1]["observed_max_abs_diff"] == 0.08972601592540741
assert unit_failures[1]["kernel_numerical_pass_or_fail_established"] is False
assert unit_failures[2]["full_hidden_down_output_checks"] == 0
assert unit_failures[2]["source_sha256"] == sources["unit_v3_faulty_cuda_sha256"]

unit_launcher = json.loads((run / "unit-v4.log.launcher.json").read_text())
unit_log = (run / "unit-v4.log").read_text()
assert unit_launcher["exit_code"] == unit["exit_code"] == 0
assert unit["test_count"] == 1 and unit["skip"] is False
assert unit["seconds"] == 51.819 and "Ran 1 test in 51.819s" in unit_log
assert "\nOK\n" in unit_log and "skipped=" not in unit_log
assert sha(run / "unit-v4.log") == unit["unit_log_sha256"]

# Binary whole-file hashes differ; compare complete SASS, not whole-object equality.
for artifact, kind in ((build["object"], "object"),
                       (build["shared_object"], "shared_object")):
    path = run / artifact["path"]
    assert path.is_file()
    assert sha(path) == artifact["sha256"]
    assert path.stat().st_size == artifact["bytes"]
    assert artifact["sha256"] in diagnosis if kind == "object" else True
for entry, relative in (
        ({"sha256": unit["object_sha256"], "bytes": unit["object_bytes"]}, unit["object"]),
        ({"sha256": unit["shared_object_sha256"], "bytes": unit["shared_object_bytes"]},
         unit["shared_object"])):
    path = run / relative
    assert sha(path) == entry["sha256"]
    assert path.stat().st_size == entry["bytes"]
assert build["object_matches_passed_unit_v4"] is False
assert build["shared_object_matches_passed_unit_v4"] is False
assert build["sass_matches_passed_unit_v4"] is True
assert build["raw_probe_sha256"] == sha(run / "probe-v1.json")
assert build["raw_probe_log_sha256"] == sha(run / "probe-v1.log")
assert sha(run / "sass-probe-v1.txt") == build["main_sass_sha256"]
assert build["main_sass_sha256"] == sha(run / "sass-unit-v4.txt") == unit["sass_sha256"]
assert build["candidate_creation_allowed"] is False
assert sass["analysis_version"] == 2 and sass["independent_chain_count"] == 1
assert sass["source_sha256"] == sha(run / "analyze-unit-v4-sass-v2.py")
assert sass["loop_chain"]["straight_line_hmma_chain"] == [0, 1, 2, 3]
assert sass["loop_chain"]["loop_carried_c_producer"] == 3
assert sass["loop_chain"]["loop_carried_c_consumer"] == 0
assert sass["loop_chain"]["cross_iteration_chain"] == [3, 0, 1, 2]
assert sass["loop_chain"]["all_four_unrolled_hmma_instructions_covered"] is True
assert sass["w1_partial_store_present"] and sass["finish_has_no_mma"]
assert json.loads((run / "sass-analysis-guard-v1.json").read_text())["official_timing_samples"] == 0

assert json.loads((run / "probe-v1.log.launcher.json").read_text())["exit_code"] == 1
assert json.loads((run / "nsys-v1.log.launcher.json").read_text())["exit_code"] == 0
assert json.loads((run / "profile-analysis-v1.log.launcher.json").read_text())["exit_code"] == 0
assert profile["capture_call_count"] == 10
assert profile["captured_kernel_count_by_kind"] == {
    "l2_flush": 10, "w1_mma": 10, "w1_finish": 10, "w2_mma": 10, "combine": 10}
assert profile["kernel_launch_resources"]["w1_mma"] == {
    "grid": [576, 2, 1], "block": [256, 1, 1], "registers_per_thread": 44}
assert profile["kernel_launch_resources"]["w1_finish"] == {
    "grid": [9, 1, 1], "block": [256, 1, 1], "registers_per_thread": 38}
assert profile["kernel_launch_resources"]["w2_mma"] == {
    "grid": [576, 1, 1], "block": [256, 1, 1], "registers_per_thread": 40}
assert profile["kernel_launch_resources"]["combine"] == {
    "grid": [1, 1, 1], "block": [256, 1, 1], "registers_per_thread": 37}
for call in profile["per_call_target_kernel_samples"]:
    assert [item["kind"] for item in call["kernel_records"]] == [
        "w1_mma", "w1_finish", "w2_mma", "combine"]
    assert len(call["inter_kernel_gaps_ns"]) == 3
assert profile["clock_before_after_all_equal"]
assert all(item["before"] == item["after"] == [2280, 12481]
           for item in profile["clock_samples"])
assert profile["source_hashes"]["nsys-phase-v1.sqlite"] == sha(run / "nsys-phase-v1.sqlite")
assert profile["analysis_script_sha256"] == sha(run / "parse-profile-v1.py")
assert profile["phase_driver_sha256"] == sha(tools / "t1_mma_w1_split_phase_profile.py")
assert profile["sqlite_provenance"]["source"] == "automatic_export_by_nsys_profile_stats_true"
assert profile["sqlite_provenance"]["explicit_export_executed"] is False
assert not (run / "nsys-export-v1.log").exists()
assert not (run / "nsys-export-v1.log.launcher.json").exists()
nsys_log = (run / "nsys-v1.log").read_text()
assert "Generated:\n" in nsys_log
assert "does not contain GPU memory data" in nsys_log

# Revalidate the preceding probe evidence and leave its files unchanged.
previous_run = run.parent / "r047-t1-mma-interleaved-accum"
previous_manifest_path = previous_run / "evidence-manifest-v1.json"
previous_manifest = json.loads(previous_manifest_path.read_text())
for relative, info in previous_manifest["files"].items():
    path = root / relative
    assert path.is_file(), relative
    assert path.stat().st_size == info["bytes"], relative
    assert sha(path) == info["sha256"], relative

trajectory_path = project / "observability/trajectory.json"
trajectory = json.loads(trajectory_path.read_text())
trajectory_ids = [
    point["id"] for track in trajectory["tracks"]
    for point in track["points"] if point is not None]
expected_official_points = [
    "round-000-c001-official-baseline-01",
    "round-010-c004-official-measured-01",
    "round-024-c008-official-measured-01",
    "round-027-c010-device-groups-01",
]
assert trajectory_ids == expected_official_points

# Enumerate the closed R048 inventory plus canonical sources and official configuration.
paths = []
for path in sorted(run.rglob("*")):
    if not path.is_file() or "__pycache__" in path.parts:
        continue
    if path in (manifest_path, producer_log, producer_launcher):
        continue
    paths.append(path)
external_paths = [
    tools / "t1_packed_mma_w1_split_probe.cu",
    tools / "t1_packed_mma_w1_split_probe.py",
    root / "tests/test_t1_mma_w1_split_probe.py",
    tools / "t1_mma_w1_split_phase_profile.py",
    tools / "t1_packed_mma_probe.cu",
    tools / "t1_packed_gemv_probe.py",
    trajectory_path,
    previous_manifest_path,
]
problem = project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"
external_paths.extend(
    path for path in sorted(problem.rglob("*"))
    if path.is_file() and "__pycache__" not in path.parts)
paths.extend(external_paths)
paths = list(dict.fromkeys(path.resolve() for path in paths))
assert all(path.is_file() for path in paths)
files = {
    str(path.relative_to(root)): {"bytes": path.stat().st_size, "sha256": sha(path)}
    for path in paths}
required = [
    "probe-v1.json", "probe-v1.log", "probe-v1.log.launcher.json",
    "diagnosis-before.md", "diagnosis-after.md", "probe-build-result-v1.json",
    "profile-analysis-v1.json", "profile-analysis-v1.log",
    "profile-analysis-v1.log.launcher.json", "phase-nsys-v1.json",
    "nsys-v1.log", "nsys-v1.log.launcher.json", "nsys-phase-v1.nsys-rep",
    "nsys-phase-v1.sqlite", "parse-profile-v1.py", "export-profile-v1.py",
    "sass-probe-v1.txt", "sass-unit-v4.txt", "sass-analysis-unit-v4.json",
    "sass-analysis-guard-v1.json", "unit-v4-result.json", "unit-v4.log",
    "unit-v1.log", "unit-v2.log", "unit-v3.log", "cuda-attempt-v3.cuda.o",
    "cuda-attempt-v3.so", "source-audit-v5.json", "repair-driver-v1.py",
]
assert all((run / name).relative_to(root).as_posix() in files for name in required)

max_diff = {
    case: max(item["max_abs_diff"] for item in probe_records if item["case"] == case)
    for case in sorted({item["case"] for item in probe_records})}
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "round": 48,
    "id": "round-048-t1-mma-w1-cross-cta-k-split-01",
    "status": "failed_h20b_closed_probe_not_project",
    "passed": False,
    "decision": "H20a passed; both H20b relative and absolute speed conditions failed. No C011, native54, memcheck, nine audits, official six-shape score or new official trajectory point.",
    "numeric_gate": {
        "passed": True,
        "scope": "T=1 C010/R048 versus Torch reference for three seeds and three cases: 18 records, not native54",
        "record_count": len(records),
        "r048_record_count": len(probe_records),
        "r048_max_abs_diff_by_case": max_diff,
        "official_case_tolerances_retained": True,
        "unit_is_not_h20a": True,
    },
    "engineering_unit": {
        "passed": True, "test_count": 1, "seconds": 51.819,
        "exit_code": 0, "skipped": False,
        "failed_unit_attempts": unit_failures,
        "failed_units_are_not_formal_h20a_or_h20b": True,
    },
    "speed_gate": {
        "timing": raw["timing"],
        "required_ratio_max": 0.90,
        "required_probe_median_ms_max": 0.350,
        "ratio_passed": False,
        "absolute_passed": False,
        "ratio_excess": raw["timing"]["gemv_over_baseline_time_ratio"] - 0.90,
        "absolute_gate_excess_ms": raw["timing"]["gemv_median_ms"] - 0.350,
        "valid_pairs": 5, "paired_rounds": 5,
        "all_formal_paired_rounds_and_all_150_samples": raw["rounds"],
        "raw_timing_sample_count": sample_count,
        "launcher_exit_code": 1,
        "legacy_h16_json_keys_mean_h20": True,
        "r047_or_other_clock_window_comparison_claimed": False,
    },
    "profile": {
        "artifact": "profile-analysis-v1.json",
        "scope": "Separate NSYS kernel diagnostic; not formal timing, hardware counters or an official score",
        "call_count": 10,
        "kernel_counts": profile["captured_kernel_count_by_kind"],
        "kernel_summary": profile["kernel_summary"],
        "per_call_target_kernel_span_ns": profile["per_call_target_kernel_span_ns"],
        "per_call_sum_target_kernel_duration_ns": profile["per_call_sum_target_kernel_duration_ns"],
        "clocks": profile["clock_samples"],
        "parser_sha256": profile["analysis_script_sha256"],
        "sqlite_provenance": profile["sqlite_provenance"],
        "preflight_export_stop_has_no_standalone_log": True,
        "counter_evidence": profile["memory_counter_permission"],
    },
    "compiled_sass": {
        "analysis": sass,
        "complete_unit_probe_sass_equal": True,
        "whole_object_or_shared_object_equal": False,
    },
    "build": build,
    "official_peak_fraction_for_this_round": None,
    "official_best_peak_fraction": 0.0967,
    "official_trajectory_points": trajectory_ids,
    "score_claimed": False,
    "candidate_created": False,
    "native_54_completed": False,
    "memcheck_completed": False,
    "nine_audit_completed": False,
    "six_shape_official_evaluation_completed": False,
    "other_models_or_website_optimization_traces_used": False,
    "knowledge_cards_used": [],
    "prior_r047_evidence": {
        "manifest_path": str(previous_manifest_path.relative_to(root)),
        "manifest_sha256": sha(previous_manifest_path),
        "files_revalidated_for_same_bytes_and_hash": len(previous_manifest["files"]),
    },
    "input_inventory_note": "All closed regular files in this R048 run except Python cache and this manifest's live producer log/sidecar, plus required canonical sources and official problem configuration. Build directories, failed attempt sources and objects, helpers and raw profile files remain included. Terminal-only helper stops are described in diagnosis-after rather than represented as nonexistent raw logs.",
    "files": files,
}
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({
    "round": manifest["round"],
    "manifest": str(manifest_path),
    "bytes": manifest_path.stat().st_size,
    "sha256": sha(manifest_path),
    "file_entries": len(files),
    "raw_timing_sample_count": sample_count,
    "numeric_records": len(records),
    "valid_pairs": 5,
    "ratio": raw["timing"]["gemv_over_baseline_time_ratio"],
    "median_ms": raw["timing"]["gemv_median_ms"],
    "official_peak_fraction": None,
    "prior_r047_files_revalidated": len(previous_manifest["files"]),
    "passed": False,
}, indent=2))
