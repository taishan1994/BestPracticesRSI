"""Finalize R047 evidence without changing raw measurements or prior evidence."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math


run = Path(__file__).resolve().parent
root = Path(__file__).resolve().parents[4]
project = root / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE"
tools = project / "benchmarks/tools"
manifest_path = run / "evidence-manifest-v1.json"
producer_log = run / "evidence-generator-v1.log"
producer_launcher = run / "evidence-generator-v1.log.launcher.json"
assert not manifest_path.exists()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


raw = json.loads((run / "probe-v1.json").read_text())
profile = json.loads((run / "profile-analysis-v2.json").read_text())
build = json.loads((run / "probe-build-result-v1.json").read_text())
unit = json.loads((run / "unit-v2-result.json").read_text())
sources = json.loads((run / "source-audit-v1.json").read_text())
parse_repair = json.loads((run / "parser-source-audit-v2.json").read_text())
diagnosis = (run / "diagnosis-after.md").read_text()

assert raw["kind"] == "t1_bf16_mma_interleaved_accum_probe"
assert raw["variant"] == "mma8ilp2" and raw["passed"] is False
assert raw["status"] == "completed"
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
assert raw["timing"]["valid_rounds"] == 4
assert raw["timing"]["paired_rounds"] == 5
assert len(raw["rounds"]) == 5
assert sum(item["valid"] for item in raw["rounds"]) == 4
assert all(item["valid"] == (item["before"] == item["after"])
           for item in raw["rounds"])
assert raw["rounds"][1]["before"] == [2362, 12481]
assert raw["rounds"][1]["after"] == [2392, 12481]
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
assert raw["timing"]["gemv_over_baseline_time_ratio"] <= 0.90
assert raw["timing"]["gemv_median_ms"] > 0.350

assert raw["cuda_sha256"] == sources["cuda_sha256"] == sha(tools / "t1_packed_mma_ilp2_probe.cu")
assert raw["source_sha256"] == sources["driver_sha256"] == sha(tools / "t1_packed_mma_ilp2_probe.py")
assert sources["unit_sha256"] == sha(root / "tests/test_t1_mma_fragment_ilp2_probe.py")
for artifact, kind in ((build["object"], "object"),
                       (build["shared_object"], "shared_object")):
    path = run / artifact["path"]
    assert path.is_file()
    assert sha(path) == artifact["sha256"]
    assert path.stat().st_size == artifact["bytes"]
    assert artifact["sha256"] in diagnosis
assert build["raw_probe_sha256"] == sha(run / "probe-v1.json")
assert build["raw_probe_log_sha256"] == sha(run / "probe-v1.log")
assert sha(run / "sass-probe-v1.txt") == build["main_sass_sha256"]
assert sha(run / "sass-probe-v1.txt") == sha(run / "sass-unit-v2.txt")
assert build["candidate_creation_allowed"] is False

unit_launcher = json.loads((run / "unit-v2.log.launcher.json").read_text())
unit_log = (run / "unit-v2.log").read_text()
assert unit_launcher["exit_code"] == 0
assert "Ran 1 test in 54.120s" in unit_log and "\nOK\n" in unit_log
assert "skipped=" not in unit_log
assert unit["test_count"] == 1 and unit["skip"] is False
prelaunch = json.loads((run / "prelaunch-stop-v1.json").read_text())
assert not (run / "unit-v1.log").exists()
assert not (run / "build-unit-v1").exists()

assert json.loads((run / "probe-v1.log.launcher.json").read_text())["exit_code"] == 1
assert json.loads((run / "nsys-v1.log.launcher.json").read_text())["exit_code"] == 0
assert json.loads((run / "profile-analysis-v1.log.launcher.json").read_text())["exit_code"] == 0
assert (run / "profile-analysis-v1.log").stat().st_size == 0
assert not (run / "profile-analysis-v1.json").exists()
assert parse_repair["previous_parser_output_exists"] is False
assert json.loads((run / "profile-analysis-v2.log.launcher.json").read_text())["exit_code"] == 0
assert profile["capture_call_count"] == 10
assert profile["captured_kernel_count_by_kind"] == {
    "l2_flush": 10, "w1_mma": 10, "w2_mma": 10, "combine": 10}
assert profile["kernel_launch_resources"]["w1_mma"]["registers_per_thread"] == 42
assert profile["clock_before_after_all_equal"]
assert all(item["before"] == item["after"] == [2272, 12481]
           for item in profile["clock_samples"])
assert profile["source_hashes"]["nsys-phase-v1.sqlite"] == sha(run / "nsys-phase-v1.sqlite")
assert profile["analysis_script_sha256"] == sha(run / "parse-profile-v2.py")

old_manifest_path = run.parent / "r046-t1-bf16-mma/evidence-manifest-v1.json"
old_manifest = json.loads(old_manifest_path.read_text())
for relative, info in old_manifest["files"].items():
    path = root / relative
    assert path.is_file(), relative
    assert path.stat().st_size == info["bytes"], relative
    assert sha(path) == info["sha256"], relative

trajectory_path = project / "observability/trajectory.json"
trajectory = json.loads(trajectory_path.read_text())
trajectory_ids = []
for track in trajectory.get("tracks", []):
    for point in track.get("points", []):
        point_id = point if isinstance(point, str) else point.get("id")
        if point_id:
            trajectory_ids.append(point_id)
assert trajectory_ids == [
    "round-000-c001-official-baseline-01",
    "round-010-c004-official-measured-01",
    "round-024-c008-official-measured-01",
    "round-027-c010-device-groups-01",
]

paths = []
for path in sorted(run.rglob("*")):
    if not path.is_file() or "__pycache__" in path.parts:
        continue
    if path in (manifest_path, producer_log, producer_launcher):
        continue
    paths.append(path)
external_paths = [
    tools / "t1_packed_mma_ilp2_probe.cu",
    tools / "t1_packed_mma_ilp2_probe.py",
    root / "tests/test_t1_mma_fragment_ilp2_probe.py",
    tools / "t1_mma_ilp2_phase_profile.py",
    tools / "t1_packed_mma_probe.cu",
    tools / "t1_packed_gemv_probe.py",
    tools / "int8_rb3_packed_stream_probe.py",
    trajectory_path,
    old_manifest_path,
]
problem = project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"
external_paths.extend(
    path for path in sorted(problem.rglob("*"))
    if path.is_file() and "__pycache__" not in path.parts
)
paths.extend(external_paths)
paths = list(dict.fromkeys(path.resolve() for path in paths))
assert all(path.is_file() for path in paths)
files = {
    str(path.relative_to(root)): {"bytes": path.stat().st_size, "sha256": sha(path)}
    for path in paths
}
required = [
    "probe-v1.json", "probe-v1.log", "probe-v1.log.launcher.json",
    "diagnosis-before.md", "diagnosis-after.md", "probe-build-result-v1.json",
    "profile-analysis-v2.json", "profile-analysis-v2.log",
    "profile-analysis-v2.log.launcher.json", "parser-source-audit-v2.json",
    "profile-analysis-v1.log", "profile-analysis-v1.log.launcher.json",
    "sass-probe-v1.txt", "sass-unit-v2.txt", "sass-analysis-unit-v2.json",
    "unit-v2-result.json", "prelaunch-stop-v1.json",
]
assert all(run.joinpath(name).relative_to(root).as_posix() in files
           for name in required)

max_diff = {
    case: max(item["max_abs_diff"] for item in probe_records if item["case"] == case)
    for case in sorted({item["case"] for item in probe_records})
}
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "round": 47,
    "id": "round-047-t1-mma-interleaved-accum-01",
    "status": "failed_h19b_closed_probe_not_project",
    "passed": False,
    "decision": "H19a passed; H19b relative gate passed but absolute gate failed. No C011, native54, memcheck, nine audits, official six-shape score or new official trajectory point.",
    "numeric_gate": {
        "passed": True,
        "scope": "T=1 C010/R047 versus Torch reference for three seeds and three stress cases: 18 records, not native54",
        "record_count": len(records),
        "r047_record_count": len(probe_records),
        "r047_max_abs_diff_by_case": max_diff,
        "official_case_tolerances_retained": True,
        "unit_is_not_h19a": True,
    },
    "engineering_unit": {
        "passed": True,
        "test_count": 1,
        "seconds": 54.120,
        "exit_code": 0,
        "skipped": False,
        "prelaunch_v1_key_error_before_cuda_compile_or_forward": True,
    },
    "speed_gate": {
        "timing": raw["timing"],
        "required_ratio_max": 0.90,
        "required_probe_median_ms_max": 0.350,
        "ratio_passed": True,
        "absolute_passed": False,
        "absolute_gate_excess_ms": raw["timing"]["gemv_median_ms"] - 0.350,
        "valid_pairs": 4,
        "paired_rounds": 5,
        "excluded_pair_due_to_boundary_clock_change": 1,
        "all_formal_paired_rounds_including_invalid_and_all_150_samples": raw["rounds"],
        "raw_timing_sample_count": sample_count,
        "launcher_exit_code": 1,
        "legacy_h16_json_keys_mean_h19": True,
        "r046_or_other_clock_window_comparison_claimed": False,
    },
    "profile": {
        "artifact": "profile-analysis-v2.json",
        "scope": "Separate NSYS kernel diagnostic, not formal timing, hardware counters or an official score",
        "call_count": 10,
        "kernel_counts": profile["captured_kernel_count_by_kind"],
        "kernel_summary": profile["kernel_summary"],
        "per_call_target_kernel_span_ns": profile["per_call_target_kernel_span_ns"],
        "per_call_sum_target_kernel_duration_ns": profile["per_call_sum_target_kernel_duration_ns"],
        "clocks": profile["clock_samples"],
        "v1_missing_persistence_not_used_as_result": True,
        "v2_parser_sha256": profile["analysis_script_sha256"],
        "v1_log_and_sidecar_preserved": True,
        "counter_evidence": profile["memory_counter_permission"],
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
    "prior_r046_evidence": {
        "manifest_path": str(old_manifest_path.relative_to(root)),
        "manifest_sha256": sha(old_manifest_path),
        "files_revalidated_for_same_bytes_and_hash": len(old_manifest["files"]),
    },
    "input_inventory_note": "Static closed files under the R047 run excluding this manifest's live producer log, plus required source and problem configuration files. Terminal-only failed ancillary commands without output files are described in diagnosis-after; no claim that every transient parser typo has a persisted raw log.",
    "files": files,
}
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({
    "round": manifest["round"],
    "manifest": str(manifest_path),
    "bytes": manifest_path.stat().st_size,
    "file_entries": len(files),
    "raw_timing_sample_count": sample_count,
    "numeric_records": len(records),
    "valid_pairs": 4,
    "ratio": raw["timing"]["gemv_over_baseline_time_ratio"],
    "median_ms": raw["timing"]["gemv_median_ms"],
    "official_peak_fraction": None,
    "prior_r046_files_revalidated": len(old_manifest["files"]),
    "passed": False,
}, indent=2))
