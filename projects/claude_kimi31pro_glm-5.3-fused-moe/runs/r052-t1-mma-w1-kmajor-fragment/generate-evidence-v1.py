"""Close the actual R052 numerical-pass/speed-fail evidence set without changing raw records."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v1.json").read_text())
static = json.loads((run / "compile-resource-v1.json").read_text())
verified = json.loads((run / "static-verification-v1.json").read_text())
unit = json.loads((run / "unit-v1-result.json").read_text())
probe = json.loads((run / "probe-build-result-v1.json").read_text())
raw = json.loads((run / "probe-v1.json").read_text())
assert verified["passed"] and probe["timed_object_consistent"]
assert unit["test_count"] == 1 and not unit["skip"]
assert probe["numeric_gate"]["record_count"] == 18 and probe["numeric_gate"]["passed"]
assert raw["passed"] is False and probe["status"] == "failed_no_production_candidate"
assert probe["failure_stage"] == "timing"
assert probe["timing_gate"]["actual_samples"] == 150
assert probe["timing_gate"]["actual_valid_rounds"] == 3
assert probe["timing_gate"]["timing_complete"]
assert probe["timing_gate"]["gemv_over_baseline_time_ratio"] > 0.90
assert probe["timing_gate"]["gemv_median_ms"] > 0.350
assert len(raw["rounds"]) == 5 and raw["status"] == "completed"
assert all(probe["unit_probe_instruction_match"].values())
assert all(item["stack"] == item["local"] == 0 for item in probe["actual_timed_resources"].values())
for log, exit_code in (("unit-v1.log", 0), ("probe-v1.log", 1), ("verify-probe-v2.log", 0)):
    assert json.loads((run / (log + ".launcher.json")).read_text())["exit_code"] == exit_code, log
for kind in ("cuda", "driver", "unit"):
    canonical = (root if kind == "unit" else project) / audit["canonical"][kind]
    assert sha(canonical) == sha(run / audit["frozen"][kind]) == audit["source_sha256"][kind + "_sha256"]
parent_run = run.parent / "r051-t1-mma-w1-launch-bound-ablation"
parent_file = parent_run / "evidence-manifest-v1.json"
parent = json.loads(parent_file.read_text())
for relative, item in parent["files"].items():
    path = root / relative
    assert path.is_file() and path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], relative
exclude = {"evidence-manifest-v1.json", "evidence-generator-v1.log", "evidence-generator-v1.log.launcher.json"}
files = {}
for path in sorted(run.rglob("*")):
    if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
        relative = str(path.relative_to(run))
        if relative not in exclude:
            files[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
external_launcher_errors = ["runs/r052-t1-mMA-w1-kmajor-fragment/prepare-sources-v3",
                            "runs/ r052-t1-mma-w1-kmajor-fragment/prepare-sources-v5"]
for base in external_launcher_errors:
    for name in (base + ".log", base + ".log.launcher.json"):
        path = root / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE" / name
        assert path.is_file(), path
        files[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(), "round": 52,
    "id": "round-052-t1-mma-w1-kmajor-fragment-01",
    "status": "failed_joint_t1_speed_gate_numeric_pass", "passed": False,
    "decision": "The real W1 K-major layout changed actual W1 addressing and passed all main numeric cases, but 0.9117647457448665>0.90 and 0.38092800974845886ms>0.350ms. No production candidate or official point.",
    "parent": {"run": parent_run.name, "manifest_sha256": sha(parent_file),
               "files_revalidated": len(parent["files"]), "changed_or_missing_files": []},
    "source": audit, "static": static, "static_verification": verified, "unit": unit,
    "correctness": {"executed": True, "records": probe["numeric_gate"],
                    "seed_cases": [[seed, case] for seed in (42, 123, 456)
                                    for case in ("nominal", "small_hidden", "large_hidden")],
                    "h20a_passed": True, "native54": False,
                    "tolerances_unchanged": True, "all_finite_and_zero_bad_elements": True},
    "timing": {**probe["timing_gate"], "h20b_passed": False,
               "records": raw["rounds"], "round_clock_groups": probe["clock_groups"],
               "invalid_round_retained": True, "all_samples_retained_including_invalid_rounds": True},
    "timed_object": probe,
    "profile": {"nsys_or_ncu_executed": False, "kernel_time_claimed": False,
                "hardware_counter_claimed": False, "logical_bytes_per_second_is_not_dram_bandwidth": True,
                "api_is_theoretical_not_active_occupancy": True},
    "candidate_created": False, "score_claimed": False, "official_peak_fraction": None,
    "native54_completed": False, "memcheck_completed": False, "nine_audits_completed": False,
    "official_six_shape_completed": False, "new_official_trajectory_point": None,
    "official_trajectory_points": [{"id": "C001", "peak_fraction": 0.0908}, {"id": "C004", "peak_fraction": 0.0939},
                                    {"id": "C008", "peak_fraction": 0.0953}, {"id": "C010", "peak_fraction": 0.0967}],
    "legacy_metadata_note": "probe.kind inherited the compact_partial label; mma8w1kkmajor and tile.w1_layout distinguish the actual K-major implementation. This is a new R052 protocol window, not a reused R050 result.",
    "host_verification": "One expected two-record multiplicity checker error stopped before object dump; v2 independently recomputed from the actual raw data. No rerun or removal of formal samples. Earlier host-only preparation/launcher errors precede all real kernel execution and retain their logs.",
    "inventory_scope": "All ordinary R052 files at manifest creation, real objects/SASS, helpers and their errors; excludes only this manifest, its live log/launcher and bytecode caches. Dashboard registration occurs after manifest closure.",
    "file_count": len(files), "files": files,
    "knowledge_cards_used": [], "other_models_or_website_optimization_traces_used": False,
}
(run / "evidence-manifest-v1.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"manifest_sha256": sha(run / "evidence-manifest-v1.json"),
                  "bytes": (run / "evidence-manifest-v1.json").stat().st_size, "files": len(files),
                  "parent_files_revalidated": len(parent["files"]), "passed": False,
                  "formal_correctness_records": 18, "formal_timing_samples": 150,
                  "official_peak_fraction": None}, indent=2))
