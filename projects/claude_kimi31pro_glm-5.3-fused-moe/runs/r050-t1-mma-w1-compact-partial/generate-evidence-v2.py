"""Create the immutable R050 H20b-failure manifest and verify the prior R049 inventory."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v1.json").read_text())
unit = json.loads((run / "unit-v2-result.json").read_text())
build = json.loads((run / "probe-build-result-v1.json").read_text())
raw = json.loads((run / "probe-v1.json").read_text())
resource = json.loads((run / "compile-resource-v1.json").read_text())
assert not (run / "evidence-manifest-v1.json").exists()
assert build["status"] == "numeric_pass_h20b_failed_no_candidate"
assert build["unit_probe_full_sass_equal"] is True
assert build["numeric_gate"]["record_count"] == 18 and build["numeric_gate"]["passed"] is True
assert raw["passed"] is False and raw["timing"]["H16_speed_passed"] is False
assert unit["status"] == "unit_passed_only_not_h20a_or_official_score"
assert unit["skip"] is False and unit["required_uuid"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert resource["passed"] is True and all(resource["gates"].values())
for name in ("unit-v2.log", "unit-freeze-v2.log", "verify-probe-v1.log"):
    assert json.loads((run / (name + ".launcher.json")).read_text())["exit_code"] == 0
assert json.loads((run / "probe-v1.log.launcher.json").read_text())["exit_code"] == 1
for kind, key in (("cuda", "cuda_sha256"), ("driver", "driver_sha256"), ("unit", "unit_sha256")):
    assert sha(root / audit["canonical"][kind]) == sha(run / audit[kind + "_frozen"]) == audit[key]
for key, path_key in (("probe_object", "probe_object_sha256"), ("probe_shared_object", "probe_shared_object_sha256")):
    path = run / build[key]
    assert path.stat().st_size == build[path_key.replace("_sha256", "_bytes")]
    assert sha(path) == build[path_key]
parent_path = run.parent / "r049-t1-mma-w1-resource-cap/evidence-manifest-v1.json"
parent = json.loads(parent_path.read_text())
assert sha(parent_path) == "f8468eeadaac4aab3f9f50dd1a53ddf57989181c889e3614d446492a4fbb8085"
assert len(parent["files"]) == 80
# R049 stores entries with an explicit path field, not a path-keyed dictionary.
for item in parent["files"]:
    path = root / item["path"]
    assert path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], item["path"]
exclude = {"evidence-manifest-v1.json", "evidence-generator-v2.log", "evidence-generator-v2.log.launcher.json"}
files = {}
for path in sorted(run.rglob("*")):
    if not path.is_file() or "__pycache__" in path.parts or str(path.relative_to(run)) in exclude:
        continue
    files[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "round": 50, "id": "round-050-t1-mma-w1-compact-partial-01",
    "status": "failed_h20b_closed_probe_not_project", "passed": False,
    "decision": "H22 compact partial address removed the R049 W1 stack and passed the real unit plus 18 numeric records, but the paired T=1 runner failed both speed conditions. No C011 or official score. Do not infer cap causality from mixed R050 clock groups and the prior R048 median; isolate the launch-bound variable with same-window measurements.",
    "parent": {"run": "r049-t1-mma-w1-resource-cap", "manifest_sha256": sha(parent_path),
               "files_revalidated": len(parent["files"]), "changed_or_missing_files": [],
               "r049_status": "failed_static_resource_gate_no_formal_compute",
               "source_compact_address_derived_from": audit["parent_r049_cuda_sha256"]},
    "source": {"canonical": audit["canonical"], "frozen": {kind: audit[kind + "_frozen"] for kind in ("cuda", "driver", "unit")},
               "hashes": {key: audit[key] for key in ("cuda_sha256", "driver_sha256", "unit_sha256")},
               "address_equality": audit["address_equality"], "w2_source_unchanged": True,
               "launch_bound": "THREADS, First ? 6 : 1", "partial_layout": [2, 9, 4096],
               "workspace_bytes": 405504, "reference_or_tolerance_changed": False,
               "timing_protocol_changed": False},
    "static_admission": {"passed": True, "gates": resource["gates"], "api": resource["resources_api"],
                         "resources": resource["cuobjdump_resource_usage"],
                         "w1_loop_chain": resource["w1_loop_chain"],
                         "w2_instruction_comparison": resource["instruction_comparison"]["w2"],
                         "limits_not_measured_active_occupancy": True},
    "engineering_unit": {"passed": True, "test_count": 1, "skip": False, "seconds": unit["seconds"],
                          "log": unit["unit_log"], "log_sha256": unit["unit_log_sha256"],
                          "uuid": unit["required_uuid"], "result_sha256": sha(run / "unit-v2-result.json"),
                          "rejected_mask_attempt": unit["first_attempt"]},
    "numeric_gate": {"passed": True, "record_count": 18, "all_finite": True, "bad_elements_total": 0,
                      "seeds": [42, 123, 456], "cases": ["nominal", "small_hidden", "large_hidden"],
                      "not_native54": True, "tolerances_unchanged": True,
                      "r050_max_abs_diff_by_case": {case: max(item["max_abs_diff"] for item in raw["correctness_records"]
                                                             if item["case"] == case and item["implementation"] == "gemv")
                                                    for case in ("nominal", "small_hidden", "large_hidden")}},
    "speed_gate": {**build["timing_gate"], "clock_groups": build["clock_groups"],
                   "raw_rounds": build["rounds"], "same_frequency_diagnostics": build["comparison_at_2272"],
                   "invalid_rounds_retained": [3], "timing_sample_count": 150,
                   "no_best_samples_selected_or_invalid_rounds_deleted": True,
                   "mixed_clock_windows_not_used_to_claim_gain_over_r048": True},
    "profile": {"new_nsys_or_ncu_executed": False, "kernel_breakdown_claimed": False,
                "r048_phase_times_not_reused_as_r050_measurement": True,
                "no_dram_stall_cache_hit_occupancy_counter_claimed": True},
    "build": {"unit_object_sha256": unit["object_sha256"], "unit_shared_object_sha256": unit["shared_object_sha256"],
              "probe_object": build["probe_object"], "probe_object_sha256": build["probe_object_sha256"],
              "probe_object_bytes": build["probe_object_bytes"], "probe_shared_object_sha256": build["probe_shared_object_sha256"],
              "probe_shared_object_bytes": build["probe_shared_object_bytes"],
              "unit_probe_full_sass_equal": True, "probe_sass_sha256": build["probe_sass_sha256"],
              "raw_probe_sha256": sha(run / "probe-v1.json"), "raw_probe_log_sha256": sha(run / "probe-v1.log"),
              "probe_launcher_sha256": sha(run / "probe-v1.log.launcher.json"),
              "verification_script_sha256": sha(run / "verify-probe-v1.py"),
              "verification_result_sha256": sha(run / "probe-build-result-v1.json")},
    "candidate_created": False, "score_claimed": False, "official_peak_fraction_for_this_round": None,
    "native54_completed": False, "memcheck_completed": False, "nine_audits_completed": False,
    "official_six_shape_completed": False,
    "official_trajectory_points": [{"id": "C001", "peak_fraction": 0.0908}, {"id": "C004", "peak_fraction": 0.0939},
                                    {"id": "C008", "peak_fraction": 0.0953}, {"id": "C010", "peak_fraction": 0.0967}],
    "new_official_trajectory_point": None,
    "input_inventory_note": "All closed ordinary R050 files at manifest generation including helpers, sources, raw logs, objects and SASS, except this manifest, live generator sidecar/log and Python cache. This is an experiment inventory, not an assertion every terminal typo produced a separate raw log.",
    "file_count": len(files), "files": files,
    "knowledge_cards_used": [], "other_models_or_website_optimization_traces_used": False,
}
(run / "evidence-manifest-v1.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"manifest": "evidence-manifest-v1.json", "sha256": sha(run / "evidence-manifest-v1.json"),
                  "bytes": (run / "evidence-manifest-v1.json").stat().st_size, "files": len(files),
                  "prior_r049_files_revalidated": len(parent["files"]), "numeric_passed": True,
                  "speed_passed": False, "formal_timing_samples": 150, "candidate_created": False,
                  "official_peak_fraction": None}, indent=2))
