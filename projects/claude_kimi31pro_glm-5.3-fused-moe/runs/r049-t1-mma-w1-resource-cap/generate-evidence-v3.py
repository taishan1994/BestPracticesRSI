"""Freeze the R049 failed-static-gate evidence, including all source/compiler attempts and no-timing boundary."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert not (run / "evidence-manifest-v1.json").exists()
for name in ("unit-v1.log", "probe-v1.json", "probe-v1.log"):
    assert not (run / name).exists(), name
source_audit = json.loads((run / "source-audit-v1.json").read_text())
occupancy = json.loads((run / "occupancy-probe-v3.json").read_text())
resource = json.loads((run / "compile-resource-v2.json").read_text())
spill = json.loads((run / "spill-analysis-v1.json").read_text())
compile_failure = json.loads((run / "compile-failure-audit-v1.json").read_text())
parent_manifest_path = run.parent / "r048-t1-mma-w1-cross-cta-k-split/evidence-manifest-v1.json"
parent_manifest = json.loads(parent_manifest_path.read_text())
assert sha(parent_manifest_path) == "0695f627d476101c1305c7f7e8389b83cdf6b246191b7c6cc55b1264cc389ad3"
assert occupancy["forward_calls"] == occupancy["formal_correctness_records"] == occupancy["formal_timing_samples"] == 0
assert resource["forward_calls"] == resource["formal_correctness_records"] == resource["formal_timing_samples"] == 0
assert resource["passed"] is False
assert resource["resources_api"]["w1"] == {
    "num_regs": 40, "theoretical_max_active_blocks_per_sm": 6, "local_bytes": 8,
    "static_shared_bytes": 0, "max_threads_per_block": 256}
assert resource["cuobjdump_resource_usage"]["w1"]["stack"] == 8
assert resource["gates"]["w1_theoretical_six_active_blocks_per_sm"] is True
assert resource["gates"]["no_stack_or_local_spill_any_kernel"] is False
assert resource["gates"]["w2_instruction_body_unchanged"] is True
assert resource["independent_accumulator_chain_count"] == 1
assert json.loads((run / "compile-resource-v2.log.launcher.json").read_text())["exit_code"] == 1
assert json.loads((run / "compile-resource-v1.log.launcher.json").read_text())["exit_code"] == 1
assert json.loads((run / "spill-analysis-v1.log.launcher.json").read_text())["exit_code"] == 0
assert spill["scope"].startswith("Static stack instruction") and len(spill["stack_instructions"]) == 4
for key in ("cuda_sha256", "driver_sha256", "unit_sha256"):
    assert sha(root / source_audit["canonical"][key.removesuffix("_sha256")]) == source_audit[key]
for key in ("cuda_frozen", "driver_frozen", "unit_frozen"):
    name = {"cuda_frozen": "cuda_sha256", "driver_frozen": "driver_sha256", "unit_frozen": "unit_sha256"}[key]
    assert sha(run / source_audit[key]) == source_audit[name]
# Revalidate every previously closed R048 manifest file without modifying it.
assert isinstance(parent_manifest["files"], dict)
parent_files = [{"path": path, **item} for path, item in parent_manifest["files"].items()]
assert len(parent_files) == 144
stable_parent_files = []
post_inventory_finalization = []
for item in parent_files:
    path = root / item["path"]
    if path.is_file() and path.stat().st_size == item["bytes"] and sha(path) == item["sha256"]:
        stable_parent_files.append(item)
        continue
    # The parent's own launcher finished after manifest generation and finalized its sidecar.
    assert item["path"] == str((run.parent / "r048-t1-mma-w1-cross-cta-k-split/evidence-generator-v2.log.launcher.json").relative_to(root))
    assert path.is_file()
    closure = json.loads(path.read_text())
    assert closure["exit_code"] == 0 and closure["environment_overrides"] == {}
    assert Path(closure["command"][-1]).name == "generate-evidence-v2.py"
    assert closure["started_at"] <= parent_manifest["created_at"] <= closure["finished_at"]
    actual = {"bytes": path.stat().st_size, "sha256": sha(path)}
    post_inventory_finalization.append({"path": item["path"], "at_manifest_inventory": {
        "bytes": item["bytes"], "sha256": item["sha256"]}, "current_closed_file": actual,
        "reason": "The launcher sidecar was populated with finish time/exit code after the parent manifest inventory; not a computation or score asset."})
assert len(stable_parent_files) == 143
assert len(post_inventory_finalization) == 1
parent_file_record = {
    "parent_manifest": str(parent_manifest_path.relative_to(root)),
    "parent_manifest_sha256": sha(parent_manifest_path), "file_count": len(parent_files),
    "verified_unchanged": len(stable_parent_files), "changed_or_missing_experiment_files": [],
    "post_manifest_finalization": post_inventory_finalization,
    "parent_cuda_canonical_and_frozen_hashes_still_match_parent_audit": True,
}
(run / "parent-evidence-revalidation-v1.json").write_text(json.dumps(parent_file_record, indent=2) + "\n")
exclude = {"evidence-manifest-v1.json", "evidence-generator-v3.log", "evidence-generator-v3.log.launcher.json"}
inventory = []
for path in sorted(run.rglob("*")):
    if not path.is_file() or path.relative_to(run).parts[0] == "__pycache__":
        continue
    relative = str(path.relative_to(run))
    if relative in exclude:
        continue
    inventory.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha(path)})
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "round": 49, "id": "round-049-t1-mma-w1-resource-cap-01",
    "status": "failed_static_resource_gate_no_formal_compute",
    "passed": False,
    "decision": "The W1 compile target reached the CUDA API theoretical limit of six CTAs/SM but introduced 8B stack and four stack instructions. Under preregistered H21b zero-spill admission, stop before unit/formal numerics/timing. Do not relax the gate and rerun the same object.",
    "parent": {
        "run": "r048-t1-mma-w1-cross-cta-k-split", "manifest": str(parent_manifest_path.relative_to(root)),
        "manifest_sha256": sha(parent_manifest_path),
        "revalidated_files": len(stable_parent_files), "revalidation_failed_files": 0,
        "post_manifest_finalization_sidecars": post_inventory_finalization,
        "official_r048_median_ms": 0.37068799138069153,
        "official_r048_time_ratio": 0.911838778559875,
        "not_combined_with_r049_timing_because_r049_has_no_timing": True,
    },
    "h21a_resource_query": {
        "scope": "host-only R048 metadata query, no candidate forward",
        "w1": occupancy["probe"]["w1"], "w2": occupancy["probe"]["w2"],
        "w1_w2_instruction_text_equal_to_parent": True,
        "full_object_and_full_sass_equal_to_parent": False,
    },
    "h21b_candidate_object": {
        "source": source_audit["canonical"], "source_sha256": {k: source_audit[k] for k in (
            "cuda_sha256", "driver_sha256", "unit_sha256")},
        "launch_bounds": "__launch_bounds__(THREADS, First ? 6 : 1)",
        "compilation_sm120_only": True, "real_object": resource["build"],
        "api_resource": resource["resources_api"], "static_resource": resource["cuobjdump_resource_usage"],
        "w1_hmma_body_count": len(resource["w1_records"]),
        "w1_single_loop_carried_accumulator_chain": True,
        "w2_instruction_text_unchanged": True,
        "stack_bytes": 8, "stack_instruction_count": 4, "stack_instructions_inside_k_loop": 0,
        "admission_gates": resource["gates"],
        "forward_calls": 0, "formal_correctness_records": 0, "formal_timing_samples": 0,
    },
    "attempts": [
        {"name": "ambient-multiarch-build", "log": "compile-resource-v1.log",
         "exit_code": 1, "failed_before_complete_candidate_object": True,
         "reason": "SM75 does not support BF16 m16n8k16; fixed only by selecting TORCH_CUDA_ARCH_LIST=12.0"},
        {"name": "sm120-build-and-static-resource-gate", "log": "compile-resource-v2.log", "exit_code": 1,
         "complete_real_object": True, "reason": "W1 stack=8 and API local bytes=8; zero-spill precondition failed"},
    ],
    "engineering_unit": {"executed": False, "passed": None, "reason": "Static admission stopped the object first"},
    "formal_numeric_gate": {"status": "not_evaluated", "record_count": 0,
                             "native54_completed": False, "not_a_numeric_pass": True},
    "formal_performance_gate": {"status": "not_evaluated", "samples": 0, "valid_pairs": 0,
                                  "median_ms": None, "candidate_over_c010_time_ratio": None,
                                  "unchanged_speed_thresholds": [0.90, 0.350],
                                  "all_required_samples": 150, "collected_samples": 0},
    "candidate_created": False, "score_claimed": False, "official_peak_fraction_for_this_round": None,
    "official_trajectory": [
        {"id": "C001", "peak_fraction": 0.0908}, {"id": "C004", "peak_fraction": 0.0939},
        {"id": "C008", "peak_fraction": 0.0953}, {"id": "C010", "peak_fraction": 0.0967}],
    "new_official_trajectory_point": None,
    "native54_completed": False, "memcheck_completed": False, "nine_audits_completed": False,
    "official_six_shape_completed": False,
    "resource_api_limits_not_measured_active_occupancy": True,
    "no_dram_stall_cache_hit_or_occupancy_counter_claimed": True,
    "inventory": {
        "scope": "All closed ordinary files in R049 at manifest creation, including canonical sources, diagnostics, helpers, builds, failed logs and raw objects. Excludes __pycache__, this manifest and the live generator log/sidecar. Does not claim every terminal typo has an independent GPU raw log.",
        "file_count": len(inventory), "previous_manifest_revalidated_files": len(stable_parent_files),
    },
    "files": inventory,
    "knowledge_cards_used": [],
    "other_model_or_website_trace_used": False,
}
manifest_path = run / "evidence-manifest-v1.json"
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"manifest": str(manifest_path.relative_to(root)), "sha256": sha(manifest_path),
                  "bytes": manifest_path.stat().st_size, "file_entries": len(inventory),
                  "previous_files_revalidated": len(stable_parent_files), "passed": False,
                  "formal_correctness_records": 0, "formal_timing_samples": 0,
                  "official_peak_fraction": None, "candidate_created": False}, indent=2))
