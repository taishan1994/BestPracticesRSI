"""Build the immutable R053 static-rejection evidence manifest, revalidating every R052 parent file."""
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
verification = json.loads((run / "static-verification-v1.json").read_text())
assert static["passed"] is verification["passed"] is False
assert verification["failure_stage"] == "static_w1_register_and_theoretical_cta_limit"
assert static["resources_api"]["w1"]["num_regs"] == 44
assert static["resources_api"]["w1"]["theoretical_max_active_blocks_per_sm"] == 5
assert verification["w1_128bit_load_instruction_count"] == 4
assert verification["w1_hmma_count"] == 8 and verification["w1_single_loop_carried_accumulator_chain"]
assert verification["w2_instruction_body_unchanged"] and verification["all_stack_local_zero"]
assert verification["formal_correctness_records"] == verification["formal_timing_samples"] == 0
for name in ("unit-v1.log", "unit-v1-result.json", "probe-v1.json", "probe-build-result-v1.json"):
    assert not (run / name).exists()
for kind in ("cuda", "driver", "unit"):
    path = (root if kind == "unit" else project) / audit["canonical"][kind]
    assert sha(path) == sha(run / audit["frozen"][kind]) == audit["source_sha256"][kind + "_sha256"], kind
assert json.loads((run / "compile-resource-v1.log.launcher.json").read_text())["exit_code"] == 1
assert json.loads((run / "static-verification-v1.log.launcher.json").read_text())["exit_code"] == 0
for log, expected in (("compile-resource-v1.log", 1), ("static-verification-v1.log", 0)):
    assert json.loads((run / (log + ".launcher.json")).read_text())["exit_code"] == expected
parent_run = run.parent / "r052-t1-mma-w1-kmajor-fragment"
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
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(), "round": 53,
    "id": "round-053-t1-mma-w1-pair128-01", "status": "failed_static_resource_gate", "passed": False,
    "decision": "True SM120 128-bit W1 B loads and one eight-HMMA loop-carried chain compiled without spill, but W1 uses 44 registers and CUDA API theoretical five CTA/SM, failing preregistered <=42/six. No unit, numeric or timing protocol was run.",
    "parent": {"run": parent_run.name, "manifest_sha256": sha(parent_file), "files_revalidated": len(parent["files"]), "changed_or_missing_files": []},
    "source": audit, "static": static, "static_verification": verification,
    "correctness": {"executed": False, "formal_records": 0, "reason": "mandatory compile-resource gate failed before unit and correctness; no numerical verdict"},
    "timing": {"executed": False, "samples": 0, "warmups": 0, "reason": "resource rejection; no performance claim"},
    "unit": {"executed": False, "passed_claimed": False},
    "profile": {"nsys_or_ncu_executed": False, "hardware_counter_claimed": False, "kernel_duration_claimed": False,
                "logical_weight_bytes_per_second_is_not_dram_bandwidth": True, "api_is_theoretical_not_measured_active_occupancy": True},
    "candidate_created": False, "score_claimed": False, "official_peak_fraction": None,
    "native54_completed": False, "memcheck_completed": False, "nine_audits_completed": False,
    "official_six_shape_completed": False, "new_official_trajectory_point": None,
    "official_trajectory_points": [{"id": "C001", "peak_fraction": 0.0908}, {"id": "C004", "peak_fraction": 0.0939},
                                   {"id": "C008", "peak_fraction": 0.0953}, {"id": "C010", "peak_fraction": 0.0967}],
    "inventory_scope": "All R053 ordinary files at manifest closure, including failed compile artifact and unused helper sources; excludes only this manifest, its live generator log/launcher and bytecode caches. No unit/probe result exists.",
    "knowledge_cards_used": [], "other_models_or_website_optimization_traces_used": False,
    "file_count": len(files), "files": files,
}
assert not (run / "evidence-manifest-v1.json").exists()
(run / "evidence-manifest-v1.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"manifest_sha256": sha(run / "evidence-manifest-v1.json"), "files": len(files),
                  "parent_files_revalidated": len(parent["files"]), "status": "failed_static_resource_gate",
                  "formal_correctness_records": 0, "formal_timing_samples": 0, "official_peak_fraction": None}, indent=2))
