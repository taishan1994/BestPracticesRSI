"""Generate the closed R051 static-rejection evidence inventory."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
root = run.parents[1].parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
static = json.loads((run / "compile-resource-v1.json").read_text())
verified = json.loads((run / "static-ablation-result-v1.json").read_text())
audit = json.loads((run / "source-audit-v1.json").read_text())
assert verified["passed"] is static["passed"] is False
assert all(item["all_instruction_texts_equal"] for item in verified["all_instruction_body_comparison"].values())
assert verified["actual_unit_executions"] == 0 and verified["forward_calls"] == 0
assert not any(run.glob("probe-v*.json")) and not any(run.glob("unit-v*.log"))
assert json.loads((run / "verify-static-v3.log.launcher.json").read_text())["exit_code"] == 0
parent = run.parent / "r050-t1-mma-w1-compact-partial/evidence-manifest-v1.json"
assert sha(parent) == audit["parent_r050_manifest_sha256"]
for relative, item in json.loads(parent.read_text())["files"].items():
    path = root / relative
    assert sha(path) == item["sha256"] and path.stat().st_size == item["bytes"]
for kind, key in (("cuda", "cuda_sha256"), ("driver", "driver_sha256"), ("unit", "unit_sha256")):
    assert sha(root / audit["canonical"][kind]) == sha(run / audit["frozen"][kind]) == audit["source_sha256"][key]
exclude = {"evidence-manifest-v1.json", "evidence-generator-v1.log", "evidence-generator-v1.log.launcher.json"}
files = {}
for path in sorted(run.rglob("*")):
    rel = str(path.relative_to(run))
    if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith(".pyc") and rel not in exclude:
        files[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(), "round": 51,
    "id": "round-051-t1-mma-w1-launch-bound-ablation-01",
    "status": "failed_static_gate_no_formal_compute", "passed": False,
    "decision": "Removing minBlocksPerSM=6 did not change actual W1/W2/finish/combine instruction bodies or W1 40 registers/API six-CTA limit. Preregistered five-CTA admission failed; stop before unit/formal compute. No performance result or C011.",
    "parent": {"run": "r050-t1-mma-w1-compact-partial", "manifest_sha256": sha(parent),
               "files_revalidated": 52, "changed_or_missing_files": []},
    "source": audit, "static": static, "instruction_and_boundary_verification": verified,
    "engineering_unit": {"executed": False, "why": "static theoretical-CTA gate failed before unit",
                          "logs_matching_unit": 0},
    "correctness": {"executed": False, "main_records": 0, "cap6_ablation_records": 0, "h20a_passed": None},
    "timing": {"executed": False, "main_samples": 0, "cap6_ablation_samples": 0,
               "planned_but_not_executed_samples": 300, "valid_rounds": 0,
               "h20b_passed": None, "none_deleted_or_selected": True},
    "profile": {"nsys_or_ncu_executed": False, "hardware_counter_claimed": False,
                "kernel_time_claimed": False, "api_is_theoretical_not_active_occupancy": True},
    "real_build": {key: static["build"][key] for key in ("object", "object_bytes", "object_sha256",
                   "shared_object", "shared_object_bytes", "shared_object_sha256", "sass", "sass_sha256")},
    "candidate_created": False, "score_claimed": False, "official_peak_fraction": None,
    "native54_completed": False, "memcheck_completed": False, "nine_audits_completed": False,
    "official_six_shape_completed": False, "new_official_trajectory_point": None,
    "official_trajectory_points": [{"id": "C001", "peak_fraction": 0.0908}, {"id": "C004", "peak_fraction": 0.0939},
                                    {"id": "C008", "peak_fraction": 0.0953}, {"id": "C010", "peak_fraction": 0.0967}],
    "inventory_scope": "All ordinary R051 files at manifest creation plus real object/SASS and helper errors; excludes only this manifest, its live launcher/log and bytecode caches. Dashboard registration follows manifest closure.",
    "file_count": len(files), "files": files,
    "knowledge_cards_used": [], "other_models_or_website_optimization_traces_used": False,
}
(run / "evidence-manifest-v1.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"manifest_sha256": sha(run / "evidence-manifest-v1.json"), "bytes": (run / "evidence-manifest-v1.json").stat().st_size,
                  "files": len(files), "passed": False, "forward_calls": 0, "unit_executions": 0,
                  "formal_correctness_records": 0, "formal_timing_samples": 0,
                  "candidate_created": False, "official_peak_fraction": None}, indent=2))
