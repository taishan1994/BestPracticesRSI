"""Preserve R047 dashboard closure and the real auxiliary-script error boundaries."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
validation = json.loads((run / "dashboard-validation-v1.json").read_text())
registration = json.loads((run / "registration-input-v1.json").read_text())
iteration = project / "observability/iterations" / (registration["id"] + ".json")
assert validation["official_score_claimed"] is False
assert registration["status"] == "failed"
assert registration["metrics"]["peak_fraction"] is None
assert validation["check_warnings_for_this_iteration"] == []
auxiliary_failures = [
    {
        "script": "launch-record-v1.py",
        "failure": "FileNotFoundError before Dashboard invocation",
        "cause": "Referenced root/benchmarks/tools/run_logged.py instead of project/benchmarks/tools/run_logged.py.",
        "fix": "Corrected the helper path in launch-record-v1.py; then used the successful logged record command.",
        "cuda_or_timing_performed": False,
        "iteration_written_by_failed_call": False,
    },
    {
        "script": "launch-check-v1.py",
        "failure": "AssertionError at the record-existence guard",
        "cause": "run.parents[2] resolves to the projects container, which produced a nonexistent projects/projects/... path.",
        "fix": "Resolved project from run.parents[1], root from project.parents[1], and verified the already-written JSON before the logged check.",
        "cuda_or_timing_performed": False,
        "iteration_written_by_failed_call": False,
    },
]
files = [
    "prepare-registration-v1.py", "registration-input-v1.json",
    "launch-record-v1.py", "dashboard-record-v1.log", "dashboard-record-v1.log.launcher.json",
    "launch-check-v1.py", "dashboard-check-v1.log", "dashboard-check-v1.log.launcher.json",
    "launch-export-v1.py", "dashboard-before-v1.json",
    "dashboard-export-v1.log", "dashboard-export-v1.log.launcher.json",
    "verify-dashboard-v1.py", "dashboard-validation-v1.json",
]
entries = []
for name in files:
    path = run / name
    entries.append({"name": name, "bytes": path.stat().st_size, "sha256": sha(path)})
result = {
    "round": 47,
    "iteration_id": registration["id"],
    "iteration_path": str(iteration.relative_to(root)),
    "iteration_sha256": sha(iteration),
    "registration_input_sha256": sha(run / "registration-input-v1.json"),
    "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
    "evidence_manifest_completed_before_dashboard_registration": True,
    "dashboard_record_exit_code": 0,
    "dashboard_export_exit_code": 0,
    "dashboard_check_warning_count": len(validation["check"]["warnings"]),
    "dashboard_check_warnings_for_this_iteration": [],
    "dashboard_check_warnings": validation["check"]["warnings"],
    "dashboard_export_bytes_before": validation["artifact_bytes_before"],
    "dashboard_export_bytes_after": validation["artifact_bytes_after"],
    "dashboard_export_sha256_before": validation["artifact_sha256_before"],
    "dashboard_export_sha256_after": validation["artifact_sha256_after"],
    "r047_in_export_before": False,
    "r047_in_export_after": True,
    "official_trajectory_ids_after": validation["official_trajectory_ids_after"],
    "official_trajectory_unchanged": True,
    "official_peak_fraction": None,
    "candidate_created": False,
    "other_model_or_website_optimization_traces_used": False,
    "knowledge_cards_used": [],
    "auxiliary_failures": auxiliary_failures,
    "files": entries,
    "graphical_click_test_performed": False,
    "scope": "Dashboard record linkage, actual log exit codes, bytes and hashes; not a browser click test, a native54 run or an official six-shape evaluation.",
}
output = run / "record-closure-v1.json"
assert not output.exists(), output
output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({key: result[key] for key in (
    "iteration_id", "dashboard_record_exit_code", "dashboard_export_exit_code",
    "dashboard_check_warning_count", "official_peak_fraction", "candidate_created")}, indent=2))
