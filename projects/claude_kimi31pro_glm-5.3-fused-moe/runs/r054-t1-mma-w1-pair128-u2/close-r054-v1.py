"""Register R054 failure, check/export Dashboard, and verify the offline result."""
from pathlib import Path
import hashlib
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
runner = project / "benchmarks/tools/run_logged.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logged(name, args):
    command = ["python", str(runner), "--log", str(run / name), "--", *args]
    completed = subprocess.run(command, cwd=root, check=False)
    sidecar = json.loads((run / (name + ".launcher.json")).read_text())
    assert completed.returncode == sidecar["exit_code"]
    return completed.returncode


manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
record_id = manifest["id"]
assert record_id == "round-054-t1-mma-w1-pair128-u2-01"
assert logged("registration-prepare-v1.log",
              ["python", str(run / "prepare-registration-v1.py")]) == 0
registration = json.loads((run / "registration-input-v1.json").read_text())
iteration = project / "observability/iterations" / (record_id + ".json")
trajectory = project / "observability/trajectory.json"
artifact = root / "dashboard/artifacts/dashboard.html"
for path in (iteration, run / "dashboard-validation-v1.json"):
    assert not path.exists(), path
for kind, relative in manifest["source"]["canonical"].items():
    assert ((root if kind == "unit" else project) / relative).is_file()
assert all((root / path).is_file() for path in registration["evidence"])
iteration_ids_before = {path.name for path in (project / "observability/iterations").glob("*.json")}
assert sha(trajectory) == "e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793"
assert logged("dashboard-record-v1.log",
              ["python", "-m", "dashboard", "record", "iteration", "--input",
               str(run / "registration-input-v1.json")]) == 0
record = json.loads(iteration.read_text())
for key in ("id", "project", "round", "status", "comparison_key", "metrics",
            "evidence", "knowledge_uses"):
    assert record[key] == registration[key], key
assert record["formal_correctness_records"] == 18
assert record["formal_timing_samples"] == 150
assert record["profile_formal_timing_samples"] == 0
iteration_ids_after = {path.name for path in (project / "observability/iterations").glob("*.json")}
assert iteration_ids_after - iteration_ids_before == {iteration.name}
before = {"iteration_sha256": sha(iteration), "trajectory_sha256": sha(trajectory),
          "artifact_sha256": sha(artifact), "artifact_bytes": artifact.stat().st_size}
assert record_id not in trajectory.read_text()
check_exit = logged("dashboard-check-v1.log", ["python", "-m", "dashboard", "check"])
check = json.loads((run / "dashboard-check-v1.log").read_text())
warnings_for_r054 = [warning for warning in check["warnings"] if record_id in warning]
assert not warnings_for_r054, warnings_for_r054
export_exit = logged("dashboard-export-v1.log",
                     ["python", "-m", "dashboard", "export", "--output", str(artifact)])
assert export_exit == 0
assert sha(iteration) == before["iteration_sha256"]
assert sha(trajectory) == before["trajectory_sha256"]
assert record_id in artifact.read_text() and record_id not in trajectory.read_text()
official_ids = ["round-000-c001-official-baseline-01",
                "round-010-c004-official-measured-01",
                "round-024-c008-official-measured-01",
                "round-027-c010-device-groups-01"]
assert all(item in trajectory.read_text() for item in official_ids)
result = {
    "round": 54, "record_id": record_id, "iteration": str(iteration.relative_to(root)),
    "iteration_sha256": sha(iteration), "trajectory_sha256": sha(trajectory),
    "before": before, "artifact": str(artifact.relative_to(root)),
    "artifact_bytes_after": artifact.stat().st_size,
    "artifact_sha256_after": sha(artifact), "record_id_in_artifact_after": True,
    "record_exit_code": 0, "check_exit_code": check_exit, "export_exit_code": export_exit,
    "iteration_count_added": 1, "check_summary": {key: check[key]
                                                for key in ("projects", "iterations", "knowledge", "changes")},
    "raw_warnings": check["warnings"], "warnings_for_r054": warnings_for_r054,
    "other_project_or_core_warnings_modified": False,
    "official_trajectory_ids": official_ids, "official_trajectory_point_added": False,
    "peak_fraction": None, "formal_correctness_records": 18,
    "formal_timing_samples": 150, "profile_formal_timing_samples": 0,
    "knowledge_uses": [], "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
    "graphical_click_test_performed": False, "browser_service_verified": False,
    "verification_scope": "Actual one-record insertion, check/export, warning ownership, trajectory hashes and offline HTML identification; no graphical click-through, browser or live-service verification.",
}
(run / "dashboard-validation-v1.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"record_id": record_id, "status": "failed", "peak_fraction": None,
                  "check_exit_code": check_exit, "export_exit_code": export_exit,
                  "check_summary": result["check_summary"], "warning_count": len(check["warnings"]),
                  "r054_warning_count": len(warnings_for_r054),
                  "iteration_count_added": 1, "artifact_contains_record": True,
                  "official_trajectory_point_added": False,
                  "formal_correctness_records": 18, "formal_timing_samples": 150},
                 ensure_ascii=False, indent=2))
