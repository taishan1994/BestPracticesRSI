"""Resume R052 closure after preserving the original manifest and the failed registration attempt."""
from pathlib import Path
import hashlib
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
runner = project / "benchmarks/tools/run_logged.py"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
log = json.loads((run / "evidence-generator-v1.log").read_text())
assert log["manifest_sha256"] == sha(run / "evidence-manifest-v1.json")
assert log["passed"] is False and log["formal_correctness_records"] == 18
assert log["formal_timing_samples"] == 150
assert json.loads((run / "prepare-registration-v1.log.launcher.json").read_text())["exit_code"] == 1
assert json.loads((run / "prepare-registration-v2.py").read_text())
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
for relative, item in manifest["files"].items():
    path = root / relative
    assert path.is_file() and path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], relative
assert not (run / "registration-input-v1.json").exists()


def logged(log_name, args, expect=0):
    assert not (run / log_name).exists(), log_name
    cmd = ["python", str(runner), "--log", str(run / log_name), "--", *args]
    completed = subprocess.run(cmd, cwd=root, check=False)
    metadata = json.loads((run / (log_name + ".launcher.json")).read_text())
    assert metadata["exit_code"] == completed.returncode == expect, (log_name, completed.returncode)


logged("prepare-registration-v2.log", ["python", str(run / "prepare-registration-v2.py")])
registration = json.loads((run / "registration-input-v1.json").read_text())
assert registration["status"] == "failed" and registration["metrics"]["peak_fraction"] is None
assert all((root / path).is_file() for path in registration["evidence"])
logged("dashboard-record-v1.log", ["python", "-m", "dashboard", "record", "iteration", "--input",
                                  str(run / "registration-input-v1.json")])
logged("check-export-dashboard-v1.log", ["python", str(run / "check-export-dashboard-v1.py")])
print(json.dumps({"round": 52, "status": "failed_closed", "manifest_sha256": sha(run / "evidence-manifest-v1.json"),
                  "peak_fraction": None, "formal_correctness_records": 18, "formal_timing_samples": 150,
                  "official_trajectory_point_added": False}, indent=2))
