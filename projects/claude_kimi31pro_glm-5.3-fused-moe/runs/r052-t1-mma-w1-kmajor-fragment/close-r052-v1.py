"""Execute actual manifest generation, Dashboard registration, and check/export for the closed failed R052."""
from pathlib import Path
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
runner = project / "benchmarks/tools/run_logged.py"


def logged(log_name, args, expect=0):
    assert not (run / log_name).exists(), log_name
    cmd = ["python", str(runner), "--log", str(run / log_name), "--", *args]
    completed = subprocess.run(cmd, cwd=root, check=False)
    metadata = json.loads((run / (log_name + ".launcher.json")).read_text())
    assert metadata["exit_code"] == completed.returncode
    assert completed.returncode == expect, (log_name, completed.returncode)


logged("evidence-generator-v1.log", ["python", str(run / "generate-evidence-v1.py")])
logged("prepare-registration-v1.log", ["python", str(run / "prepare-registration-v1.py")])
registration = json.loads((run / "registration-input-v1.json").read_text())
assert registration["status"] == "failed" and registration["metrics"]["peak_fraction"] is None
logged("dashboard-record-v1.log", ["python", "-m", "dashboard", "record", "iteration", "--input",
                                  str(run / "registration-input-v1.json")])
logged("check-export-dashboard-v1.log", ["python", str(run / "check-export-dashboard-v1.py")])
print(json.dumps({"round": 52, "status": "failed_closed", "peak_fraction": None,
                  "formal_correctness_records": 18, "formal_timing_samples": 150,
                  "official_trajectory_point_added": False}, indent=2))
