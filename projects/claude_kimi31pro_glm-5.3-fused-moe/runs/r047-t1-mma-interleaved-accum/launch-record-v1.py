"""Register R047 as a failed probe; do not create an official score point."""
from pathlib import Path
import json
import os
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
record = json.loads((run / "registration-input-v1.json").read_text())
assert record["round"] == 47 and record["status"] == "failed"
assert record["metrics"]["peak_fraction"] is None
assert record["knowledge_uses"] == []
assert (run / "evidence-manifest-v1.json").is_file()
target = project / "observability/iterations" / (record["id"] + ".json")
assert not target.exists(), target
assert not (run / "dashboard-record-v1.log").exists()
os.chdir(root)
sys.argv = [
    "run_logged.py", "--log", str(run / "dashboard-record-v1.log"),
    "--", "python", "-m", "dashboard", "record", "iteration",
    "--input", str(run / "registration-input-v1.json"),
]
runpy.run_path(str(project / "benchmarks/tools/run_logged.py"), run_name="__main__")
