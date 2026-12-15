"""Run dashboard validation without bypassing or repairing other projects."""
from pathlib import Path
import json
import os
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
iteration = project / "observability/iterations/round-047-t1-mma-interleaved-accum-01.json"
assert iteration.is_file()
record = json.loads(iteration.read_text())
assert record["status"] == "failed" and record["metrics"]["peak_fraction"] is None
assert not (run / "dashboard-check-v1.log").exists()
os.chdir(root)
sys.argv = [
    "run_logged.py", "--log", str(run / "dashboard-check-v1.log"),
    "--", "python", "-m", "dashboard", "check",
]
runpy.run_path(str(project / "benchmarks/tools/run_logged.py"), run_name="__main__")
