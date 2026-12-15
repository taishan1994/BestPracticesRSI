"""Export the completed R048 NSYS trace without overwriting an existing SQLite file."""
from pathlib import Path
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
launcher = json.loads((run / "nsys-v1.log.launcher.json").read_text())
phase = json.loads((run / "phase-nsys-v1.json").read_text())
assert launcher["exit_code"] == 0
assert launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == phase["device_uuid"]
assert phase["status"] == "completed" and len(phase["phase_samples"]) == 10
assert phase["guard"]["passed"] and phase["guard"]["finite"]
assert (run / "nsys-phase-v1.nsys-rep").is_file()
assert not (run / "nsys-phase-v1.sqlite").exists()
sys.argv = [
    "run_logged.py", "--log", str(run / "nsys-export-v1.log"),
    "--", "nsys", "export", "--type", "sqlite", "--force-overwrite=false",
    "--output", str(run / "nsys-phase-v1.sqlite"),
    str(run / "nsys-phase-v1.nsys-rep"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
