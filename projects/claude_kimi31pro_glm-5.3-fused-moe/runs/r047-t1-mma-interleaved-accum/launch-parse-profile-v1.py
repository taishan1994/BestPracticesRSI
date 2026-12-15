"""Export if required, then parse the immutable R047 trace read-only."""
from pathlib import Path
import json
import runpy
import sys


run = Path(__file__).resolve().parent
phase = json.loads((run / "phase-nsys-v1.json").read_text())
launcher = json.loads((run / "nsys-v1.log.launcher.json").read_text())
assert launcher["exit_code"] == 0
assert phase["status"] == "completed" and len(phase["phase_samples"]) == 10
assert phase["guard"]["passed"] and phase["guard"]["finite"]
assert (run / "nsys-phase-v1.nsys-rep").is_file()
assert (run / "parse-profile-v1.py").is_file()
trace = run / "nsys-phase-v1.sqlite"
if not trace.exists():
    assert not (run / "nsys-export-v1.log").exists()
    sys.argv = [
        "run_logged.py", "--log", str(run / "nsys-export-v1.log"),
        "--", "nsys", "export", "--type", "sqlite",
        "--force-overwrite=false", "-o", str(trace),
        str(run / "nsys-phase-v1.nsys-rep"),
    ]
    runpy.run_path(str(run.parents[1] / "benchmarks/tools/run_logged.py"),
                   run_name="__main__")
assert trace.is_file()
assert not (run / "profile-analysis-v1.json").exists()
assert not (run / "profile-analysis-v1.log").exists()
sys.argv = [
    "run_logged.py", "--log", str(run / "profile-analysis-v1.log"),
    "--", "python", str(run / "parse-profile-v1.py"),
]
runpy.run_path(str(run.parents[1] / "benchmarks/tools/run_logged.py"),
               run_name="__main__")
