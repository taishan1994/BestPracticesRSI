"""Invoke the non-GPU R047 evidence generator with a persistent log."""
from pathlib import Path
import runpy
import sys


run = Path(__file__).resolve().parent
tools = run.parents[1] / "benchmarks/tools"
assert not (run / "evidence-manifest-v1.json").exists()
sys.argv = [
    "run_logged.py", "--log", str(run / "evidence-generator-v1.log"),
    "--", "python", str(run / "generate-evidence-v1.py"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
