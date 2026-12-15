"""Parse the R047 trace read-only with the explicitly persisted v2 analysis."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
audit = json.loads((run / "parser-source-audit-v2.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(run / "parse-profile-v2.py") == audit["new_parser_sha256"]
assert sha(run / "phase-nsys-v1.json") == audit["raw_phase_sha256"]
assert sha(run / "probe-v1.json") == audit["raw_probe_sha256"]
assert sha(run / "nsys-phase-v1.sqlite") == audit["raw_sqlite_sha256"]
assert not (run / "profile-analysis-v2.json").exists()
assert not (run / "profile-analysis-v2.log").exists()
sys.argv = [
    "run_logged.py", "--log", str(run / "profile-analysis-v2.log"),
    "--", "python", str(run / "parse-profile-v2.py"),
]
runpy.run_path(str(run.parents[1] / "benchmarks/tools/run_logged.py"),
               run_name="__main__")
