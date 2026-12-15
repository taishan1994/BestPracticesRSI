"""Export the local dashboard and preserve the before-state hashes."""
from pathlib import Path
import hashlib
import json
import os
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
artifact = root / "dashboard/artifacts/dashboard.html"
iteration = project / "observability/iterations/round-047-t1-mma-interleaved-accum-01.json"
trajectory = project / "observability/trajectory.json"
assert artifact.is_file() and iteration.is_file()
record = json.loads(iteration.read_text())
assert record["status"] == "failed" and record["metrics"]["peak_fraction"] is None
trajectory_text = trajectory.read_text()
assert record["id"] not in trajectory_text
before = {
    "round": 47,
    "iteration": str(iteration.relative_to(root)),
    "iteration_sha256": sha(iteration),
    "trajectory_sha256": sha(trajectory),
    "artifact": str(artifact.relative_to(root)),
    "artifact_bytes_before": artifact.stat().st_size,
    "artifact_sha256_before": sha(artifact),
    "r047_in_artifact_before": record["id"] in artifact.read_text(),
    "r047_in_official_trajectory": False,
    "score_claimed": False,
}
for name in ("dashboard-export-v1.log", "dashboard-before-v1.json"):
    assert not (run / name).exists(), name
(run / "dashboard-before-v1.json").write_text(json.dumps(before, indent=2) + "\n")
os.chdir(root)
sys.argv = [
    "run_logged.py", "--log", str(run / "dashboard-export-v1.log"),
    "--", "python", "-m", "dashboard", "export",
    "--output", str(artifact),
]
runpy.run_path(str(project / "benchmarks/tools/run_logged.py"), run_name="__main__")
