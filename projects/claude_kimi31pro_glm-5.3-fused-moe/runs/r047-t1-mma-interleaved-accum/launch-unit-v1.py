"""R047 independent unit/build gate. No formal timing is launched here."""
from pathlib import Path
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
audit = json.loads((run / "source-audit-v1.json").read_text())
assert audit["timing_started"] is False and not audit["official_score_claimed"]
assert audit["contract"]["w2_source_schedule_unchanged"]
assert not (run / "unit-v1.log").exists()
assert not (run / "unit-v1.log.launcher.json").exists()
assert not (run / "probe-v1.json").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"R047_TEST_BUILD_DIR={run / 'build-unit-v1'}",
    "--log", str(run / "unit-v1.log"),
    "--", "python", str(root / "tests/test_t1_mma_fragment_ilp2_probe.py"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
