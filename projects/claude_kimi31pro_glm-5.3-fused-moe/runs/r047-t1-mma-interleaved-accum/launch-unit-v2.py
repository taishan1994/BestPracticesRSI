"""Retry the R047 unit gate after a zero-forward launcher-key error."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
audit = json.loads((run / "source-audit-v1.json").read_text())
sources = {
    tools / "t1_packed_mma_ilp2_probe.cu": audit["cuda_sha256"],
    tools / "t1_packed_mma_ilp2_probe.py": audit["driver_sha256"],
    root / "tests/test_t1_mma_fragment_ilp2_probe.py": audit["unit_sha256"],
}
for source, expected in sources.items():
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
contract = audit["contract"]
assert contract["timing_started"] is False and not contract["official_score_claimed"]
assert contract["w2_source_schedule_unchanged"]
assert not (run / "unit-v2.log").exists()
assert not (run / "unit-v2.log.launcher.json").exists()
assert not (run / "build-unit-v2").exists()
assert not (run / "probe-v1.json").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"R047_TEST_BUILD_DIR={run / 'build-unit-v2'}",
    "--log", str(run / "unit-v2.log"),
    "--", "python", str(root / "tests/test_t1_mma_fragment_ilp2_probe.py"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
