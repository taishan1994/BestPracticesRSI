"""R046 unit retry with the explicit [32,4] fragment contract, no timing yet."""
from pathlib import Path
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
repository = project.parents[1]
assert not (run / "unit-v3.log").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"R046_TEST_BUILD_DIR={run / 'build-unit-v3'}",
    "--log", str(run / "unit-v3.log"),
    "--", "python", str(repository / "tests/test_t1_mma_fragment_probe.py"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
