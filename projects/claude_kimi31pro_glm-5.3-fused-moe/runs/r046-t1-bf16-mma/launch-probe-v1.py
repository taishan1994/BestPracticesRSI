"""Run R046 H18 only after the complete MMA unit regression actually passed."""
from pathlib import Path
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
unit = json.loads((run / "unit-v3.log.launcher.json").read_text())
assert unit.get("exit_code") == 0, "H18 probe requires the actual passing unit-v3 result"
assert not (run / "probe-v1.json").exists()
assert not (run / "probe-v1.log").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(run / "probe-v1.log"),
    "--", "python", str(tools / "t1_packed_gemv_probe.py"),
    "--project", str(project),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--output", str(run / "probe-v1.json"),
    "--build-dir", str(run / "build-mma-v1"),
    "--variant", "mma8",
    "--rounds", "5",
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
