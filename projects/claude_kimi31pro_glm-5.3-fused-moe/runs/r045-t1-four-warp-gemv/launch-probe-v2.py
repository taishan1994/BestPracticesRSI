"""Launch the corrected R045 grid with fresh source/build/evidence paths."""
from pathlib import Path
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v2'}",
    "--log", str(run / "probe-v2.log"),
    "--", "python", str(tools / "t1_packed_gemv_probe.py"),
    "--project", str(project),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--output", str(run / "probe-v2.json"),
    "--build-dir", str(run / "build-lane4-v2"),
    "--variant", "lane4",
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
