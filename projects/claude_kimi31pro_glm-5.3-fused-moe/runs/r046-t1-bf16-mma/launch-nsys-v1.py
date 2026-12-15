"""Run the tightly scoped R046 NSYS diagnostic using already compiled objects."""
from pathlib import Path
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
probe = json.loads((run / "probe-v1.json").read_text())
assert probe["variant"] == "mma8" and not probe["passed"]
assert not (run / "nsys-v1.log").exists()
assert not (run / "nsys-phase-v1.nsys-rep").exists()
assert not (run / "phase-nsys-v1.json").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(run / "nsys-v1.log"),
    "--", "nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
    "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
    "--capture-range-end=stop", "--stats=true", "-o", str(run / "nsys-phase-v1"),
    "--", "python", str(tools / "t1_mma_phase_profile.py"),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--baseline-build", str(run / "build-c010-v1"),
    "--probe-build", str(run / "build-mma-v1"),
    "--output", str(run / "phase-nsys-v1.json"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
