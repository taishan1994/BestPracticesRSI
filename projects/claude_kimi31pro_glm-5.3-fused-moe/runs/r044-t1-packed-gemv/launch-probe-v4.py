"""Launch the R044 probe with paths derived from this immutable run-local script."""
from pathlib import Path
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
probe_name = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).stem.removeprefix("launch-")
if not (probe_name.startswith("probe-v") and probe_name.removeprefix("probe-v").isdigit()):
    raise ValueError("Expected a probe-vN output name")
probe = run / probe_name
tools = project / "benchmarks/tools"
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(probe.with_suffix(".log")),
    "--", "python", str(tools / "t1_packed_gemv_probe.py"),
    "--project", str(project),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--output", str(probe.with_suffix(".json")),
    "--build-dir", str(run / "build-gemv-v1"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
