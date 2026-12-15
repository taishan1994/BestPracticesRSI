"""Run only the tightly scoped R047 diagnostic from frozen main probe objects."""
from pathlib import Path
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
probe = json.loads((run / "probe-v1.json").read_text())
profile_audit = json.loads((run / "profile-source-audit-v1.json").read_text())
build_result = json.loads((run / "probe-build-result-v1.json").read_text())
assert probe["variant"] == "mma8ilp2" and not probe["passed"]
assert probe["timing"]["valid_rounds"] == 4
assert len(probe["correctness_records"]) == 18
assert all(record["passed"] and record["finite"]
           for record in probe["correctness_records"])
assert profile_audit["formal_probe_sha256"] == build_result["raw_probe_sha256"]
for name in ("nsys-v1.log", "nsys-v1.log.launcher.json",
             "nsys-phase-v1.nsys-rep", "nsys-phase-v1.sqlite",
             "phase-nsys-v1.json", "profile-analysis-v1.json"):
    assert not (run / name).exists(), name
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(run / "nsys-v1.log"),
    "--", "nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
    "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
    "--capture-range-end=stop", "--stats=true", "-o", str(run / "nsys-phase-v1"),
    "--", "python", str(tools / "t1_mma_ilp2_phase_profile.py"),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--baseline-build", str(run / "build-c010-v1"),
    "--probe-build", str(run / "build-probe-v1"),
    "--output", str(run / "phase-nsys-v1.json"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
