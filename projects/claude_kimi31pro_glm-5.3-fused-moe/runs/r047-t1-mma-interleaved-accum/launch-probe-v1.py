"""Run H19a/H19b only after the actual R047 unit succeeded, with no skips."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
root = project.parents[1]
audit = json.loads((run / "source-audit-v1.json").read_text())
for source, key in (
    (tools / "t1_packed_mma_ilp2_probe.cu", "cuda_sha256"),
    (tools / "t1_packed_mma_ilp2_probe.py", "driver_sha256"),
    (root / "tests/test_t1_mma_fragment_ilp2_probe.py", "unit_sha256"),
):
    assert hashlib.sha256(source.read_bytes()).hexdigest() == audit[key]
unit_launcher = json.loads((run / "unit-v2.log.launcher.json").read_text())
assert unit_launcher.get("exit_code") == 0
unit_log = (run / "unit-v2.log").read_text()
assert "Ran 1 test" in unit_log
assert "\nOK\n" in unit_log and "skipped=" not in unit_log
assert (run / "build-unit-v2/t1_bf16_mma_fragment_ilp2_v1.so").is_file()
assert not (run / "probe-v1.json").exists()
assert not (run / "probe-v1.log").exists()
assert not (run / "build-probe-v1").exists()
assert not (run / "build-c010-v1").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(run / "probe-v1.log"),
    "--", "python", str(tools / "t1_packed_mma_ilp2_probe.py"),
    "--project", str(project),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--output", str(run / "probe-v1.json"),
    "--build-dir", str(run / "build-probe-v1"),
    "--variant", "mma8ilp2",
    "--rounds", "5",
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
