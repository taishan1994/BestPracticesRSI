"""Build and run only the audited R048 v2 unit, with a fresh CUDA build path."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
audit = json.loads((run / "source-audit-v2.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
pairs = [
    (tools / "t1_packed_mma_w1_split_probe.cu", "v2_cuda_sha256"),
    (run / "cuda-source-v2.cu", "v2_cuda_sha256"),
    (tools / "t1_packed_mma_w1_split_probe.py", "driver_source_sha256"),
    (run / "driver-source-v2.py", "driver_source_sha256"),
    (root / "tests/test_t1_mma_w1_split_probe.py", "unit_source_sha256"),
    (run / "unit-source-v2.py", "unit_source_sha256"),
]
for path, key in pairs:
    assert sha(path) == audit[key], (path, sha(path), audit[key])
assert sha(run / "cuda-source-v1.cu") == audit["v1_cuda_sha256"]
assert audit["workspace_bytes"] == 405504
assert audit["cuda_compiled_or_executed_before_repair"] is False
assert audit["h20a_or_h20b_passed"] is None
assert audit["official_score_claimed"] is False
for name in ("unit-v1.log", "unit-v1.log.launcher.json", "probe-v1.json"):
    assert not (run / name).exists(), name
assert not (run / "build-unit-v1").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"R048_TEST_BUILD_DIR={run / 'build-unit-v1'}",
    "--log", str(run / "unit-v1.log"),
    "--", "python", str(root / "tests/test_t1_mma_w1_split_probe.py"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
