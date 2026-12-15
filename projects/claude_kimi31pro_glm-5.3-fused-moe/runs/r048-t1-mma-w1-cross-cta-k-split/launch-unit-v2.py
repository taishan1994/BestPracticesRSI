"""Retry R048 unit with the corrected test reference and a fresh build path."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
audit = json.loads((run / "source-audit-v3.json").read_text())
failed = json.loads((run / "unit-v1-result.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert audit["version"] == 3 and audit["unit_source_revision"] == 2
for path, key in (
    (tools / "t1_packed_mma_w1_split_probe.cu", "v2_cuda_sha256"),
    (run / "cuda-source-v2.cu", "v2_cuda_sha256"),
    (tools / "t1_packed_mma_w1_split_probe.py", "driver_source_sha256"),
    (run / "driver-source-v2.py", "driver_source_sha256"),
    (root / audit["frozen_unit_source_path"], "unit_v2_source_sha256"),
    (run / "unit-source-v3.py", "unit_v2_source_sha256"),
    (root / "tests/test_t1_mma_w1_split_probe.py", "unit_v2_source_sha256"),
):
    assert sha(path) == audit[key], (path, sha(path), audit[key])
assert failed["status"] == "unit_fixture_error_before_partial_comparison"
assert failed["h20a"] == "not_evaluated" and failed["h20b"] == "not_evaluated"
for key in ("object", "shared_object"):
    item = failed[key]
    path = run / item["path"]
    assert path.stat().st_size == item["bytes"] and sha(path) == item["sha256"]
assert audit["cuda_or_driver_changed_for_fixture_repair"] is False
assert audit["official_tolerance_changed"] is False
for name in ("unit-v2.log", "unit-v2.log.launcher.json", "probe-v1.json"):
    assert not (run / name).exists(), name
assert not (run / "build-unit-v2").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"R048_TEST_BUILD_DIR={run / 'build-unit-v2'}",
    "--log", str(run / "unit-v2.log"),
    "--", "python", str(root / "tests/test_t1_mma_w1_split_probe.py"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
