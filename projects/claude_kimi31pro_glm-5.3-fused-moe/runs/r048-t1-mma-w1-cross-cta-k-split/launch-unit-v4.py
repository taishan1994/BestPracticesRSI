"""Run unit-v4 after the high-half activation address repair."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
audit = json.loads((run / "source-audit-v5.json").read_text())
failed = json.loads((run / "unit-v3-result.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert audit["version"] == 5 and audit["cuda_revision"] == 3
for key, paths in (
    ("cuda_sha256", [tools / "t1_packed_mma_w1_split_probe.cu", run / audit["cuda_frozen"]]),
    ("driver_sha256", [tools / "t1_packed_mma_w1_split_probe.py", run / audit["driver_frozen"]]),
    ("unit_sha256", [root / "tests/test_t1_mma_w1_split_probe.py", run / audit["unit_frozen"]]),
):
    for path in paths:
        assert sha(path) == audit[key], (path, key, sha(path), audit[key])
assert failed["status"] == "unit_failed_high_half_activation_out_of_bounds"
assert failed["kernel_numerical_pass_or_fail_established"] is True
assert failed["source_sha256"] == audit["unit_v3_faulty_cuda_sha256"]
assert failed["raw_log_sha256"] == sha(run / "unit-v3.log")
for item in (failed["object"], failed["shared_object"]):
    path = run / item["path"]
    assert path.stat().st_size == item["bytes"] and sha(path) == item["sha256"]
assert audit["only_activation_base_changed_in_this_repair"] is True
assert audit["weight_half_offset_unchanged"] is True
assert audit["tolerance_or_reference_changed"] is False
assert audit["h20a_or_h20b_passed"] is None
for name in ("unit-v4.log", "unit-v4.log.launcher.json", "probe-v1.json"):
    assert not (run / name).exists(), name
assert not (run / "build-unit-v4").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"R048_TEST_BUILD_DIR={run / 'build-unit-v4'}",
    "--log", str(run / "unit-v4.log"),
    "--", "python", str(root / "tests/test_t1_mma_w1_split_probe.py"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
