"""Run the complete R050 T=1 correctness then same-clock paired timing after unit/static admission."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v1.json").read_text())
unit = json.loads((run / "unit-v2-result.json").read_text())
for kind, key in (("cuda", "cuda_sha256"), ("driver", "driver_sha256"), ("unit", "unit_sha256")):
    canonical = root / audit["canonical"][kind]
    assert sha(canonical) == sha(run / audit[kind + "_frozen"]) == audit[key]
assert unit["status"] == "unit_passed_only_not_h20a_or_official_score"
assert unit["required_uuid"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert unit["test_count"] == 1 and unit["skip"] is False
assert sha(run / unit["unit_log"]) == unit["unit_log_sha256"]
assert sha(run / unit["object"]) == unit["object_sha256"]
assert sha(run / unit["shared_object"]) == unit["shared_object_sha256"]
assert sha(run / "compile-resource-v1.json") == unit["static_resource_report_sha256"]
assert unit["resources"]["w1"]["stack"] == unit["resources"]["w1"]["local"] == 0
assert unit["w1_independent_chains_in_compiled_body"] == 1
assert unit["w2_instruction_body_unchanged"] is True
assert unit["first_attempt"]["used_for_promotion"] is False
for name in ("probe-v1.json", "probe-v1.json.tmp", "probe-v1.log", "probe-v1.log.launcher.json",
             "build-probe-v1", "build-c010-v1"):
    assert not (run / name).exists(), name
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(run / "probe-v1.log"),
    "--", "python", str(tools / "t1_packed_mma_w1_compact_partial_probe.py"),
    "--project", str(project),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--output", str(run / "probe-v1.json"), "--build-dir", str(run / "build-probe-v1"),
    "--variant", "mma8w1kcompact", "--rounds", "5",
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
