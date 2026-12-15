"""Run H20a/H20b only after audited unit-v4 and its actual object checks pass."""
from pathlib import Path
import hashlib
import json
import re
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
audit = json.loads((run / "source-audit-v5.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert audit["version"] == 5 and audit["cuda_revision"] == 3
for key, paths in (
    ("cuda_sha256", [tools / "t1_packed_mma_w1_split_probe.cu", run / audit["cuda_frozen"]]),
    ("driver_sha256", [tools / "t1_packed_mma_w1_split_probe.py", run / audit["driver_frozen"]]),
    ("unit_sha256", [root / "tests/test_t1_mma_w1_split_probe.py", run / audit["unit_frozen"]]),
):
    for path in paths:
        assert sha(path) == audit[key], (path, key)
unit_launcher = json.loads((run / "unit-v4.log.launcher.json").read_text())
unit_log = (run / "unit-v4.log").read_text()
assert unit_launcher["exit_code"] == 0
assert unit_launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert re.search(r"\nRan 1 test in [0-9.]+s\n\nOK\n", unit_log)
assert "skipped=" not in unit_log
unit = json.loads((run / "unit-v4-result.json").read_text())
assert unit["status"] == "unit_passed_only_not_h20a_or_official_score"
assert unit["test_count"] == 1 and unit["skip"] is False
assert unit["source_audit_version"] == 5
assert unit["h20a_passed"] is None and unit["h20b_passed"] is None
assert unit["object_bytes"] == (run / unit["object"]).stat().st_size
assert sha(run / unit["object"]) == unit["object_sha256"]
assert unit["shared_object_bytes"] == (run / unit["shared_object"]).stat().st_size
assert sha(run / unit["shared_object"]) == unit["shared_object_sha256"]
assert unit["unit_log_sha256"] == sha(run / "unit-v4.log")
for item in unit["sources"]:
    assert sha(root / item["path"]) == item["sha256"], item
analysis = json.loads((run / "sass-analysis-unit-v4.json").read_text())
assert sha(run / "sass-analysis-unit-v4.json") == unit["sass_analysis_sha256"]
assert analysis["analysis_version"] == 2
assert analysis["independent_chain_count"] == 1 == unit["w1_independent_chains_in_compiled_body"]
assert analysis["loop_chain"]["straight_line_hmma_chain"] == [0, 1, 2, 3]
assert analysis["loop_chain"]["loop_carried_c_producer"] == 3
assert analysis["loop_chain"]["loop_carried_c_consumer"] == 0
assert analysis["loop_chain"]["cross_iteration_chain"] == [3, 0, 1, 2]
assert analysis["object_sha256"] == unit["object_sha256"]
assert analysis["sass_sha256"] == unit["sass_sha256"]
assert sha(run / unit["sass"]) == unit["sass_sha256"]
assert set(unit["resources"]) == {"w1", "w2", "finish", "combine"}
assert analysis["runtime_grid_or_dram_proved_by_static_sass"] is False
for relative in ("probe-v1.json", "probe-v1.json.tmp", "probe-v1.log",
                 "probe-v1.log.launcher.json"):
    assert not (run / relative).exists(), relative
assert not (run / "build-probe-v1").exists()
assert not (run / "build-c010-v1").exists()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(run / "probe-v1.log"),
    "--", "python", str(tools / "t1_packed_mma_w1_split_probe.py"),
    "--project", str(project),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--output", str(run / "probe-v1.json"),
    "--build-dir", str(run / "build-probe-v1"),
    "--variant", "mma8w1ksplit2",
    "--rounds", "5",
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
