"""Verify R054's actual unit/static gates, freeze the result, and launch the unchanged H20 T=1 protocol."""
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
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v1.json").read_text())
static = json.loads((run / "compile-resource-v1.json").read_text())
for kind in ("cuda", "driver", "unit"):
    canonical = (root if kind == "unit" else project) / audit["canonical"][kind]
    assert sha(canonical) == sha(run / audit["frozen"][kind]) == audit["source_sha256"][kind + "_sha256"], kind
launcher = json.loads((run / "unit-v1.log.launcher.json").read_text())
log = (run / "unit-v1.log").read_text()
assert launcher["exit_code"] == 0
assert launcher["environment_overrides"] == {"CUDA_VISIBLE_DEVICES": "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36", "TORCH_CUDA_ARCH_LIST": "12.0"}
match = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", log)
assert match and match.group(1) == "1" and re.search(r"^OK\s*$", log, re.M), log
assert not re.search(r"skipped\s*=", log, re.I)
assert "test_fragment_mapping_dynamic_routes_and_fresh_computation" in log and "ok" in log
assert static["passed"] is True and static["forward_calls"] == 0
assert static["w1_loop_chain"]["all_unrolled_hmma_instructions_covered"] is True
for name in ("object", "shared_object", "sass", "resource", "w1_chain_extract"):
    assert sha(run / static["build"][name]) == static["build"][name + "_sha256"], name
result = {
    "status": "unit_passed_only_not_h20a_or_official_score", "round": 54, "test_count": 1,
    "test_elapsed_seconds": float(match.group(2)), "skip": False,
    "unit_log_sha256": sha(run / "unit-v1.log"), "unit_launcher_sha256": sha(run / "unit-v1.log.launcher.json"),
    "unit_source_sha256": sha(run / "unit-source-v1.py"), "static_resource_report_sha256": sha(run / "compile-resource-v1.json"),
    "object": static["build"]["object"], "object_sha256": sha(run / static["build"]["object"]),
    "shared_object": static["build"]["shared_object"], "shared_object_sha256": sha(run / static["build"]["shared_object"]),
    "resources": static["cuobjdump_resource_usage"], "w1_independent_chains_in_compiled_body": 1,
    "w1_unroll_factor": 2, "fragment_layout_verified": "W1 [E,K/32,N/8,32,2,4], piece0/piece1 16-byte lane records, exact BF16 values and misalignment rejection; W2 unchanged",
    "first_attempt": {"log": "unit-v1.log", "used_for_promotion": True, "promotion_scope": "T1 H20 only"},
    "formal_correctness_records": 0, "formal_timing_samples": 0, "candidate_created": False, "official_peak_fraction": None,
}
assert not (run / "unit-v1-result.json").exists()
(run / "unit-v1-result.json").write_text(json.dumps(result, indent=2) + "\n")
for name in ("probe-v1.json", "probe-v1.json.tmp", "probe-v1.log", "probe-v1.log.launcher.json", "build-probe-v1", "build-c010-v1"):
    assert not (run / name).exists(), name
print(json.dumps({"unit": "passed", "test_count": 1, "skip": False, "promotion_scope": "T1 H20 only; not official"}, indent=2), flush=True)
sys.argv = ["run_logged.py", "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
            "--env", "TORCH_CUDA_ARCH_LIST=12.0", "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
            "--log", str(run / "probe-v1.log"), "--", "python", str(tools / "t1_packed_mma_w1_pair128_u2_probe.py"),
            "--project", str(project), "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
            "--output", str(run / "probe-v1.json"), "--build-dir", str(run / "build-probe-v1"),
            "--variant", "mma8w1pair128u2", "--rounds", "5"]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
