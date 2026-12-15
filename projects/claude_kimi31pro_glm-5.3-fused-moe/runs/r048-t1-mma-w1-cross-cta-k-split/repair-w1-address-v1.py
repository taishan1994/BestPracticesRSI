"""Idempotently freeze failed unit-v3 and repair only the duplicate W1 x offset."""
from pathlib import Path
import hashlib
import json
import re
import shutil


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
version4 = json.loads((run / "source-audit-v4.json").read_text())
cuda = tools / "t1_packed_mma_w1_split_probe.cu"
driver = tools / "t1_packed_mma_w1_split_probe.py"
unit = root / "tests/test_t1_mma_w1_split_probe.py"
for path, key, frozen in ((driver, "driver_sha256", "driver-source-v2.py"),
                          (unit, "unit_sha256", "unit-source-v4.py")):
    assert sha(path) == version4[key] == sha(run / frozen), (path, key)
for name in ("unit-v4.log", "unit-v4.log.launcher.json", "build-unit-v4"):
    assert not (run / name).exists(), f"unit-v4 already started: {name}"
log = (run / "unit-v3.log").read_text()
log_launcher = json.loads((run / "unit-v3.log.launcher.json").read_text())
assert log_launcher["exit_code"] == 1
assert log_launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
match = re.search(r"partial route=0 split=1 difference=([0-9.e+]+)", log)
assert match
raw_difference = match.group(1)
assert raw_difference == "2.917918716424546e+36"
assert "partial route=0 split=0" not in log
assert "Ran 1 test in 52.959s" in log
assert "FAILED (failures=1)" in log
old = """  const BF16* input = First ? x + blockIdx.y * (HIDDEN / 2)
                            : hidden + static_cast<int64_t>(route) * INTER;
"""
new = """  // k_begin already selects the W1 half; do not offset x a second time.
  const BF16* input = First ? x
                            : hidden + static_cast<int64_t>(route) * INTER;
"""
text = cuda.read_text()
created_source = text.replace(old, new, 1)
if sha(cuda) == version4["cuda_sha256"]:
    assert text.count(old) == 1 and created_source != text
    if (run / "cuda-attempt-v3.cu").exists():
        assert sha(run / "cuda-attempt-v3.cu") == sha(cuda)
    else:
        (run / "cuda-attempt-v3.cu").write_bytes(cuda.read_bytes())
    (run / "unit-attempt-v3.py").write_bytes(unit.read_bytes())
    for source, suffix in ((sorted((run / "build-unit-v3").glob("*.cuda.o")), "cuda.o"),
                           (sorted((run / "build-unit-v3").glob("*.so")), "so")):
        assert len(source) == 1
        shutil.copy2(source[0], run / f"cuda-attempt-v3.{suffix}")
    (run / "cuda-source-v3.cu").write_text(created_source)
    cuda.write_text(created_source)
else:
    assert (run / "cuda-source-v3.cu").exists() and sha(cuda) == sha(run / "cuda-source-v3.cu")
    assert cuda.read_text() == created_source
    assert text.count(new) == 1
    assert sha(run / "cuda-attempt-v3.cu") == version4["cuda_sha256"]
    assert sha(run / "unit-attempt-v3.py") == version4["unit_sha256"]
assert "const int k_begin = blockIdx.y * (K / 2);" in created_source
assert "const int k_end = k_begin + K / 2;" in created_source
assert "uint32_t*>(input + k + pair)" in created_source
assert "mma_bf16(c0, c1, c2, c3," in created_source
objects = sorted((run / "build-unit-v3").glob("*.cuda.o"))
shared = sorted((run / "build-unit-v3").glob("*.so"))
assert len(objects) == 1 and len(shared) == 1
for source, suffix in ((objects[0], "cuda.o"), (shared[0], "so")):
    assert sha(source) == sha(run / f"cuda-attempt-v3.{suffix}")
failure_path = run / "unit-v3-result.json"
if failure_path.exists():
    prior = json.loads(failure_path.read_text())
    assert prior["status"] == "unit_failed_high_half_activation_out_of_bounds"
    assert prior["source_sha256"] == version4["cuda_sha256"]
    assert prior["raw_log_sha256"] == sha(run / "unit-v3.log")
else:
    failure = {
        "status": "unit_failed_high_half_activation_out_of_bounds",
        "exit_code": 1, "test_count": 1, "failures": 1,
        "raw_log": "unit-v3.log", "raw_log_sha256": sha(run / "unit-v3.log"),
        "observed_max_abs_diff": float(raw_difference),
        "failing_partial": {"route": 0, "split": 1},
        "partial_checks_observed": {
            "route0_split0": "passed", "route0_split1": "failed",
            "route8_split0_and_split1": "not_reached_after_first_failure",
        },
        "full_hidden_down_output_checks": 0,
        "source_review": "W1 input was x + blockIdx.y*2048 while k_begin also selected the high half. High-half reads started at x+4096.",
        "source": "cuda-attempt-v3.cu", "source_sha256": version4["cuda_sha256"],
        "unit_source": "unit-attempt-v3.py", "unit_source_sha256": sha(unit),
        "object": {"path": "cuda-attempt-v3.cuda.o", "bytes": objects[0].stat().st_size, "sha256": sha(objects[0])},
        "shared_object": {"path": "cuda-attempt-v3.so", "bytes": shared[0].stat().st_size, "sha256": sha(shared[0])},
        "is_official_numerical_result": False,
        "kernel_numerical_pass_or_fail_established": True,
        "h20a": "not_evaluated", "h20b": "not_evaluated",
        "official_correctness_cases_run": 0, "paired_timing_samples": 0,
        "tolerance_changed": False, "official_score": None, "candidate_created": False,
    }
    failure_path.write_text(json.dumps(failure, indent=2) + "\n")
assert sha(driver) == version4["driver_sha256"]
assert sha(unit) == version4["unit_sha256"]
audit = {
    "round": 48, "version": 5, "supersedes": "source-audit-v4.json",
    "source_audit_v4_sha256": sha(run / "source-audit-v4.json"),
    "cuda_revision": 3, "unit_revision": 3,
    "cuda_sha256": sha(cuda), "driver_sha256": sha(driver), "unit_sha256": sha(unit),
    "cuda_frozen": "cuda-source-v3.cu", "driver_frozen": "driver-source-v2.py",
    "unit_frozen": "unit-source-v4.py", "workspace_bytes": 405504,
    "unit_v1_raw_exit_code": 1, "unit_v2_raw_exit_code": 1, "unit_v3_raw_exit_code": 1,
    "unit_v3_failure": "observed high-half partial mismatch; duplicate activation offset",
    "unit_v3_faulty_cuda_sha256": version4["cuda_sha256"],
    "repair_phase": "cuda-and-audit-generated-if-audit-version-is-5",
    "only_activation_base_changed_in_this_repair": True,
    "k_begin_remains_global_for_full_k_coverage": True,
    "weight_half_offset_unchanged": True,
    "tolerance_or_reference_changed": False,
    "k_routes_gemm_shared_expert_reduced": False,
    "h20a_or_h20b_passed": None, "official_score_claimed": False, "candidate_created": False,
}
audit_path = run / "source-audit-v5.json"
if audit_path.exists():
    current = json.loads(audit_path.read_text())
    if "unit_v3_faulty_cuda_sha256" not in current:
        # Earlier helper execution stopped exactly after writing this draft audit.
        assert not (run / "freeze-unit-v4.py").exists()
        assert not (run / "launch-unit-v4.py").exists()
        current["unit_v3_faulty_cuda_sha256"] = version4["cuda_sha256"]
        current["repair_phase"] = "launcher-and-freezer-generated"
        audit_path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n")
    for key, expected in audit.items():
        if key != "repair_phase":
            assert current[key] == expected, (key, current[key], expected)
else:
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")

freezer = (run / "freeze-unit-v3.py").read_text()
for old_name, new_name in (
    ('"source-audit-v4.json"', '"source-audit-v5.json"'),
    ("build-unit-v3", "build-unit-v4"),
    ("w1-single-chain-sass-unit-v3", "w1-single-chain-sass-unit-v4"),
    ("resource-usage-unit-v3", "resource-usage-unit-v4"),
    ("sass-analysis-unit-v3", "sass-analysis-unit-v4"),
    ('"unit-v3-result.json"', '"unit-v4-result.json"'),
    ("unit-v3.log", "unit-v4.log"), ("sass-unit-v3", "sass-unit-v4"),
    ('"source_audit_version": 4,', '"source_audit_version": 5,'),
    ('"kind": "r048_v2_compiled_w1_c_use_graph",', '"kind": "r048_v3_compiled_w1_c_use_graph",'),
    ("Selected W1 v2 instructions.", "Selected W1 v3 instructions after single-offset repair."),
):
    assert old_name in freezer, old_name
    freezer = freezer.replace(old_name, new_name)
useless = """for prefix, key in (
    ("unit-v1-", "unit_sha256"),
):
"""
assert useless in freezer
freezer = freezer.replace(useless, "", 1)
dangling = '    assert sha(root / "tests/test_t1_mma_w1_split_probe.py") == audit[key]\n'
assert dangling in freezer
freezer = freezer.replace(dangling, "", 1)
(run / "freeze-unit-v4.py").write_text(freezer)

launcher = '''"""Run unit-v4 after the high-half activation address repair."""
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
'''
(run / "launch-unit-v4.py").write_text(launcher)
for script in (run / "freeze-unit-v4.py", run / "launch-unit-v4.py"):
    compile(script.read_text(), str(script), "exec")
print(json.dumps({
    "preserved_failed_attempt": "unit-v3-result.json", "raw_max_abs_diff": raw_difference,
    "old_cuda_sha256": version4["cuda_sha256"], "new_cuda_sha256": sha(cuda),
    "source_audit": "source-audit-v5.json", "next_launcher": "launch-unit-v4.py",
    "unit_unchanged": True, "driver_unchanged": True, "reference_unchanged": True,
    "h20a": "not_evaluated", "h20b": "not_evaluated", "official_score": None,
}, indent=2))
