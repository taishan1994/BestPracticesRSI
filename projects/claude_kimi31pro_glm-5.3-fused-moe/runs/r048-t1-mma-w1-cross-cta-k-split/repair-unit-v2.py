"""Preserve failed unit-v1 and fix only its half-K reference operand slicing."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v2.json").read_text())
for path, key in (
    (tools / "t1_packed_mma_w1_split_probe.cu", "v2_cuda_sha256"),
    (run / "cuda-source-v2.cu", "v2_cuda_sha256"),
    (tools / "t1_packed_mma_w1_split_probe.py", "driver_source_sha256"),
):
    assert sha(path) == audit[key], (path, key)
unit_path = root / "tests/test_t1_mma_w1_split_probe.py"
original = unit_path.read_text()
assert sha(unit_path) == audit["unit_source_sha256"]
launcher = json.loads((run / "unit-v1.log.launcher.json").read_text())
unit_log = (run / "unit-v1.log").read_text()
assert launcher["exit_code"] == 1
assert "RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x4096 and 2048x4096)" in unit_log
assert "Ran 1 test in 50.395s" in unit_log and "FAILED (errors=1)" in unit_log
old = "expected_part = x.float() @ plain[:, begin:begin + h // 2].float().t()"
new = "expected_part = x[:, begin:begin + h // 2].float() @ plain[:, begin:begin + h // 2].float().t()"
assert original.count(old) == 1
assert original.index("actual = ext.forward(") < original.index(old)
for name in ("unit-attempt-v1.py", "unit-v1-result.json", "unit-source-v3.py",
             "source-audit-v3.json", "freeze-unit-v2.py"):
    assert not (run / name).exists(), name
(run / "unit-attempt-v1.py").write_text(original)
objects = sorted((run / "build-unit-v1").glob("*.cuda.o"))
shared = sorted((run / "build-unit-v1").glob("*.so"))
assert len(objects) == 1 and len(shared) == 1
failure = {
    "status": "unit_fixture_error_before_partial_comparison",
    "exit_code": 1, "test_count": 1, "errors": 1,
    "python_unittest_seconds_including_compilation": 50.395,
    "is_official_timing_sample": False,
    "error": "The diagnostic reference passed full 4096-wide x to a 2048-wide half-K matrix.",
    "traceback_line_sha_preserved": True,
    "unit_log_sha256": sha(run / "unit-v1.log"),
    "unit_launcher_sha256": sha(run / "unit-v1.log.launcher.json"),
    "source_sha256": sha(unit_path),
    "frozen_source": str((run / "unit-attempt-v1.py").relative_to(root)),
    "object": {"path": str(objects[0].relative_to(run)), "bytes": objects[0].stat().st_size,
               "sha256": sha(objects[0])},
    "shared_object": {"path": str(shared[0].relative_to(run)), "bytes": shared[0].stat().st_size,
                      "sha256": sha(shared[0])},
    "cuda_source_sha256": audit["v2_cuda_sha256"],
    "driver_sha256": audit["driver_source_sha256"],
    "probe_forward_api_calls_reached_before_fixture_error": 1,
    "partial_values_compared_before_error": 0,
    "official_correctness_cases_run": 0,
    "paired_timing_samples": 0,
    "h20a": "not_evaluated", "h20b": "not_evaluated",
    "unit_passed": False, "official_score": None, "candidate_created": False,
    "next": "Only slice x by the same begin/end K range in the unit's diagnostic partial reference; no kernel, driver or tolerance change.",
}
updated = original.replace(old, new, 1)
assert sha(tools / "t1_packed_mma_w1_split_probe.cu") == audit["v2_cuda_sha256"]
(run / "unit-source-v3.py").write_text(updated)
unit_path.write_text(updated)
assert sha(unit_path) == sha(run / "unit-source-v3.py")
source_audit = {
    "round": 48, "version": 3,
    "supersedes": "source-audit-v2.json",
    "source_audit_v2_sha256": sha(run / "source-audit-v2.json"),
    "v2_cuda_sha256": audit["v2_cuda_sha256"],
    "cuda_source_path": str((run / "cuda-source-v2.cu").relative_to(root)),
    "driver_source_sha256": audit["driver_source_sha256"],
    "driver_source_path": str((run / "driver-source-v2.py").relative_to(root)),
    "unit_v1_source_sha256": audit["unit_source_sha256"],
    "unit_v2_source_sha256": sha(unit_path),
    "frozen_unit_source_path": str((run / "unit-source-v3.py").relative_to(root)),
    "unit_source_revision": 2,
    "cuda_or_driver_changed_for_fixture_repair": False,
    "official_tolerance_changed": False,
    "workspace_bytes": 405504,
    "unit_v1_error_boundary": "One probe.forward API call was reached in the unit, but the diagnostic half-K reference failed before any partial numeric comparison; not a kernel numerical pass/fail or an official stress case.",
    "unit_v1_raw_log": "unit-v1.log", "unit_v1_raw_exit_code": 1,
    "official_score_claimed": False, "candidate_created": False,
    "h20a_or_h20b_passed": None,
}
(run / "unit-v1-result.json").write_text(json.dumps(failure, indent=2) + "\n")
(run / "source-audit-v3.json").write_text(json.dumps(source_audit, ensure_ascii=False, indent=2) + "\n")

# Preserve the unexecuted v1 freeze draft; derive an attempt-v2 freezer only.
freezer = (run / "freeze-unit-v1.py").read_text()
for old_value, new_value in (
    ('"source-audit-v2.json"', '"source-audit-v3.json"'),
    ('"unit_source_sha256"', '"unit_v2_source_sha256"'),
    ("unit-v1.log", "unit-v2.log"),
    ('"build-unit-v1"', '"build-unit-v2"'),
    ("resource-usage-unit-v1", "resource-usage-unit-v2"),
    ("sass-analysis-unit-v1", "sass-analysis-unit-v2"),
    ("w1-single-chain-sass-unit-v1", "w1-single-chain-sass-unit-v2"),
    ("sass-unit-v1", "sass-unit-v2"),
    ("unit-v1-result.json", "unit-v2-result.json"),
    ('"source_audit_version": 2,', '"source_audit_version": 3,'),
):
    assert old_value in freezer, old_value
    freezer = freezer.replace(old_value, new_value)
(run / "freeze-unit-v2.py").write_text(freezer)
print(json.dumps({
    "unit_v1_failure": str(run / "unit-v1-result.json"),
    "failed_object_sha256": failure["object"]["sha256"],
    "failed_shared_object_sha256": failure["shared_object"]["sha256"],
    "frozen_new_unit_sha256": source_audit["unit_v2_source_sha256"],
    "cuda_unchanged": source_audit["cuda_or_driver_changed_for_fixture_repair"] is False,
    "h20a": "not_evaluated", "h20b": "not_evaluated",
}, indent=2))
