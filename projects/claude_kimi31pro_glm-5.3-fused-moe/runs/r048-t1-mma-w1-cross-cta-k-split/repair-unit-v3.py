"""Preserve unit-v2 failure and compare partials against raw source[K,N], not grouped gate/up."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old = json.loads((run / "source-audit-v3.json").read_text())
current = root / "tests/test_t1_mma_w1_split_probe.py"
text = current.read_text()
for path, expected in (
    (tools / "t1_packed_mma_w1_split_probe.cu", old["v2_cuda_sha256"]),
    (run / "cuda-source-v2.cu", old["v2_cuda_sha256"]),
    (tools / "t1_packed_mma_w1_split_probe.py", old["driver_source_sha256"]),
    (current, old["unit_v2_source_sha256"]),
):
    assert sha(path) == expected, (path, sha(path), expected)
log = (run / "unit-v2.log").read_text()
launcher = json.loads((run / "unit-v2.log.launcher.json").read_text())
assert launcher["exit_code"] == 1
assert "AssertionError: 0.08972601592540741 not less than 0.002" in log
assert "partial route=0 split=0" in log
old_block = """            for route, expert in ((0, 13), (8, None)):
                plain = (w1s[0].t().contiguous() if expert is None else w1[expert].t().contiguous())
                plain = plain.reshape(i, 2, h).permute(1, 0, 2).reshape(h, h)
                for split in range(2):
                    begin = split * (h // 2)
                    expected_part = x[:, begin:begin + h // 2].float() @ plain[:, begin:begin + h // 2].float().t()
                    difference = (actual_partial[split, route] - expected_part[0]).abs().max().item()
                    self.assertLess(difference, 0.002,
                                    f"partial route={route} split={split} difference={difference}")
"""
new_block = """            for route, expert in ((0, 13), (8, None)):
                # Partial N is the original interleaved [gate0,up0,...] layout,
                # not the grouped [all gate, all up] layout used by full reference.
                source = w1s[0] if expert is None else w1[expert]
                for split in range(2):
                    begin = split * (h // 2)
                    expected_part = x[:, begin:begin + h // 2].float() @ source[begin:begin + h // 2].float()
                    difference = (actual_partial[split, route] - expected_part[0]).abs().max().item()
                    self.assertLess(difference, 0.002,
                                    f"partial route={route} split={split} difference={difference}")
"""
assert text.count(old_block) == 1
# The original full tensor reference remains unchanged below this added check.
assert text.count("accum = x.float() @ plain.float().t()") == 1
for name in ("unit-attempt-v2.py", "unit-v2-result.json", "unit-source-v4.py",
             "source-audit-v4.json", "freeze-unit-v3.py"):
    assert not (run / name).exists(), name
(run / "unit-attempt-v2.py").write_text(text)
objects = sorted((run / "build-unit-v2").glob("*.cuda.o"))
shared = sorted((run / "build-unit-v2").glob("*.so"))
assert len(objects) == 1 and len(shared) == 1
failure = {
    "status": "unit_partial_reference_disagreement_before_output_checks",
    "exit_code": 1, "test_count": 1, "failures": 1,
    "observed_max_abs_diff": 0.08972601592540741,
    "failing_partial": {"route": 0, "split": 0},
    "unittest_seconds_including_compilation": 52.745,
    "is_official_timing_sample": False,
    "unit_log_sha256": sha(run / "unit-v2.log"),
    "source": "unit-attempt-v2.py", "source_sha256": sha(current),
    "object": {"path": str(objects[0].relative_to(run)), "bytes": objects[0].stat().st_size,
               "sha256": sha(objects[0])},
    "shared_object": {"path": str(shared[0].relative_to(run)), "bytes": shared[0].stat().st_size,
                      "sha256": sha(shared[0])},
    "reference_review": "The added diagnostic used grouped gate/up rows as if they were original interleaved partial N columns. Replace only that new reference with raw source[K,N]; the pre-existing full reference and all kernel computations are unchanged.",
    "kernel_numerical_pass_or_fail_established": False,
    "h20a": "not_evaluated", "h20b": "not_evaluated",
    "official_correctness_cases_run": 0, "paired_timing_samples": 0,
    "tolerance_changed": False, "kernel_or_driver_changed_in_next_attempt": False,
    "official_score": None, "candidate_created": False,
}
updated = text.replace(old_block, new_block, 1)
assert sha(tools / "t1_packed_mma_w1_split_probe.cu") == old["v2_cuda_sha256"]
(run / "unit-source-v4.py").write_text(updated)
current.write_text(updated)
assert sha(current) == sha(run / "unit-source-v4.py")
audit = {
    "round": 48, "version": 4, "supersedes": "source-audit-v3.json",
    "source_audit_v3_sha256": sha(run / "source-audit-v3.json"),
    "cuda_revision": 2, "unit_revision": 3,
    "cuda_sha256": old["v2_cuda_sha256"],
    "driver_sha256": old["driver_source_sha256"],
    "unit_sha256": sha(current),
    "cuda_frozen": "cuda-source-v2.cu",
    "driver_frozen": "driver-source-v2.py",
    "unit_frozen": "unit-source-v4.py",
    "workspace_bytes": 405504,
    "unit_v1_raw_exit_code": 1, "unit_v2_raw_exit_code": 1,
    "unit_v2_reference_layout_repair_only": True,
    "canonical_cuda_or_driver_changed_in_this_repair": False,
    "official_tolerance_changed": False,
    "h20a_or_h20b_passed": None,
    "official_score_claimed": False, "candidate_created": False,
}
(run / "unit-v2-result.json").write_text(json.dumps(failure, indent=2) + "\n")
(run / "source-audit-v4.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")

freezer = (run / "freeze-unit-v2.py").read_text()
for a, b in (
    ('"source-audit-v3.json"', '"source-audit-v4.json"'),
    ('"v2_cuda_sha256"', '"cuda_sha256"'),
    ('"driver_source_sha256"', '"driver_sha256"'),
    ('"unit_v2_source_sha256"', '"unit_sha256"'),
    ("unit-v2.log", "unit-v3.log"), ('"build-unit-v2"', '"build-unit-v3"'),
    ("resource-usage-unit-v2", "resource-usage-unit-v3"),
    ("w1-single-chain-sass-unit-v2", "w1-single-chain-sass-unit-v3"),
    ("sass-analysis-unit-v2", "sass-analysis-unit-v3"),
    ("sass-unit-v2", "sass-unit-v3"), ("unit-v2-result.json", "unit-v3-result.json"),
    ('"source_audit_version": 3,', '"source_audit_version": 4,'),
):
    assert a in freezer, a
    freezer = freezer.replace(a, b)
(run / "freeze-unit-v3.py").write_text(freezer)
print(json.dumps({
    "preserved_failure": "unit-v2-result.json", "max_abs_diff": failure["observed_max_abs_diff"],
    "cuda_sha256": audit["cuda_sha256"], "new_unit_sha256": audit["unit_sha256"],
    "kernel_or_driver_changed": False, "h20a": "not_evaluated", "h20b": "not_evaluated",
}, indent=2))
