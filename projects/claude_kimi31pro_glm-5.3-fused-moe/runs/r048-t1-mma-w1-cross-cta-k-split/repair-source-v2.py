"""Freeze the unexecuted v1 draft and fix its omitted partial workspace extent."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
v1 = json.loads((run / "source-audit-v1.json").read_text())
for item in v1["outputs"]:
    assert sha(root / item["path"]) == item["sha256"], item
assert not (run / "build-unit-v1").exists()
assert not (run / "probe-v1.json").exists()
assert not (run / "unit-v1.log").exists()
path = project / "benchmarks/tools/t1_packed_mma_w1_split_probe.cu"
text = path.read_text()
old = "constexpr int GEMV_WORKSPACE_BYTES = GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES;"
new = ("constexpr int GEMV_WORKSPACE_BYTES = W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES;\n"
       'static_assert(GEMV_WORKSPACE_BYTES == 405504, "Full partial/hidden/down workspace is mandatory");')
assert text.count(old) == 1
updated = text.replace(old, new, 1)
assert "W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES" in updated
for name in ("cuda-source-v2.cu", "driver-source-v2.py", "unit-source-v2.py",
             "source-audit-v2.json"):
    assert not (run / name).exists(), name
# The previous canonical CUDA file has not been compiled or executed; v1 is
# frozen before replacing this working draft. No prior measured artifact moves.
(run / "cuda-source-v2.cu").write_text(updated)
(run / "driver-source-v2.py").write_bytes((project / "benchmarks/tools/t1_packed_mma_w1_split_probe.py").read_bytes())
(run / "unit-source-v2.py").write_bytes((root / "tests/test_t1_mma_w1_split_probe.py").read_bytes())
path.write_text(updated)
assert sha(run / "cuda-source-v2.cu") == sha(path)
assert (run / "build-unit-v1").exists() is False
report = {
    "round": 48,
    "version": 2,
    "supersedes": "source-audit-v1.json",
    "failure_boundary": "Unexecuted generated-v1 workspace extent omission caught by source review after generation, before any R048 build, GPU forward, unit or timed call.",
    "v1_bug": "GEMV_WORKSPACE_BYTES omitted W1_PARTIAL_BYTES and remained 110592 B instead of 405504 B.",
    "v1_status": "prelaunch_draft_not_h20a_or_h20b_failure",
    "v1_cuda_frozen_path": str((run / "cuda-source-v1.cu").relative_to(root)),
    "v1_cuda_sha256": sha(run / "cuda-source-v1.cu"),
    "v2_cuda_frozen_path": str((run / "cuda-source-v2.cu").relative_to(root)),
    "v2_cuda_sha256": sha(path),
    "canonical_cuda_path": str(path.relative_to(root)),
    "canonical_cuda_bytes": path.stat().st_size,
    "driver_source_sha256": sha(run / "driver-source-v2.py"),
    "unit_source_sha256": sha(run / "unit-source-v2.py"),
    "driver_and_unit_content_changed": False,
    "generator_v1_sha256": sha(run / "generate-source-v1.py"),
    "partial_bytes": 294912,
    "hidden_bytes": 36864,
    "down_bytes": 73728,
    "workspace_bytes": 405504,
    "compile_time_workspace_extent_check": 405504,
    "v2_is_the_only_execution_permitted_source": True,
    "new_binary_substantively_changed": False,
    "no_object_existed_to_compare": True,
    "cuda_compiled_or_executed_before_repair": False,
    "correctness_or_timing_samples_before_repair": 0,
    "w2_or_combine_math_changed": False,
    "h20a_or_h20b_passed": None,
    "official_score_claimed": False,
    "candidate_created": False,
}
(run / "source-audit-v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
