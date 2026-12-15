"""Freeze byte-identical R053 canonical sources and validate the H25/H20 invariants without CUDA import."""
from pathlib import Path
import ast
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
paths = {
    "cuda": tools / "t1_packed_mma_w1_pair128_probe.cu",
    "driver": tools / "t1_packed_mma_w1_pair128_probe.py",
    "unit": root / "tests/test_t1_mma_w1_pair128_probe.py",
}
frozen = {"cuda": run / "cuda-source-v1.cu", "driver": run / "driver-source-v1.py", "unit": run / "unit-source-v1.py"}
for path in paths.values():
    assert path.is_file(), path
for kind, path in paths.items():
    assert frozen[kind].read_bytes() == path.read_bytes(), kind
    ast.parse(path.read_text()) if kind != "cuda" else None
cuda = paths["cuda"].read_text()
for text in (
    "__launch_bounds__(THREADS)", "const uint4 b = __ldg(reinterpret_cast<const uint4*>(weights));",
    "source.size(0), k / 32, 2, 2, 4, 2, HIDDEN / 8, 8",
    "view.permute({0, 1, 6, 7, 4, 2, 3, 5})",
    "source.size(0), k / 32, HIDDEN / 8, 32, 2, 4",
    "view.permute({0, 5, 1, 6, 3, 2, 4})",
    "mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);",
    "mma_bf16(c0, c1, c2, c3, next_a0, 0u, next_a2, 0u, b.z, b.w);",
    "weights += static_cast<int64_t>(blockIdx.y) * (K / 64) * (HIDDEN / 8) * 256;",
    "weights += (HIDDEN / 8) * 256;",
    '+ lane * (First ? 8 : 4);',
    'reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0',
    "const int k_begin = blockIdx.y * (K / 2);",
    "const int k_end = k_begin + K / 2;",
    "blockIdx.y * (TOP_K + 1) * HIDDEN + global_m + 2 * lane",
    "const float gate_fp32 = low[2 * col] + high[2 * col];",
    "const float up_fp32 = low[2 * col + 1] + high[2 * col + 1];",
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
    "GEMV_WORKSPACE_BYTES == 405504",
):
    assert text in cuda, text
assert cuda.count("for (int k = k_begin; k < k_end; k += 32)") == 1
assert cuda.count("for (int k = 0; k < K; k += 16)") == 1
assert cuda.count("#pragma unroll 4") == 2

# Same timed function as the verified R052 driver; no sample, flush or ordering change.
driver = paths["driver"].read_text()
def function_ast(path, name):
    return ast.dump(next(node for node in ast.parse(path.read_text()).body
                         if isinstance(node, ast.FunctionDef) and node.name == name))
assert function_ast(paths["driver"], "timed") == function_ast(
    run.parent / "r052-t1-mma-w1-kmajor-fragment/driver-source-v1.py", "timed")
for text in (
    'default="mma8w1pair128"', 'args.rounds != 5',
    'for name in (("c010", "gemv") if round_index % 2 == 0 else ("gemv", "c010"))',
    'before is not None and before == after', 'for seed in (42, 123, 456)',
    'torch.empty(128 * 1024 * 1024, dtype=torch.uint8)',
    '"gemv_over_baseline_time_ratio"] <= 0.90', '"gemv_median_ms"] <= 0.35',
    'len(valid) >= 3', '"mma8w1pair128": ("t1_packed_mma_w1_pair128_probe.cu"',
):
    assert text in driver, text
unit = paths["unit"].read_text()
for text in (
    'tuple(packed[0].shape), (e, h // 32, h // 8, 32, 2, 4)',
    'tuple(packed[0].stride())', 'for k_piece in (0, 1)',
    'k_tile = 2 * k_group + k_piece', '(13, packed[0], 63, 3)', '(0, packed[2], 64, 5)',
    '(packed[0].data_ptr() | packed[2].data_ptr()) % 16, 0',
    'with self.assertRaisesRegex(RuntimeError, "16-byte aligned")',
    'for route, expert in ((0, 13), (8, None))', 'for split in range(2)',
    'actual = ext.forward(x, ids, route_weights, *packed, workspace)',
):
    assert text in unit, text
output = run / "source-audit-v1.json"
assert not output.exists()
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
report = {
    "round": 53, "hypothesis": "H25: paired original-order K16 fragments loaded by one aligned 128-bit B load; no dual accumulator",
    "canonical": {kind: str(path.relative_to(project if kind != "unit" else root)) for kind, path in paths.items()},
    "frozen": {kind: path.name for kind, path in frozen.items()},
    "source_sha256": {kind + "_sha256": sha(path) for kind, path in paths.items()},
    "parent_r052_cuda_sha256": sha(run.parent / "r052-t1-mma-w1-kmajor-fragment/cuda-source-v1.cu"),
    "timing_function_ast_identical_to_r052": True,
    "uuid_and_arch_set_by_run_logged_before_cuda_import": True,
    "no_formal_compute_or_timing_yet": True, "candidate_created": False, "official_peak_fraction": None,
    "knowledge_uses": [],
}
assert report["parent_r052_cuda_sha256"] == "b4f79f4501e66ae87020a6acb35ca7e2e65c6af278ec675763896e7d0dfb991f"
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"source_audit": "passed", "sha256": report["source_sha256"],
                  "formal_correctness_records": 0, "formal_timing_samples": 0}, indent=2))
