"""Freeze R054 source identities and verify that only W1 unroll differs from R053."""
from pathlib import Path
import ast
import functools
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
paths = {"cuda": tools / "t1_packed_mma_w1_pair128_u2_probe.cu",
         "driver": tools / "t1_packed_mma_w1_pair128_u2_probe.py",
         "unit": root / "tests/test_t1_mma_w1_pair128_u2_probe.py"}
frozen = {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
for kind, path in paths.items():
    assert path.is_file() and path.read_bytes() == (run / frozen[kind]).read_bytes(), kind
source = paths["cuda"].read_text()
parent = (run.parent / "r053-t1-mma-w1-pair128/cuda-source-v1.cu").read_text()
def region(text, begin, end):
    return text[text.index(begin):text.index(end)]


actual_kernel = region(source, "template <bool First>", "__global__ void w1_finish")
parent_kernel = region(parent, "template <bool First>", "__global__ void w1_finish")
assert actual_kernel.replace("""    // R053 used unroll 4 and needed 44 registers. Only W1 unroll is reduced here.
    #pragma unroll 2""", "    #pragma unroll 4") == parent_kernel
assert region(source, "torch::Tensor fragment_pack_one", "int64_t workspace_bytes()") == region(parent, "torch::Tensor fragment_pack_one", "int64_t workspace_bytes()")
assert region(source, "torch::Tensor t1_forward", "std::vector<int64_t> mma_resource_probe()") == region(parent, "torch::Tensor t1_forward", "std::vector<int64_t> mma_resource_probe()")
assert source.count("#pragma unroll 2") == 1 and source.count("#pragma unroll 4") == 1
assert "const uint4 b = __ldg(reinterpret_cast<const uint4*>(weights));" in source
assert source.count("mma_bf16(c0, c1, c2, c3, next_a0, 0u, next_a2, 0u, b.z, b.w);") == 1
assert "view.permute({0, 1, 6, 7, 4, 2, 3, 5})" in source
assert "reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0" in source
assert "const float gate_fp32 = low[2 * col] + high[2 * col];" in source
assert "GEMV_WORKSPACE_BYTES == 405504" in source

def function_ast(path, name):
    return ast.dump(next(node for node in ast.parse(path.read_text()).body
                         if isinstance(node, ast.FunctionDef) and node.name == name))


assert function_ast(paths["driver"], "timed") == function_ast(
    run.parent / "r053-t1-mma-w1-pair128/driver-source-v1.py", "timed")
driver = paths["driver"].read_text()
for text in ('"mma8w1pair128u2"', '"w1_unroll_factor": 2', 'args.rounds != 5',
             'torch.manual_seed(2026)', 'for seed in (42, 123, 456)',
             'torch.empty(128 * 1024 * 1024, dtype=torch.uint8)',
             '"gemv_over_baseline_time_ratio"] <= 0.90', '"gemv_median_ms"] <= 0.35', 'len(valid) >= 3'):
    assert text in driver, text
unit = paths["unit"].read_text()
for text in ('"r054-t1-mma-w1-pair128-u2"', '"R054_TEST_BUILD_DIR"', '"mma8w1pair128u2"',
             '(13, packed[0], 63, 3)', '(0, packed[2], 64, 5)', 'for k_piece in (0, 1)',
             'k_tile = 2 * k_group + k_piece', 'with self.assertRaisesRegex(RuntimeError, "16-byte aligned")',
             'for route, expert in ((0, 13), (8, None))', 'for split in range(2)'):
    assert text in unit, text
assert unit.count("    def test_") == 1
output = run / "source-audit-v1.json"
assert not output.exists()
report = {
    "round": 54, "hypothesis": "H26: retain H25 pair128 weight packing and original K order, reduce only W1 unroll 4 to 2 to meet 42-register/theoretical-six budget",
    "canonical": {kind: str(path.relative_to(project if kind != "unit" else root)) for kind, path in paths.items()},
    "frozen": frozen, "source_sha256": {kind + "_sha256": sha(path) for kind, path in paths.items()},
    "parent_r053_cuda_sha256": sha(run.parent / "r053-t1-mma-w1-pair128/cuda-source-v1.cu"),
    "cuda_diff_only_unroll_and_descriptive_comments": True, "timed_function_ast_identical_to_r053": True,
    "host_preparation_first_attempt": {"status": "failed_before_canonical_or_gpu", "reason": "expected the common W1/W2 a0,b.xy call once instead of twice; corrected only source-prep guard"},
    "formal_correctness_records": 0, "formal_timing_samples": 0, "candidate_created": False,
    "official_peak_fraction": None, "knowledge_uses": [],
}
assert report["parent_r053_cuda_sha256"] == "d2604a8db4d90b2d6f2ab2904eb231af7f5219e50cb28ad09f41bfd2084ed6dc"
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"passed": True, "source_sha256": report["source_sha256"], "scope": "source audit only", "formal_correctness_records": 0, "formal_timing_samples": 0}, indent=2))
