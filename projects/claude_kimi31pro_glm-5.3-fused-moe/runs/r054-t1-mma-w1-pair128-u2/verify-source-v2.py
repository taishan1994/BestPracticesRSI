"""Freeze R054 identities with semantic AST unit-label checks; no CUDA import or canonical edit."""
from pathlib import Path
import ast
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
for helper in run.glob("*.py"):
    ast.parse(helper.read_text())
for kind, path in paths.items():
    assert path.is_file() and path.read_bytes() == (run / frozen[kind]).read_bytes(), kind
source = paths["cuda"].read_text()
parent = (run.parent / "r053-t1-mma-w1-pair128/cuda-source-v1.cu").read_text()
def region(text, start, end):
    return text[text.index(start):text.index(end)]


normalized = region(source, "template <bool First>", "__global__ void w1_finish").replace(
    """    // R053 used unroll 4 and needed 44 registers. Only W1 unroll is reduced here.
    #pragma unroll 2""", "    #pragma unroll 4")
assert normalized == region(parent, "template <bool First>", "__global__ void w1_finish")
assert region(source, "torch::Tensor fragment_pack_one", "int64_t workspace_bytes()") == region(parent, "torch::Tensor fragment_pack_one", "int64_t workspace_bytes()")
assert region(source, "torch::Tensor t1_forward", "std::vector<int64_t> mma_resource_probe()") == region(parent, "torch::Tensor t1_forward", "std::vector<int64_t> mma_resource_probe()")

def function_ast(path, name):
    return ast.dump(next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name))


assert function_ast(paths["driver"], "timed") == function_ast(run.parent / "r053-t1-mma-w1-pair128/driver-source-v1.py", "timed")
driver = paths["driver"].read_text()
assert '"w1_unroll_factor": 2' in driver and 'args.rounds != 5' in driver
assert '"gemv_over_baseline_time_ratio"] <= 0.90' in driver and '"gemv_median_ms"] <= 0.35' in driver
assert 'len(valid) >= 3' in driver and 'for seed in (42, 123, 456)' in driver
assert 'torch.empty(128 * 1024 * 1024, dtype=torch.uint8)' in driver
unit_tree = ast.parse(paths["unit"].read_text())
strings = [node.value for node in ast.walk(unit_tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
assert any("runs/r054-t1-mma-w1-pair128-u2/build-unit-v1" in value for value in strings), strings
assert "R054_TEST_BUILD_DIR" in strings and "mma8w1pair128u2" in strings
assert len([node for node in ast.walk(unit_tree) if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]) == 1
unit = paths["unit"].read_text()
for text in ("(13, packed[0], 63, 3)", "(0, packed[2], 64, 5)", "for k_piece in (0, 1)",
             "k_tile = 2 * k_group + k_piece", 'for route, expert in ((0, 13), (8, None))',
             'for split in range(2)', 'with self.assertRaisesRegex(RuntimeError, "16-byte aligned")'):
    assert text in unit, text
output = run / "source-audit-v1.json"
assert not output.exists()
report = {
    "round": 54, "hypothesis": "H26: only W1 unroll 4->2 from R053 pair128, preserving original K order and one FP32 chain",
    "canonical": {kind: str(path.relative_to(project if kind != "unit" else root)) for kind, path in paths.items()},
    "frozen": frozen, "source_sha256": {kind + "_sha256": sha(path) for kind, path in paths.items()},
    "parent_r053_cuda_sha256": sha(run.parent / "r053-t1-mma-w1-pair128/cuda-source-v1.cu"),
    "cuda_kernel_diff_only_unroll_and_descriptive_comment": True, "timed_function_ast_identical_to_r053": True,
    "host_preparation_attempts": ["Unlogged failed source-prep count guard before GPU", "prepare-sources-v1.log success", "verify-source-v1.log failed literal-path guard before GPU", "verify-source-v2.py semantic AST checks"],
    "formal_correctness_records": 0, "formal_timing_samples": 0, "candidate_created": False, "official_peak_fraction": None,
    "knowledge_uses": [],
}
assert report["parent_r053_cuda_sha256"] == "d2604a8db4d90b2d6f2ab2904eb231af7f5219e50cb28ad09f41bfd2084ed6dc"
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"passed": True, "source_sha256": report["source_sha256"], "scope": "source audit only; no CUDA execution", "formal_correctness_records": 0, "formal_timing_samples": 0}, indent=2))
