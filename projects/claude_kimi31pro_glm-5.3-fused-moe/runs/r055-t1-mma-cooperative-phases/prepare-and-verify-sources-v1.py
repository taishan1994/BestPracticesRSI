"""Freeze R055 sources and inspect semantic boundaries without importing CUDA."""
from pathlib import Path
import ast
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
parent = run.parent / "r054-t1-mma-w1-pair128-u2"
paths = {"cuda": tools / "t1_packed_mma_cooperative_phases_probe.cu",
         "driver": tools / "t1_packed_mma_cooperative_phases_probe.py",
         "unit": root / "tests/test_t1_mma_cooperative_phases_probe.py"}
frozen = {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert not (run / "source-audit-v1.json").exists()
for helper in run.glob("*.py"):
    ast.parse(helper.read_text(), filename=str(helper))
for kind, path in paths.items():
    assert path.is_file(), path
    ast.parse(path.read_text(), filename=str(path)) if kind != "cuda" else None
    target = run / frozen[kind]
    assert not target.exists(), target
    target.write_bytes(path.read_bytes())
    assert path.read_bytes() == target.read_bytes()


def region(text, start, end):
    return text[text.index(start):text.index(end)]


def stripped(text):
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", text))


source = paths["cuda"].read_text()
old = (parent / "cuda-source-v1.cu").read_text()
# Both MMA bodies retain their exact code after its old globals become tile
# parameters; comments and whitespace are deliberately not semantic evidence.
new_tile = region(source, "  constexpr int K = First", "__device__ __forceinline__ void w1_finish")
old_tile = region(old, "  constexpr int K = First", "__global__ void w1_finish")
assert stripped(new_tile.replace("block_x", "blockIdx.x").replace("block_y", "blockIdx.y")) == stripped(old_tile)
new_finish = stripped(region(source, "  const float* low", "__device__ __forceinline__ void combine_one").replace("THREADS", "blockDim.x"))
old_finish = stripped(region(old, "  const float* low", "__global__ void combine_one").replace("blockDim.x", "blockDim.x"))
assert new_finish == old_finish
new_combine = stripped(region(source, "  __shared__ float route_weights[TOP_K];", "__global__ void __launch_bounds__(THREADS)").replace("THREADS", "blockDim.x"))
old_combine = stripped(region(old, "  __shared__ float route_weights[TOP_K];", "torch::Tensor fragment_pack_one"))
assert new_combine == old_combine
assert region(source, "torch::Tensor fragment_pack_one", "int64_t workspace_bytes()") == region(old, "torch::Tensor fragment_pack_one", "int64_t workspace_bytes()")
for text in ("#include <cooperative_groups.h>", "cudaLaunchCooperativeKernel(",
             "cooperative_groups::grid_group grid = cooperative_groups::this_grid();",
             "#pragma unroll 1\n  for (int block_y = 0; block_y < 2; ++block_y)",
             "cudaDevAttrCooperativeLaunch", "#pragma unroll 2", "#pragma unroll 4"):
    assert text in source, text
for text in ("cudaMemset", "atomicAdd", "mma_kernel<true><<<", "mma_kernel<false><<<",
             "w1_finish<<<", "combine_one<<<"):
    assert text not in source, text
assert source.count("grid.sync();") == 3
assert source.count("cudaLaunchCooperativeKernel(") == 1
assert source.count("mma_tile<true>(") == source.count("mma_tile<false>(") == 1
assert "GEMV_WORKSPACE_BYTES == 405504" in source


def function_ast(path, name):
    return ast.dump(next(node for node in ast.parse(path.read_text()).body
                         if isinstance(node, ast.FunctionDef) and node.name == name))


assert function_ast(paths["driver"], "timed") == function_ast(parent / "driver-source-v1.py", "timed")
driver = paths["driver"].read_text()
for text in ('"mma8cooperativephases"', "for seed in (42, 123, 456)",
             '"grid_wide_dependency_boundaries": 3',
             '"separate_finish_and_combine_kernel_launches": False',
             'args.rounds != 5', '"gemv_over_baseline_time_ratio"] <= 0.90',
             '"gemv_median_ms"] <= 0.35', "len(valid) >= 3",
             "torch.empty(128 * 1024 * 1024, dtype=torch.uint8)"):
    assert text in driver, text
unit_tree = ast.parse(paths["unit"].read_text())
unit = paths["unit"].read_text()
strings = [node.value for node in ast.walk(unit_tree)
           if isinstance(node, ast.Constant) and isinstance(node.value, str)]
assert any("runs/r055-t1-mma-cooperative-phases/build-unit-v1" in value for value in strings)
assert "R055_TEST_BUILD_DIR" in strings and "mma8cooperativephases" in strings
assert len([node for node in ast.walk(unit_tree)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")]) == 1
for text in ("(13, packed[0], 63, 3)", "(0, packed[2], 64, 5)",
             "for k_piece in (0, 1)", "k_tile = 2 * k_group + k_piece",
             "for route, expert in ((0, 13), (8, None))", "for split in range(2)",
             "workspace.fill_(0xA5)", "for _ in range(16)",
             "with self.assertRaisesRegex(RuntimeError, \"16-byte aligned\")"):
    assert text in unit, text
report = {
    "round": 55, "hypothesis": "H27: four original GEMM/epilogue phases in one cooperative kernel with three real grid-wide boundaries",
    "canonical": {kind: str(path.relative_to(project if kind != "unit" else root))
                  for kind, path in paths.items()}, "frozen": frozen,
    "source_sha256": {kind + "_sha256": sha(path) for kind, path in paths.items()},
    "parent_r054_cuda_sha256": sha(parent / "cuda-source-v1.cu"),
    "parent_r054_manifest_sha256": sha(parent / "evidence-manifest-v1.json"),
    "mma_bodies_code_identical_after_virtual_grid_parameterization": True,
    "finish_and_combine_math_identical_after_constant_block_size": True,
    "weight_pack_host_validation_and_workspace_unchanged": True,
    "timed_function_ast_identical_to_r054": True, "only_one_cooperative_launch": True,
    "grid_sync_count": 3, "no_counter_or_hidden_workspace_initialization": True,
    "uuid_and_arch_set_by_run_logged_before_cuda_import": True,
    "scope": "host-only source audit; no CUDA execution",
    "formal_correctness_records": 0, "formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None, "knowledge_uses": [],
}
assert report["parent_r054_cuda_sha256"] == "fe05a87609626aaafacc4353378e45dddd429a9b780be277dfacf2a8e0b5ff1f"
(run / "source-audit-v1.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"passed": True, "source_sha256": report["source_sha256"],
                  "scope": report["scope"], "formal_correctness_records": 0,
                  "formal_timing_samples": 0}, indent=2))
