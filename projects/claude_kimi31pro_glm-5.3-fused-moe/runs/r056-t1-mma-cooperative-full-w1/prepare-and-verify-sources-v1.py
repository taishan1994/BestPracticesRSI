"""Freeze R056 and prove its isolated virtual-grid transformation without CUDA."""
from pathlib import Path
import ast
import collections
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / 'benchmarks/tools'
parent = run.parent / 'r055-t1-mma-cooperative-phases'
paths = {'cuda': tools / 't1_packed_mma_cooperative_full_w1_probe.cu',
         'driver': tools / 't1_packed_mma_cooperative_full_w1_probe.py',
         'unit': root / 'tests/test_t1_mma_cooperative_full_w1_probe.py'}
frozen = {'cuda': 'cuda-source-v1.cu', 'driver': 'driver-source-v1.py', 'unit': 'unit-source-v1.py'}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert not (run / 'source-audit-v1.json').exists()
assert (run / 'diagnosis-before.md').is_file()
for helper in run.glob('*.py'):
    ast.parse(helper.read_text(), filename=str(helper))
for kind, path in paths.items():
    assert path.is_file()
    if kind != 'cuda':
        ast.parse(path.read_text(), filename=str(path))
    target = run / frozen[kind]
    if not target.exists():
        target.write_bytes(path.read_bytes())
    # A retained frozen snapshot is verified, never silently overwritten on retry.
    assert target.read_bytes() == path.read_bytes(), target


def region(text, start, end):
    return text[text.index(start):text.index(end)]


source = paths['cuda'].read_text()
parent_source = (parent / 'cuda-source-v1.cu').read_text()
# The computational body is identical after the new global-grid tile mapping.
assert region(source, '  constexpr int K = First', '__device__ __forceinline__ void w1_finish') == region(parent_source, '  constexpr int K = First', '__device__ __forceinline__ void w1_finish')
assert region(source, '  const float* low', '__device__ __forceinline__ void combine_one') == region(parent_source, '  const float* low', '__device__ __forceinline__ void combine_one')
assert region(source, '  __shared__ float route_weights[TOP_K];', '__global__ void __launch_bounds__') == region(parent_source, '  __shared__ float route_weights[TOP_K];', '__global__ void __launch_bounds__')
assert region(source, 'torch::Tensor fragment_pack_one', 'int64_t workspace_bytes()') == region(parent_source, 'torch::Tensor fragment_pack_one', 'int64_t workspace_bytes()')
for text in ('#include <cooperative_groups.h>', 'constexpr int W2_BLOCKS = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;',
             'constexpr int W1_VIRTUAL_BLOCKS = 2 * W2_BLOCKS;', 'constexpr int GRID_BLOCKS = 6 * 188;',
             '__launch_bounds__(THREADS, 6)',
             'for (int tile = blockIdx.x; tile < W1_VIRTUAL_BLOCKS; tile += GRID_BLOCKS)',
             'const int block_x = tile % W2_BLOCKS;', 'const int block_y = tile / W2_BLOCKS;',
             'cudaDevAttrCooperativeLaunch', 'cudaLaunchCooperativeKernel(',
             'if (blockIdx.x < W2_BLOCKS)', '#pragma unroll 2', '#pragma unroll 4'):
    assert text in source, text
assert source.count('grid.sync();') == 3
assert source.count('cudaLaunchCooperativeKernel(') == 1
assert source.count('mma_tile<true>(') == source.count('mma_tile<false>(') == 1
for text in ('cudaMemset', 'atomicAdd', 'mma_kernel<true><<<', 'mma_kernel<false><<<',
             'w1_finish<<<', 'combine_one<<<'):
    assert text not in source
assert 'GEMV_WORKSPACE_BYTES == 405504' in source
mapping = [(tile % 576, tile // 576) for physical in range(1128)
           for tile in range(physical, 1152, 1128)]
# Host enumeration follows physical CTA order, not global virtual tile order.
# Verify the complete unique bijection independently of that traversal order.
assert len(mapping) == len(set(mapping)) == 1152
assert set(mapping) == {(x, y) for y in range(2) for x in range(576)}
assert collections.Counter(sum(1 for tile in range(physical, 1152, 1128)) for physical in range(1128)) == {1: 1104, 2: 24}


def function_ast(path, name):
    tree = ast.parse(path.read_text())
    return ast.dump(next(node for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == name))


assert function_ast(paths['driver'], 'timed') == function_ast(run.parent / 'r054-t1-mma-w1-pair128-u2/driver-source-v1.py', 'timed')
driver = paths['driver'].read_text()
for text in ('"mma8coopfullw1"', 't1_packed_mma_cooperative_full_w1_probe.cu',
             '"physical_grid": [1128, 1, 1]', '"w1_virtual_grid": [576, 2, 1]',
             '"grid_wide_dependency_boundaries": 3', 'for seed in (42, 123, 456)',
             'args.rounds != 5', '"gemv_over_baseline_time_ratio"] <= 0.90', '"gemv_median_ms"] <= 0.35',
             'len(valid) >= 3', 'torch.empty(128 * 1024 * 1024, dtype=torch.uint8)'):
    assert text in driver, text
unit = paths['unit'].read_text()
for text in ('R056_TEST_BUILD_DIR', 'runs/r056-t1-mma-cooperative-full-w1/build-unit-v1',
             'import t1_packed_mma_cooperative_full_w1_probe as probe', '"mma8coopfullw1"',
             'self.assertLessEqual(values[0], 40', 'self.assertGreaterEqual(values[1], 6',
             'self.assertEqual(values[3], 32', 'self.assertEqual(values[7], 1128)',
             '(13, packed[0], 63, 3)', '(0, packed[2], 64, 5)',
             'for k_piece in (0, 1)', 'for route, expert in ((0, 13), (8, None))',
             'workspace.fill_(0xA5)', 'for _ in range(16)', 'x.mul_(1.25)', 'ids[0, 0] = 17',
             'with self.assertRaisesRegex(RuntimeError, "16-byte aligned")'):
    assert text in unit, text
unit_tree = ast.parse(unit)
assert len([node for node in ast.walk(unit_tree) if isinstance(node, ast.FunctionDef)
            and node.name.startswith('test_')]) == 1
result = {
    'round': 56, 'hypothesis': 'H28: 1128-resident-CTA mapping covers original 1152 W1 tiles, then finish/576 W2/combine in one real cooperative kernel',
    'canonical': {kind: str(path.relative_to(root if kind == 'unit' else project)) for kind, path in paths.items()},
    'frozen': frozen, 'source_sha256': {kind + '_sha256': sha(path) for kind, path in paths.items()},
    'parent_r055_cuda_sha256': sha(parent / 'cuda-source-v1.cu'),
    'parent_r055_manifest_sha256': sha(parent / 'evidence-manifest-v1.json'),
    'mma_bodies_finish_combine_pack_and_host_validation_unchanged': True,
    'timed_function_ast_identical_to_r054_and_r055': True,
    'w1_virtual_to_physical_mapping': mapping,
    'physical_ctas_with_one_w1_virtual_tile': 1104, 'physical_ctas_with_two_w1_virtual_tiles': 24,
    'physical_grid': [1128, 1, 1], 'w1_virtual_grid': [576, 2, 1],
    'grid_sync_count': 3, 'only_one_cooperative_launch': True,
    'preregistered_registers': 40, 'preregistered_theoretical_minimum_ctas_per_sm': 6,
    'workspace_bytes': 405504, 'no_counter_hidden_initialization_or_cache': True,
    'no_early_return_or_noncooperative_fallback': True,
    'scope': 'host-only source audit and exact mapping proof; no CUDA compilation or forward',
    'unit_executed': False, 'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'knowledge_uses': [], 'other_models_or_website_optimization_traces_used': False,
}
(run / 'source-audit-v1.json').write_text(json.dumps(result, ensure_ascii=True, indent=2) + '\n')
print(json.dumps({'passed': True, 'scope': result['scope'], 'sources': result['source_sha256'],
                  'one_tile_ctas': 1104, 'two_tile_ctas': 24, 'virtual_tiles_covered': len(mapping),
                  'formal_correctness_records': 0, 'formal_timing_samples': 0}, indent=2))
