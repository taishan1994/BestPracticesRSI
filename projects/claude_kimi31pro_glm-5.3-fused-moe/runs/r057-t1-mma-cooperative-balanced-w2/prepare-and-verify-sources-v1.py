"""Host-only R057 source freeze, full W2 coverage and unchanged-protocol audit."""
from pathlib import Path
import ast
import collections
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / 'benchmarks/tools'
parent = run.parent / 'r056-t1-mma-cooperative-full-w1'
paths = {'cuda': tools / 't1_packed_mma_cooperative_balanced_w2_probe.cu',
         'driver': tools / 't1_packed_mma_cooperative_balanced_w2_probe.py',
         'unit': root / 'tests/test_t1_mma_cooperative_balanced_w2_probe.py'}
frozen = {'cuda': 'cuda-source-v1.cu', 'driver': 'driver-source-v1.py', 'unit': 'unit-source-v1.py'}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert not (run / 'source-audit-v1.json').exists()
assert (run / 'diagnosis-before.md').is_file()
placement = json.loads((run / 'placement-v1.json').read_text())
assert placement['device_uuid'] == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert placement['not_a_gemm_candidate'] and placement['not_official_score']
assert [item['smid_count_by_ctas'] for item in placement['observations']] == [{'3': 176, '4': 12}, {'6': 188}]
for helper in run.glob('*.py'):
    ast.parse(helper.read_text(), filename=str(helper))
for kind, path in paths.items():
    assert path.is_file()
    if kind != 'cuda':
        ast.parse(path.read_text(), filename=str(path))
    target = run / frozen[kind]
    if not target.exists():
        target.write_bytes(path.read_bytes())
    assert target.read_bytes() == path.read_bytes(), target


def region(text, start, end=None):
    suffix = text[text.index(start):]
    return suffix if end is None else suffix[:suffix.index(end)]


source = paths['cuda'].read_text()
parent_source = (parent / 'cuda-source-v1.cu').read_text()
# Only the W2 K-half computation/storage/combine and its physical-tile loop change.
for start, end in (('__device__ inline void mma_bf16', 'template <bool First>'),
                   ('  constexpr int K = First', '  float c0 = 0.0f'),
                   ('  if constexpr (First) {', '  } else {'),
                   ('__device__ __forceinline__ void w1_finish', '__device__ __forceinline__ void combine_one'),
                   ('  cooperative_groups::grid_group grid', '  grid.sync();'),
                   ('torch::Tensor fragment_pack_one', 'int64_t workspace_bytes()'),
                   ('void validate_fragment_weights', '}  // namespace')):
    assert region(source, start, end) == region(parent_source, start, end), start
assert region(source, '  // Every original W2 output tile executes both full K halves;', '  grid.sync();') != \
       region(parent_source, '  if (blockIdx.x < W2_BLOCKS)', '  grid.sync();')
for text in ('constexpr int W2_BLOCKS = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;',
             'constexpr int W1_VIRTUAL_BLOCKS = 2 * W2_BLOCKS;',
             'constexpr int GRID_BLOCKS = 6 * 188;', '__launch_bounds__(THREADS, 6)',
             'const int k_begin = block_y * (K / 2);', 'const int k_end = k_begin + K / 2;',
             'weights += static_cast<int64_t>(block_y) * (K / 32) * 128;',
             '#pragma unroll 4', 'for (int k = k_begin; k < k_end; k += 16)',
             'float* partial, BF16* hidden_out, float* down,',
             '(block_y * (TOP_K + 1) + route) * HIDDEN + local_m + 2 * lane',
             'down[(TOP_K + 1 + TOP_K) * HIDDEN + col]',
             'down[(TOP_K + 1 + route) * HIDDEN + col]',
             '__float2bfloat16(low_plus_high)',
             'cudaDevAttrCooperativeLaunch', 'cudaLaunchCooperativeKernel('):
    assert text in source, text
assert source.count('for (int tile = blockIdx.x; tile < W1_VIRTUAL_BLOCKS; tile += GRID_BLOCKS)') == 2
assert source.count('const int block_x = tile % W2_BLOCKS;') == 2
assert source.count('const int block_y = tile / W2_BLOCKS;') == 2
assert source.count('grid.sync();') == 3
assert source.count('cudaLaunchCooperativeKernel(') == 1
assert source.count('mma_tile<true>(') == source.count('mma_tile<false>(') == 1
assert source.count('__float2bfloat16(shared_down)') == 1
assert source.count('sum += __bfloat162float(__float2bfloat16(low_plus_high))') == 1
for text in ('cudaMemset', 'atomicAdd', 'mma_kernel<true><<<', 'mma_kernel<false><<<',
             'w1_finish<<<', 'combine_one<<<', 'if (blockIdx.x < W2_BLOCKS)'):
    assert text not in source, text
assert 'GEMV_WORKSPACE_BYTES == 626688' in source
mapping = [(tile % 576, tile // 576) for physical in range(1128)
           for tile in range(physical, 1152, 1128)]
assert len(mapping) == len(set(mapping)) == 1152
assert set(mapping) == {(x, y) for y in range(2) for x in range(576)}
assert collections.Counter(sum(1 for tile in range(physical, 1152, 1128)) for physical in range(1128)) == {1: 1104, 2: 24}
assert [(0, 1024), (1024, 2048)] == [(half * 1024, (half + 1) * 1024) for half in range(2)]


def function_ast(path, name):
    tree = ast.parse(path.read_text())
    return ast.dump(next(node for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == name))


assert function_ast(paths['driver'], 'timed') == function_ast(parent / 'driver-source-v1.py', 'timed')
driver = paths['driver'].read_text()
parent_driver = (parent / 'driver-source-v1.py').read_text()
assert region(driver, '        for seed in (42, 123, 456):', '        torch.manual_seed(2026)') == \
       region(parent_driver, '        for seed in (42, 123, 456):', '        torch.manual_seed(2026)')
assert region(driver, '        torch.manual_seed(2026)') == region(parent_driver, '        torch.manual_seed(2026)')
for text in ('"mma8coopbalancedw2"', 't1_packed_mma_cooperative_balanced_w2_probe.cu',
             '"physical_grid": [1128, 1, 1]', '"w1_virtual_grid": [576, 2, 1]',
             '"w2_virtual_grid": [576, 2, 1]', '"w2_fp32_partial_bytes": 294912',
             '"workspace_bytes": 626688', '"grid_wide_dependency_boundaries": 3',
             'args.rounds != 5', '"gemv_over_baseline_time_ratio"] <= 0.90',
             '"gemv_median_ms"] <= 0.35', 'len(valid) >= 3',
             'torch.empty(128 * 1024 * 1024, dtype=torch.uint8)'):
    assert text in driver, text
unit = paths['unit'].read_text()
parent_unit = (parent / 'unit-source-v1.py').read_text()
assert region(unit, '            def reference():', '            expected, expected_hidden, expected_down') == \
       region(parent_unit, '            def reference():', '            expected, expected_hidden, expected_down')
for text in ('R057_TEST_BUILD_DIR', 'runs/r057-t1-mma-cooperative-balanced-w2/build-unit-v1',
             'import t1_packed_mma_cooperative_balanced_w2_probe as probe', '"mma8coopbalancedw2"',
             'self.assertLessEqual(values[0], 40', 'self.assertGreaterEqual(values[1], 6',
             'self.assertEqual(values[3], 32', 'self.assertEqual(values[7], 1128)',
             '(13, packed[0], 63, 3)', '(0, packed[2], 64, 5)',
             'for half, k_group, n_tile in ((0, 7, 3), (1, 63, 7))',
             'half * 64 + k_group', 'reshape(2, 9, h)', 'actual_down_parts[split, route:route+1]',
             'source[split*i//2:(split+1)*i//2]', 'for split in range(2)',
             'workspace.fill_(0xA5)', 'for _ in range(16)', 'x.mul_(1.25)', 'ids[0, 0] = 17',
             'with self.assertRaisesRegex(RuntimeError, "16-byte aligned")'):
    assert text in unit, text
unit_tree = ast.parse(unit)
assert len([node for node in ast.walk(unit_tree) if isinstance(node, ast.FunctionDef)
            and node.name.startswith('test_')]) == 1
result = {
    'round': 57, 'hypothesis': 'H29: every W2 tile runs both K1024 FP32 half-chains over 1128 resident CTAs and merges low+high with fixed BF16 down/route rounding',
    'canonical': {kind: str(path.relative_to(root if kind == 'unit' else project)) for kind, path in paths.items()},
    'frozen': frozen, 'source_sha256': {kind + '_sha256': sha(path) for kind, path in paths.items()},
    'parent_r056_cuda_sha256': sha(parent / 'cuda-source-v1.cu'),
    'parent_r056_manifest_sha256': sha(parent / 'evidence-manifest-v1.json'),
    'placement_sha256': sha(run / 'placement-v1.json'),
    'mma_helper_w1_body_finish_pack_and_host_validation_unchanged': True,
    'reference_correctness_and_timing_main_regions_unchanged': True,
    'w1_and_w2_virtual_to_physical_mapping': mapping,
    'physical_ctas_with_one_virtual_tile': 1104, 'physical_ctas_with_two_virtual_tiles': 24,
    'w2_half_intervals': [[0, 1024], [1024, 2048]], 'w2_union_k': 2048,
    'physical_grid': [1128, 1, 1], 'w1_virtual_grid': [576, 2, 1], 'w2_virtual_grid': [576, 2, 1],
    'grid_sync_count': 3, 'only_one_cooperative_launch': True,
    'preregistered_registers': 40, 'preregistered_theoretical_minimum_ctas_per_sm': 6,
    'workspace_bytes': 626688, 'w1_partial_bytes': 294912, 'hidden_bytes': 36864, 'w2_partial_bytes': 294912,
    'no_counter_hidden_initialization_or_cache': True,
    'no_early_return_or_noncooperative_fallback': True,
    'placement_scope': 'Distinct SMID-only microkernel; no GEMM timing, active-occupancy utilization or hardware-bandwidth claim',
    'scope': 'host-only source audit and exact mapping proof; no CUDA compilation or forward',
    'unit_executed': False, 'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'knowledge_uses': [], 'other_models_or_website_optimization_traces_used': False,
}
(run / 'source-audit-v1.json').write_text(json.dumps(result, ensure_ascii=True, indent=2) + '\n')
print(json.dumps({'passed': True, 'scope': result['scope'], 'sources': result['source_sha256'],
                  'one_tile_ctas': 1104, 'two_tile_ctas': 24,
                  'w2_virtual_tiles_covered': len(mapping), 'workspace_bytes': 626688,
                  'formal_correctness_records': 0, 'formal_timing_samples': 0}, indent=2))
