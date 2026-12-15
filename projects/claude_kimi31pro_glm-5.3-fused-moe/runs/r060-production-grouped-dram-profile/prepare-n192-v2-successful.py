"""Audit, never overwrite, sources left by the incomplete N192 preparation."""
from pathlib import Path
import ast
import hashlib
import json

run = Path(__file__).resolve().parent
project = run.parents[1]
parent = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
target = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
module = ast.parse((run / 'prepare-n192-v1.py').read_text())
expected = next(ast.literal_eval(node.value) for node in module.body
                if isinstance(node, ast.Assign)
                and any(isinstance(name, ast.Name) and name.id == 'expected' for name in node.targets))
assert expected['problem.yaml'] == '72e8b4986a7a5e2a94605d6410876e31fa2fd1b82e44100617f51bedd7fe8516'
assert all(sha(parent / name) == digest for name, digest in expected.items())
assert not (run / 'source-audit-v1.json').exists()
assert not (run / 'source-audit-v2.json').exists()
for generated, frozen in (('moe_fused_silu.cu', 'n192-moe_fused_silu.cu-v1'),
                          ('solution.py', 'n192-solution.py-v1')):
    assert (target / generated).read_bytes() == (run / frozen).read_bytes()
old_cuda = (parent / 'moe_fused_silu.cu').read_text()
new_cuda = (target / 'moe_fused_silu.cu').read_text()
assert old_cuda.count('GemmShape<128, 128, 32>') == 2
assert new_cuda.count('GemmShape<128, 192, 32>') == 2
assert 'GemmShape<128, 128, 32>' not in new_cuda
assert new_cuda.replace('128, 192, 32', '128, 128, 32').replace(
    'N192 unexecuted prototype; C010 device groups and pair-reduced BF16 math',
    'C009 device-generated metadata for interleaved gate/up pair-reducing SiLU grouped BF16 fused MoE forward') == old_cuda
old_solution = (parent / 'solution.py').read_text()
new_solution = (target / 'solution.py').read_text()
# Full parent inverse covers exactly the module docstring and extension name.
assert new_solution.replace('glm52_moe_n192_prototype', 'glm52_moe_c010_device_groups_lda').replace(
    'Unexecuted N192 grouped tile prototype with C010 math and metadata.',
    'C010: device-generated grouped metadata with the fixed weight leading dimension.') == old_solution
ast.parse(new_solution)
for name in expected:
    if name not in ('solution.py', 'moe_fused_silu.cu'):
        assert sha(target / name) == expected[name]
old_lines, new_lines = old_cuda.splitlines(), new_cuda.splitlines()
changed = [index for index, (old, new) in enumerate(zip(old_lines, new_lines), 1) if old != new]
assert len(old_lines) == len(new_lines) and changed == [31, 140, 453]
for text in ('GemmShape<64, 64, 32>', 'GemmShape<16, 8, 16>', 'workspace.lda[e] = 4096;',
             'const float gate = __bfloat162float(__float2bfloat16(pair[0]));',
             'const float up = __bfloat162float(__float2bfloat16(pair[1]));',
             'auto blocks = Operation::sufficient();'):
    assert old_cuda.count(text) == new_cuda.count(text)

def mapping(shape_n):
    shape_m, warp_m, warp_n = 128, 64, 64
    pairs = []
    count_m = shape_m // warp_m
    count_n = shape_n // warp_n
    raw_slots = []
    for warp in range(count_m * count_n):
        for instruction_m in range(warp_m // 16):
            for instruction_n in range(warp_n // 8):
                for lane in range(32):
                    for row_fragment in range(2):
                        for column_fragment in range(2):
                            raw_row = ((warp % count_m) * warp_m + instruction_m * 16
                                       + (lane >> 2) + row_fragment * 8)
                            raw_column = ((warp // count_m) * warp_n + instruction_n * 8
                                          + (lane & 3) * 2 + column_fragment)
                            raw_slots.append((warp, lane, raw_row, raw_column))
                            # Each raw output pair is exactly one hidden column.
                            assert 0 <= raw_column < shape_n
                            pairs.append((raw_row, raw_column // 2))
    assert len(raw_slots) == shape_m * shape_n
    assert len(set(raw_slots)) == shape_m * shape_n
    return pairs

for shape_n, hidden in ((128, 64), (192, 96)):
    slots = mapping(shape_n)
    assert len(slots) == 128 * hidden * 2
    assert len(set(slots)) == 128 * hidden
    assert set(slots) == {(token, channel) for token in range(128) for channel in range(hidden)}
    assert all(slots.count(slot) == 2 for slot in set(slots))
record = {
    'kind': 'unexecuted_source_only_n192_prototype',
    'candidate_created': False, 'forward_count': 0, 'compile_count': 0,
    'official_peak_fraction': None, 'native54': False, 'memcheck': False,
    'nine_audits': False, 'official_six_shape': False,
    'parent_sha256': expected,
    'cuda_changed_lines': changed,
    'cuda_changed_lines_zero_based': [line - 1 for line in changed],
    'cuda_only_instructional_change': 'ThreadblockShape and PairReducingEpilogue Shape: N128 -> N192',
    'warp_shape': [64, 64, 32], 'instruction_shape': [16, 8, 16], 'stages': 4,
    'host_mapping_unique_outputs': {'N128': 8192, 'N192': 12288},
    'host_mapping_scope': 'CPU enumeration of logical accumulator fragments only; not a GPU correctness, launch, resource or timing result',
    'host_mapping_basis': [
        'third_party/cutlass-4.3.5/include/cutlass/gemm/warp/mma_tensor_op.h:214-267',
        'third_party/cutlass-4.3.5/include/cutlass/epilogue/warp/tile_iterator_tensor_op.h:148-153',
    ],
    'failed_preparation_logs_retained': [
        'prepare-n192-v1.log', 'prepare-n192-v2.log', 'prepare-n192-v3.log',
        'prepare-n192-v4.log', 'prepare-n192-v5.log', 'prepare-n192-v6.log',
    ],
    'failed_mapping_helper_preserved': [
        'prepare-n192-v2-failed-mapping.py', 'prepare-n192-v2-failed-fragment-pair.py',
    ],
    'invariants': ['all dynamic routed/shared expert ids', 'full K', 'BF16 weights/inputs/output',
                   'FP32 GEMM accumulation', 'gate/up BF16 rounding before FP32 SiLU*up',
                   'identity/version packed weight invalidation', '_apply/load_state_dict handling',
                   'workspace stream key', 'fixed lda4096', 'device-only grouped scheduling'],
    'preservation_preparation_frequency': 0,
    'failed_preparation_logs_retained': ['prepare-n192-v1.log', 'prepare-n192-v2.log'],
    'sources': {},
}
for name in expected:
    record['sources'][name] = {'sha256': sha(target / name), 'bytes': (target / name).stat().st_size}
record['frozen_copies'] = {name: sha(run / name) for name in ('n192-moe_fused_silu.cu-v1', 'n192-solution.py-v1')}
(run / 'source-audit-v2.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({'kind': record['kind'], 'cuda_sha256': sha(target / 'moe_fused_silu.cu'),
                  'solution_sha256': sha(target / 'solution.py'), 'changed_lines': changed,
                  'host_mapping_unique_outputs': record['host_mapping_unique_outputs'],
                  'forward_count': 0, 'official_peak_fraction': None}, indent=2))
