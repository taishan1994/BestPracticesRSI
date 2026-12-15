"""Create an isolated, unexecuted N192 prototype from byte-verified C010."""
from pathlib import Path
import ast
import hashlib
import json
import shutil

run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
parent = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
target = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
expected = {
    'moe_fused_silu.cu': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
    'solution.py': '2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2',
    'reference.py': '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9',
    'check.py': 'eceb80649132c1c4d118593c66877e9809a7a76d92dd3486241b1a1900e98bc2',
    'benchmark.py': 'b25886a58ec30324fd792f8ec2029e4d55e5246cfa09ed50c7b35362dad5609d',
    'problem.yaml': '72e8b4986a7a5e2a94605d6410876e31fa2fd1b82e44100617f51bedd7fe8516',
    'shapes.py': '62984536e02bf78490bcbafad9f1a6543844fc4ac579d3a58ca24b147bed4fa9',
}
assert all(sha(parent / name) == value for name, value in expected.items())
assert not target.exists()
target.mkdir()
for name, value in expected.items():
    if name not in ('moe_fused_silu.cu', 'solution.py'):
        shutil.copyfile(parent / name, target / name)
        assert sha(target / name) == value
old_cuda = (parent / 'moe_fused_silu.cu').read_text()
new_cuda = old_cuda.replace('cutlass::gemm::GemmShape<128, 128, 32>',
                            'cutlass::gemm::GemmShape<128, 192, 32>')
assert old_cuda.count('cutlass::gemm::GemmShape<128, 128, 32>') == 2
assert new_cuda.count('cutlass::gemm::GemmShape<128, 192, 32>') == 2
assert 'cutlass::gemm::GemmShape<128, 128, 32>' not in new_cuda
# The second replacement intentionally includes the pair epilogue shape, not
# the independent warp shape. Tile M/K and warp/instruction/stages stay fixed.
for unchanged in (
    'cutlass::gemm::GemmShape<64, 64, 32>',
    'cutlass::gemm::GemmShape<16, 8, 16>',
    'cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly',
    'workspace.lda[e] = 4096;',
    'auto blocks = Operation::sufficient();',
    'const float gate = __bfloat162float(__float2bfloat16(pair[0]));',
    'const float up = __bfloat162float(__float2bfloat16(pair[1]));',
    'const int m = routed ? workspace.counts[e] : t;',
    '  4, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;',
):
    assert unchanged in new_cuda, unchanged
new_cuda = new_cuda.replace(
    'C009 device-generated metadata for interleaved gate/up pair-reducing SiLU grouped BF16 fused MoE forward',
    'N192 unexecuted prototype; C010 device groups and pair-reduced BF16 math')
old_solution = (parent / 'solution.py').read_text()
new_solution = old_solution.replace('C010: device-generated grouped metadata with the fixed weight leading dimension.',
    'Unexecuted N192 grouped tile prototype with C010 math and metadata.')
assert new_solution != old_solution
new_solution = new_solution.replace('glm52_moe_c010_device_groups_lda', 'glm52_moe_n192_prototype')
assert new_solution.count('glm52_moe_n192_prototype') == 1
assert 'KERNELBENCH_BUILD_DIR' in new_solution
assert '_version' in new_solution and 'def load_state_dict' in new_solution and 'def _apply' in new_solution
ast.parse(new_solution)
(target / 'moe_fused_silu.cu').write_text(new_cuda)
(target / 'solution.py').write_text(new_solution)
for name in ('moe_fused_silu.cu', 'solution.py'):
    shutil.copyfile(target / name, run / ('n192-' + name + '-v1'))
lines = new_cuda.splitlines()
reference_lines = old_cuda.splitlines()
difference_indices = [idx for idx, (a, b) in enumerate(zip(reference_lines, lines), 1) if a != b]
assert len(lines) == len(reference_lines) and difference_indices == [31, 140]
assert new_cuda.replace('128, 192, 32', '128, 128, 32').replace(
    'N192 unexecuted prototype; C010 device groups and pair-reduced BF16 math',
    'C009 device-generated metadata for interleaved gate/up pair-reducing SiLU grouped BF16 fused MoE forward') == old_cuda
# Pure static mapping coverage for the pair-reduced accumulator layout.
def mapping(shape_m=128, shape_n=128, warp_m=64, warp_n=64):
    pairs = []
    for warp in range((shape_m // warp_m) * (shape_n // warp_n)):
        for lane in range(32):
            warp_mn = warp % ((shape_m // warp_m) * (shape_n // warp_n))
            for column in range(warp_n // 8):
                for row in range(warp_m // 8):
                    actual_pair = (warp_mn // (shape_m // warp_m)) * warp_n + 2 * (lane & 3)
                    token = (warp_mn % (shape_m // warp_m)) * warp_m + (lane >> 2) + 8 * row
                    pairs.append((token, actual_pair // 2 + 4 * column))
    return pairs
m_old, m_new = mapping(), mapping(shape_n=192)
assert len(m_old) == 32768 and len(set(m_old)) == 8192
assert len(m_new) == 49152 and len(set(m_new)) == 12288
# Direct fragment pair-output coordinates, before address-only column steps.
# Two M warps cover 128 token rows and two/three N warps independently cover
# 64/96 half-width hidden channels, with no omission or duplicate output.
assert set(m_old) == {(token, hidden) for token in range(128) for hidden in range(64)}
assert set(m_new) == {(token, hidden) for token in range(128) for hidden in range(96)}
record = {
    'kind': 'unexecuted_source_only_n192_prototype',
    'parent_sha256': expected,
    'candidate_created': False,
    'forward_count': 0,
    'compile_count': 0,
    'official_peak_fraction': None,
    'shape_order_preserved': (target / 'shapes.py').read_bytes() == (parent / 'shapes.py').read_bytes(),
    'official_reference_check_benchmark_hashes_unchanged': all(sha(target / name) == expected[name]
                                                              for name in ('reference.py', 'check.py', 'benchmark.py', 'problem.yaml', 'shapes.py')),
    'cuda_changed_lines_zero_based': [30, 139],
    'cuda_only_numeric_change': 'ThreadblockShape and PairReducingEpilogue Shape 128x128x32 -> 128x192x32',
    'warp_shape_unchanged': [64, 64, 32], 'instruction_shape_unchanged': [16, 8, 16], 'stages': 4,
    'counting_note': 'Fragment iteration-column store slots may cover overlapping pair addresses; direct unique outputs are 128*shape_n/2.',
    'sources': {},
}
for name in ('moe_fused_silu.cu', 'solution.py', 'reference.py', 'check.py', 'benchmark.py', 'problem.yaml', 'shapes.py'):
    record['sources'][name] = {'sha256': sha(target / name), 'bytes': (target / name).stat().st_size}
for name in ('n192-moe_fused_silu.cu-v1', 'n192-solution.py-v1'):
    assert sha(run / name) == sha(target / name.removeprefix('n192-').removesuffix('-v1'))
(run / 'source-audit-v1.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({'status': record['kind'], 'cuda_sha256': sha(target / 'moe_fused_silu.cu'),
                  'solution_sha256': sha(target / 'solution.py'), 'difference_lines': difference_indices,
                  'forward_count': 0, 'official_peak_fraction': None}, indent=2))
