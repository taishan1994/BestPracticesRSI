"""Pre-register and freeze R058, preserving R057's failed object and full W2 math."""
from pathlib import Path
import ast
import collections
from datetime import datetime, timezone
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / 'benchmarks/tools'
parent = run.parent / 'r057-t1-mma-cooperative-balanced-w2'
parent_paths = {'cuda': tools / 't1_packed_mma_cooperative_balanced_w2_probe.cu',
                'driver': tools / 't1_packed_mma_cooperative_balanced_w2_probe.py',
                'unit': root / 'tests/test_t1_mma_cooperative_balanced_w2_probe.py'}
paths = {'cuda': tools / 't1_packed_mma_cooperative_grid_lifetime_probe.cu',
         'driver': tools / 't1_packed_mma_cooperative_grid_lifetime_probe.py',
         'unit': root / 'tests/test_t1_mma_cooperative_grid_lifetime_probe.py'}
frozen = {'cuda': 'cuda-source-v1.cu', 'driver': 'driver-source-v1.py', 'unit': 'unit-source-v1.py'}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parent_static = json.loads((parent / 'compile-resource-v1.json').read_text())
parent_audit = json.loads((parent / 'source-audit-v1.json').read_text())
assert not parent_static['passed'] and not parent_static['gates']['no_stack_or_local_spill']
assert parent_static['resources_api']['local_bytes'] == 8
assert parent_static['forward_calls'] == parent_static['formal_correctness_records'] == parent_static['formal_timing_samples'] == 0
for kind in ('cuda', 'driver', 'unit'):
    parent_canonical = (root if kind == 'unit' else project) / parent_audit['canonical'][kind]
    assert parent_paths[kind] == parent_canonical
    assert sha(parent_paths[kind]) == sha(parent / parent_audit['frozen'][kind])
assert all(not path.exists() for path in paths.values())
assert not (run / 'source-audit-v1.json').exists()
text = """# R058 / H30 预登记：缩短 cooperative grid handle 的生命周期

R057-v1 的完整 W2 双 K-half 数学已冻结并通过完整映射审计，但真实对象为 40 registers、理论 6 CTA/SM、8-byte stack；实际 SASS 一次 `STL.64` 和六次 `LDL.64`，因此 unit/H20 均未执行，正式 correctness/timing 都是 0。父证据保留。

本候选只移除跨整个 kernel 保存 `cooperative_groups::grid_group grid` 的局部变量。三个位置分别构造临时 `cooperative_groups::this_grid()` 并立即调用 `.sync()`。它仍是 **三处真正完整的 grid.sync 和同一个真实 `cudaLaunchCooperativeKernel`**；三处之间 W1/finish/W2 的依赖、全部 partial/hidden/W2 数据及 fixed-order combine 均不变。没有普通 launch 回退、显式 counter 初始化、atomic reduction、cache 或量化捷径。

保持 R057 的 1128×256、`[576,2]` W1/W2 virtual tiles、24 个额外 tile、W1 pair128 unroll2、W2 unroll4、低半+高半 FP32 后 BF16 down、shared-first/0..7 routed、405504 B 原 workspace 之外新增的 FP32 W2 partial 组成 **626688 B**、pack/host validation 和官方 correctness/tolerance/timing protocol。

必须先独立冻结 canonical CUDA、driver、unit。门限仍为：SM120，fused **<=40 registers、理论 >=6 CTA/SM、1128 cooperative fit、stack/local=0、runtime shared 32 B、reserved-inclusive 1056 B、8 条 BF16 HMMA（W1/W2 各一个完整单 FP32链）、两条 W1 128-bit load**。检查原 grid membar/arrival/wait/invalidation/yield 协议、所有 compiler divergence slow path 均无额外 grid 操作，所有 EXIT 位于第三条 grid dependency 之后。失败则正式 unit/H20 继续为 0，不降低门限。

源映射/资源/SASS通过后执行一个无 skip unit：两个 W2 partial K half 的真实数值和非原点/边界、reference、workspace poison 后 16 次 bitwise deterministic、独立 output storage、fresh input/route、16 B 对齐拒绝。然后完整 H20：18 条、三 stress、全 finite/bad_elements=0；五轮 AB/BA，每实现每轮 10 warmup+15 samples、128 MiB flush，保留全部 150 samples 和至少三个有效同频轮。**晋级门限保持 median(R058/C010)<=0.90 且 median(R058)<=0.350 ms**，不拼接 R056/R057 其他窗口。

这不是生产或官方成绩；native54、memcheck、9 audits 和独立官方六 shape 仍需后续完成。`knowledge_uses=[]`，不使用其他模型或网站的优化 trace，不 commit/push，不删任何旧失败证据。placement 只是辅助 microkernel 的 `%smid`，不是实测 active occupancy/带宽；没有硬件 counter 就不宣称这些指标。
"""
(run / 'diagnosis-before.md').write_text(text)
c = parent_paths['cuda'].read_text()
assert '  cooperative_groups::grid_group grid = cooperative_groups::this_grid();' in c
assert c.count('  grid.sync();') == 3
c = c.replace('  cooperative_groups::grid_group grid = cooperative_groups::this_grid();\n', '')
c = c.replace('  grid.sync();', '  cooperative_groups::this_grid().sync();')
c = c.replace('// R057: split every real W2 output tile', '// R058: R057 W2 halves, with a temporary grid handle at each real synchronization')
c = c.replace('R057 T=1 cooperative W1 and balanced full-K W2 half-pairs',
              'R058 T=1 cooperative W2 half-pairs with temporary grid handles')
assert c.count('cooperative_groups::this_grid().sync();') == 3
assert 'grid_group grid = ' not in c
assert c.count('cudaLaunchCooperativeKernel(') == 1
start = c.index('__device__ inline void mma_bf16')
end = c.index('__global__ void __launch_bounds__')
old_c = parent_paths['cuda'].read_text()
assert c[start:end] == old_c[old_c.index('__device__ inline void mma_bf16'):old_c.index('__global__ void __launch_bounds__')]
for marker in ('#pragma unroll 2', '#pragma unroll 4', 'const int k_begin = block_y * (K / 2);',
               'weights += static_cast<int64_t>(block_y) * (K / 32) * 128;',
               'GEMV_WORKSPACE_BYTES == 626688'):
    assert marker in c
mapping = [(tile % 576, tile // 576) for physical in range(1128)
           for tile in range(physical, 1152, 1128)]
assert len(mapping) == len(set(mapping)) == 1152
assert set(mapping) == {(x, y) for y in range(2) for x in range(576)}
assert collections.Counter(sum(1 for tile in range(physical, 1152, 1128)) for physical in range(1128)) == {1: 1104, 2: 24}

d = parent_paths['driver'].read_text()
for old, new in (
    ('mma8coopbalancedw2', 'mma8coopgridtime'),
    ('t1_packed_mma_cooperative_balanced_w2_probe', 't1_packed_mma_cooperative_grid_lifetime_probe'),
    ('t1_bf16_mma_cooperative_balanced_w2_v1', 't1_bf16_mma_cooperative_grid_lifetime_v1'),
    ('t1_bf16_mma_cooperative_full_w1_probe', 't1_bf16_mma_cooperative_grid_lifetime_probe'),
):
    assert old in d, old
    d = d.replace(old, new)
assert '"w2_virtual_grid": [576, 2, 1]' in d and '"workspace_bytes": 626688' in d
ast.parse(d, filename=str(paths['driver']))
old_d = parent_paths['driver'].read_text()
for name in ('timed', 'stats', 'error_metrics'):
    get_ast = lambda text: ast.dump(next(node for node in ast.parse(text).body
                                        if isinstance(node, ast.FunctionDef) and node.name == name))
    assert get_ast(d) == get_ast(old_d)
start = '        for seed in (42, 123, 456):'
middle = '        torch.manual_seed(2026)'
assert d[d.index(start):] == old_d[old_d.index(start):]
u = parent_paths['unit'].read_text()
for old, new in (
    ('t1_packed_mma_cooperative_balanced_w2_probe', 't1_packed_mma_cooperative_grid_lifetime_probe'),
    ('r057-t1-mma-cooperative-balanced-w2', 'r058-t1-mma-cooperative-w2-grid-lifetime'),
    ('R057_TEST_BUILD_DIR', 'R058_TEST_BUILD_DIR'), ('mma8coopbalancedw2', 'mma8coopgridtime'),
):
    assert old in u, old
    u = u.replace(old, new)
ast.parse(u, filename=str(paths['unit']))
for path, contents in zip(paths.values(), (c, d, u)):
    path.write_text(contents)
    target = run / frozen[list(paths)[list(paths.values()).index(path)]]
    if not target.exists():
        target.write_bytes(path.read_bytes())
    assert target.read_bytes() == path.read_bytes()
for marker in ('for half, k_group, n_tile in ((0, 7, 3), (1, 63, 7))',
               'reshape(2, 9, h)', 'actual_down_parts[split, route:route+1]',
               'source[split*i//2:(split+1)*i//2]', 'for _ in range(16)',
               'workspace.fill_(0xA5)', 'x.mul_(1.25)', 'ids[0, 0] = 17'):
    assert marker in u
assert len([node for node in ast.walk(ast.parse(u)) if isinstance(node, ast.FunctionDef)
            and node.name.startswith('test_')]) == 1
result = {
    'created_at': datetime.now(timezone.utc).isoformat(), 'round': 58,
    'id': 't1_mma_cooperative_w2_grid_lifetime',
    'hypothesis': 'A temporary grid_group handle at each of three real sync points removes R057-v1 saved grid state stack without changing the W2 math.',
    'canonical': {kind: str(path.relative_to(root if kind == 'unit' else project)) for kind, path in paths.items()},
    'frozen': frozen, 'source_sha256': {kind + '_sha256': sha(path) for kind, path in paths.items()},
    'parent_static_failure_sha256': sha(parent / 'compile-resource-v1.json'),
    'parent_r057_source_sha256': parent_audit['source_sha256'],
    'mma_w1_w2_finish_combine_and_pack_regions_unchanged': True,
    'official_correctness_and_timing_regions_unchanged': True,
    'w1_and_w2_virtual_to_physical_mapping': mapping,
    'w2_half_intervals': [[0, 1024], [1024, 2048]], 'w2_union_k': 2048,
    'preregistered_registers': 40, 'preregistered_stack_local': 0,
    'preregistered_theoretical_minimum_ctas_per_sm': 6,
    'cooperative_physical_grid': [1128, 1, 1], 'threads': 256,
    'real_grid_sync_count': 3, 'temporary_grid_handle_per_sync': True,
    'workspace_bytes': 626688, 'one_cuda_launch_cooperative_kernel': True,
    'ordinary_launch_or_early_sync_bypass': False,
    'scope': 'Host-only derivation, frozen source and protocol audit; zero candidate forward calls',
    'forward_calls': 0, 'unit_executed': False, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'knowledge_uses': [], 'other_models_or_website_optimization_traces_used': False,
}
(run / 'source-audit-v1.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'passed': True, 'sources': result['source_sha256'],
                  'scope': result['scope'], 'workspace_bytes': 626688,
                  'formal_correctness_records': 0, 'formal_timing_samples': 0}, indent=2))
