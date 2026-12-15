"""Compile R058 for SM120 and statically gate its single real cooperative kernel."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess

import torch
from torch.utils.cpp_extension import load


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
audit = json.loads((run / 'source-audit-v1.json').read_text())
source = project / audit['canonical']['cuda']
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
uuid = 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
assert os.environ['TORCH_CUDA_ARCH_LIST'] == '12.0'
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == uuid.removeprefix('GPU-')
for kind in ('cuda', 'driver', 'unit'):
    canonical = (root if kind == 'unit' else project) / audit['canonical'][kind]
    frozen = run / audit['frozen'][kind]
    assert sha(canonical) == sha(frozen) == audit['source_sha256'][kind + '_sha256'], kind
for name in ('compile-resource-v2.json', 'sass-unit-v2.txt', 'resource-usage-unit-v2.txt',
             'elf-unit-v2.txt', 'phase-sass-v2.txt'):
    assert not (run / name).exists(), name
build = run / 'build-unit-v2'
assert not build.exists()
build.mkdir()
probe = load(name='t1_bf16_mma_cooperative_grid_lifetime_v1', sources=[str(source)],
             build_directory=str(build),
             extra_include_paths=[str(root / 'third_party/cutlass-4.3.5/include')],
             extra_cflags=['-O3'], extra_cuda_cflags=['-O3', '-lineinfo'], verbose=True)
values = probe.resource_probe()  # CUDA resource/capability query only; no forward.
assert len(values) == 9
fields = ['num_regs', 'theoretical_max_active_blocks_per_sm', 'local_bytes', 'static_shared_bytes',
          'max_threads_per_block', 'cooperative_device', 'multiprocessor_count',
          'cooperative_grid_blocks', 'cooperative_grid_fits']
api = dict(zip(fields, values))
obj = build / 't1_packed_mma_cooperative_grid_lifetime_probe.cuda.o'
so = build / 't1_bf16_mma_cooperative_grid_lifetime_v1.so'
cuobjdump = '/usr/local/cuda-13.2/bin/cuobjdump'
sass = subprocess.run([cuobjdump, '--dump-sass', str(so)], check=True, text=True, capture_output=True).stdout
resource = subprocess.run([cuobjdump, '--dump-resource-usage', str(obj)], check=True,
                          text=True, capture_output=True).stdout
elf = subprocess.run([cuobjdump, '--list-elf', str(so)], check=True, text=True, capture_output=True).stdout
for name, text in (('sass-unit-v2.txt', sass), ('resource-usage-unit-v2.txt', resource), ('elf-unit-v2.txt', elf)):
    (run / name).write_text(text)
parts = [part for part in re.split(r'\s*Function\s+:\s+', sass)
         if 'cooperative_phases' in part.splitlines()[0]]
assert len(parts) == 1, len(parts)
fused = parts[0]
usage = {}
for match in re.finditer(r'Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)', resource):
    symbol, regs, stack, shared, local = match.groups()
    if 'cooperative_phases' in symbol:
        assert 'fused' not in usage
        usage['fused'] = {'symbol': symbol, 'registers': int(regs), 'stack': int(stack),
                           'shared': int(shared), 'local': int(local)}
assert set(usage) == {'fused'}
pattern = re.compile(r'/\*([0-9a-f]+)\*/\s+HMMA\.16816\.F32\.BF16\s+'
                     r'(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;')
records = []
for line in fused.splitlines():
    match = pattern.search(line)
    if match:
        address, destination, a, b, c = match.groups()
        records.append({'sequence': len(records), 'address': int(address, 16),
                        'destination': destination, 'a': a, 'b': b, 'c': c,
                        'instruction': line.strip()})
# W1 loop branches are uniform BRA.U !UPn; W2 uses predicate BRA. Parse both.
branch_pattern = re.compile(r'\sBRA(?:\.[A-Z]+)?(?:\s+!?U?P\d+)?,?\s+(0x[0-9a-f]+)\s*;')
branches = []
for line in fused.splitlines():
    address = re.search(r'/\*([0-9a-f]+)\*/', line)
    branch = branch_pattern.search(line)
    if address and branch:
        branches.append({'address': int(address.group(1), 16), 'target': int(branch.group(1), 16),
                         'instruction': line.strip()})
phase_chains = {}
for phase, start in (('w1', 0), ('w2', 4)):
    rows = records[start:start + 4]
    chain = len(rows) == 4 and all(rows[i]['c'] == rows[i - 1]['destination'] for i in range(1, 4))
    chain = chain and rows[-1]['destination'] == rows[0]['c']
    loops = [branch for branch in branches if rows and branch['target'] <= rows[0]['address']
             and branch['address'] >= rows[-1]['address']]
    closed = any(branch['target'] <= rows[0]['address'] and
                 all(branch['target'] <= row['address'] <= branch['address'] for row in rows)
                 for branch in loops) if rows else False
    phase_chains[phase] = {
        'hmma_indices': list(range(start, start + 4)), 'single_loop_carried_fp32_chain': chain,
        'loop_carried_register_pair_base': rows[0]['c'] if chain else None,
        'candidate_backedges': loops, 'closed_loop_backedge_covering_all_four_hmmas': closed,
    }
vectors = [line.strip() for line in fused.splitlines() if 'LDG.E.128' in line]
stores = [line.strip() for line in fused.splitlines() if 'STG.E' in line]
membars = [line.strip() for line in fused.splitlines() if 'MEMBAR.ALL.GPU' in line]
div_branches = [line.strip() for line in fused.splitlines() if 'BRA.DIV' in line]
barriers = [line.strip() for line in fused.splitlines() if 'BAR.SYNC' in line]
extract = [line for line in fused.splitlines() if any(token in line for token in (
    'CS2R', 'LDG.E.128', 'HMMA.16816.F32.BF16', 'BRA', 'STG.E', 'BAR.SYNC', 'MEMBAR'))]
(run / 'phase-sass-v2.txt').write_text('H30 real fused SASS subset; authoritative full dump is sass-unit-v2.txt.\n' + '\n'.join(extract) + '\n')
gates = {
    'single_real_cooperative_kernel': set(usage) == {'fused'},
    'actual_sm120_elf': 'sm_120' in elf,
    'fused_registers_at_most_40': api['num_regs'] <= 40 and usage['fused']['registers'] <= 40,
    'theoretical_at_least_six_cta_per_sm': api['theoretical_max_active_blocks_per_sm'] >= 6,
    'cooperative_device_and_full_1128_grid_fit': api['cooperative_device'] == 1
        and api['cooperative_grid_fits'] == 1 and api['cooperative_grid_blocks'] == 1128
        and api['multiprocessor_count'] * api['theoretical_max_active_blocks_per_sm'] >= 1128,
    'no_stack_or_local_spill': usage['fused']['stack'] == usage['fused']['local'] == 0 and api['local_bytes'] == 0,
    'declared_shared_32b_and_reserved_inclusive_1056b': api['static_shared_bytes'] == 32 and usage['fused']['shared'] == 1056,
    'exactly_eight_bf16_hmma_in_two_closed_single_fp32_chains': len(records) == 8 and all(
        item['single_loop_carried_fp32_chain']
        and item['closed_loop_backedge_covering_all_four_hmmas'] for item in phase_chains.values()),
    'w1_exactly_two_128bit_b_loads': len(vectors) == 2,
    'partial_hidden_down_output_stores_present': len(stores) >= 4,
    'three_grid_synchronization_paths': len(membars) == 3 and len(div_branches) >= 2 and len(barriers) >= 3,
}
artifacts = {}
for name, path in (('object', obj), ('shared_object', so)):
    artifacts[name] = {'path': str(path.relative_to(run)), 'bytes': path.stat().st_size, 'sha256': sha(path)}
for name, path in (('sass', run / 'sass-unit-v2.txt'), ('resource_usage', run / 'resource-usage-unit-v2.txt'),
                   ('elf', run / 'elf-unit-v2.txt'), ('phase_sass', run / 'phase-sass-v2.txt')):
    artifacts[name] = {'path': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)}
report = {
    'round': 58, 'scope': 'R058 actual SM120 cooperative compile/resource/SASS; no forward',
    'uuid': uuid, 'sm': 'SM120', 'architecture': 'sm_120', 'source_audit': 'source-audit-v1.json',
    'source_sha256': audit['source_sha256'], 'parent_r057_cuda_sha256': sha(run.parent / 'r057-t1-mma-cooperative-balanced-w2/cuda-source-v1.cu'),
    'resources_api': api, 'cuobjdump_resource_usage': usage,
    'fused_hmma_records': records, 'phase_chains': phase_chains,
    'w1_128bit_load_instructions': vectors, 'branch_records': branches,
    'grid_membar_instructions': membars, 'grid_divergence_reconvergence_branches': div_branches,
    'barrier_instructions': barriers, 'store_instructions': stores,
    'w1_physical_grid': [1128, 1, 1], 'w1_virtual_grid': [576, 2, 1],
    'w2_virtual_grid': [576, 2, 1], 'w2_half_k': 1024, 'w2_full_k': 2048,
    'workspace_bytes': 626688,
    'w1_physical_ctas_with_two_virtual_tiles': 24,
    'gates': gates, 'passed': all(gates.values()), 'build': {'artifacts': artifacts},
    'theoretical_occupancy_not_active_utilization': True, 'hardware_counter_measured': False,
    'forward_calls': 0, 'unit_executed': False, 'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None, 'knowledge_uses': [],
}
(run / 'compile-resource-v2.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'passed': report['passed'], 'gates': gates, 'resources_api': api,
                  'cuobjdump': usage, 'hmma_count': len(records), 'chains': phase_chains,
                  'vector_loads': vectors, 'grid_synchronization_paths': len(membars),
                  'formal_correctness_records': 0, 'formal_timing_samples': 0,
                  'official_peak_fraction': None}, indent=2))
if not report['passed']:
    raise SystemExit(1)
