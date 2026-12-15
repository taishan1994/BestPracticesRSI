"""Derive R057 static inspection from R056 and validate semantic grid protocols."""
from pathlib import Path
import hashlib
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
runner = project / 'benchmarks/tools/run_logged.py'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parent = run.parent / 'r056-t1-mma-cooperative-full-w1'
assert sha(parent / 'evidence-manifest-v1.json') == 'a35ddb51f37a49176389fada147970764a685ac15b0f81d65e33a8f417ea4c0b'
script = run / 'inspect-build-v1.py'
assert not script.exists()
text = (parent / 'inspect-build-v1.py').read_text()
for old, new in (
    ('R056', 'R057'), ('H28', 'H29'),
    ('full_w1', 'balanced_w2'),
    ('parent_r055_cuda_sha256', 'parent_r056_cuda_sha256'),
    ("'r055-t1-mma-cooperative-phases/cuda-source-v1.cu'",
     "'r056-t1-mma-cooperative-full-w1/cuda-source-v1.cu'"),
    ("'round': 56", "'round': 57"),
    ('len(membars) == len(div_branches) == 3 and len(barriers) >= 3',
     'len(membars) == 3 and len(div_branches) >= 2 and len(barriers) >= 3'),
    ("'w1_physical_grid': [1128, 1, 1], 'w1_virtual_grid': [576, 2, 1]",
     "'w1_physical_grid': [1128, 1, 1], 'w1_virtual_grid': [576, 2, 1],\n"
     "    'w2_virtual_grid': [576, 2, 1], 'w2_half_k': 1024, 'w2_full_k': 2048,\n"
     "    'workspace_bytes': 626688"),
):
    assert old in text, old
    text = text.replace(old, new)
script.write_text(text)
semantic = run / 'verify-synchronization-paths-v1.py'
assert not semantic.exists()
semantic.write_text(r'''"""Host-only R057 grid protocol review on the actual SM120 object; no recompile."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
prior = json.loads((run / 'compile-resource-v1.json').read_text())
audit = json.loads((run / 'source-audit-v1.json').read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert prior['passed'] and prior['forward_calls'] == prior['formal_correctness_records'] == prior['formal_timing_samples'] == 0
assert prior['unit_executed'] is False
assert prior['gates']['three_grid_synchronization_paths']
assert all(prior['gates'].values())
assert len(prior['grid_membar_instructions']) == 3
assert len(prior['grid_divergence_reconvergence_branches']) >= 2
assert prior['workspace_bytes'] == 626688
for kind in ('cuda', 'driver', 'unit'):
    canonical = (root if kind == 'unit' else project) / audit['canonical'][kind]
    assert sha(canonical) == sha(run / audit['frozen'][kind]) == audit['source_sha256'][kind + '_sha256']
for asset in prior['build']['artifacts'].values():
    path = run / asset['path']
    assert path.stat().st_size == asset['bytes'] and sha(path) == asset['sha256'], path
text = (run / 'sass-unit-v1.txt').read_text()
parts = [part for part in re.split(r'\s*Function\s+:\s+', text)
         if 'cooperative_phases' in part.splitlines()[0]]
assert len(parts) == 1
lines = [line.strip() for line in parts[0].splitlines() if re.search(r'/\*[0-9a-f]+\*/', line)]
instructions = {int(re.match(r'/\*([0-9a-f]+)\*/', line).group(1), 16): line for line in lines}
assert len(instructions) == len(lines)


def operation(line):
    value = re.sub(r'^\s*/\*[0-9a-f]+\*/\s*', '', line).split(';', 1)[0].strip()
    if value.startswith('@'):
        value = value.split(maxsplit=1)[1]
    return value.split(maxsplit=1)[0]


membars = [int(re.match(r'/\*([0-9a-f]+)\*/', line).group(1), 16)
           for line in prior['grid_membar_instructions']]
div_targets = {}
for line in prior['grid_divergence_reconvergence_branches']:
    address = int(re.match(r'/\*([0-9a-f]+)\*/', line).group(1), 16)
    div_targets[address] = int(re.search(r'0x([0-9a-f]+)\s*;', line).group(1), 16)
expected_ops = ['BSSY', 'MOV', 'MOV', 'MOV', 'WARPSYNC.COLLECTIVE.ALL',
                'SHF.L.U32', 'LOP3.LUT', 'BAR.SYNC.DEFER_BLOCKING',
                'SHF.R.U32', 'ENDCOLLECTIVE', 'BSYNC', 'BRA']
paths = []
for source, target in div_targets.items():
    rows = []
    for address in sorted(a for a in instructions if a >= target):
        rows.append(instructions[address])
        if operation(instructions[address]) == 'BRA':
            break
    assert [operation(row) for row in rows] == expected_ops, (hex(source), [operation(row) for row in rows])
    ret = int(re.search(r'0x([0-9a-f]+)\s*;', rows[-1]).group(1), 16)
    assert ret == source + 0x20, (hex(source), hex(ret))
    assert not any(any(token in row for token in ('MEMBAR.ALL.GPU', 'ATOM.E.ADD.STRONG.GPU',
                                                 'LD.E.STRONG.GPU', 'CCTL.IVALL', 'EXIT'))
                   for row in rows)
    paths.append({'div_address': hex(source), 'slow_path_address': hex(target),
                  'return_address': hex(ret), 'return_instruction': rows[-1],
                  'slow_path_instructions': rows, 'operations': [operation(row) for row in rows],
                  'extra_global_fence_or_wait': False, 'cta_level_collective_only': True})
barriers = []
assert len(prior['store_instructions']) == 4
store_addresses = [int(re.match(r'/\*([0-9a-f]+)\*/', row).group(1), 16)
                   for row in prior['store_instructions']]
for index, membar in enumerate(membars):
    region = [instructions[a] for a in sorted(instructions) if membar <= a <= membar + 0x100]
    arrivals = [row for row in region if 'ATOM.E.ADD.STRONG.GPU' in row]
    waits = [row for row in region if 'LD.E.STRONG.GPU' in row]
    assert len(arrivals) == len(waits) == 1
    wait_address = int(re.match(r'/\*([0-9a-f]+)\*/', waits[0]).group(1), 16)
    following = [instructions[a] for a in sorted(instructions) if wait_address <= a <= wait_address + 0x60]
    assert sum('CCTL.IVALL' in row for row in following) == 1
    assert sum('YIELD' in row for row in following) == 1
    backedges = [branch for branch in prior['branch_records']
                 if branch['target'] == wait_address and branch['address'] > wait_address]
    assert len(backedges) == 1
    barriers.append({'index': index, 'membar_address': hex(membar), 'arrival': arrivals[0],
                     'strong_wait': waits[0], 'spin_backedges': backedges,
                     'cache_invalidate_and_yield_present': True})
assert store_addresses[0] < membars[0]
assert store_addresses[1] < membars[1]
assert store_addresses[2] < membars[2]
assert store_addresses[3] > membars[2]
for token in ('ATOM.E.ADD.STRONG.GPU', 'LD.E.STRONG.GPU', 'CCTL.IVALL'):
    assert len([row for row in lines if token in row]) == 3
exits = [row for row in lines if operation(row) == 'EXIT']
exit_addresses = [int(re.match(r'/\*([0-9a-f]+)\*/', row).group(1), 16) for row in exits]
assert exits and all(address > membars[2] > store_addresses[2] for address in exit_addresses)
assert store_addresses[2] < membars[2] < exit_addresses[0] < store_addresses[3] < exit_addresses[-1]
semantic_gates = {
    'unchanged_frozen_source_and_original_object_hashes': True,
    'all_preregistered_resource_hmma_store_and_static_protocol_gates_pass': True,
    'three_distinct_grid_membar_atomic_arrival_wait_protocols': len(barriers) == 3,
    'all_compiler_div_paths_contain_only_cta_level_collectives_and_next_instruction_returns': True,
    'no_global_fence_wait_or_early_exit_in_div_slow_paths': True,
    'w1_before_first_hidden_before_second_w2_before_third_output_after': True,
    'exactly_three_grid_arrivals_waits_and_cache_invalidations': True,
    'all_exits_only_after_third_grid_sync': True,
}
assert all(semantic_gates.values())
report = {
    'round': 57, 'scope': 'Host-only semantic grid and exit revalidation of actual frozen R057 object; no forward',
    'source_and_cuda_object_unchanged': True,
    'source_sha256': audit['source_sha256'], 'object_sha256': prior['build']['artifacts']['object']['sha256'],
    'divergence_reconvergence_paths': paths, 'grid_barrier_protocols': barriers,
    'store_instructions': prior['store_instructions'], 'exit_instructions': exits,
    'semantic_gates': semantic_gates, 'passed': True,
    'forward_calls': 0, 'unit_executed': False, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'hardware_counter_measured': False, 'knowledge_uses': [],
}
(run / 'synchronization-result-v1.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'passed': True, 'resources_api': prior['resources_api'],
                  'grid_barriers': len(barriers), 'compiler_div_paths_checked': len(paths),
                  'exit_count': len(exits), 'forward_calls': 0,
                  'formal_correctness_records': 0, 'formal_timing_samples': 0,
                  'official_peak_fraction': None}, indent=2))
''')


def logged(name, args):
    status = subprocess.run(['python', str(runner), '--log', str(run / name), '--', *args],
                            cwd=root, check=False).returncode
    assert status == json.loads((run / (name + '.launcher.json')).read_text())['exit_code']
    return status


status = logged('inspect-build-v1.log', ['python', str(script)])
result = 1
if status == 0:
    result = logged('verify-synchronization-paths-v1.log', ['python', str(semantic)])
print(json.dumps({'inspect_exit': status, 'semantic_exit': result,
                  'forward_calls': 0, 'formal_correctness_records': 0, 'formal_timing_samples': 0}, indent=2))
raise SystemExit(result)
