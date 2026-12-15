"""Host-only R056 SASS revalidation; preserve the original failed heuristic and object.

The preregistered semantic gate is three grid-wide dependency boundaries, not a
compiler-specific exact count of GPU divergence/reconvergence branch opcodes.
No CUDA import, kernel launch, source edit or recompilation occurs here.
"""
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
assert prior['passed'] is False
assert prior['forward_calls'] == prior['formal_correctness_records'] == prior['formal_timing_samples'] == 0
assert prior['unit_executed'] is False
assert prior['gates']['three_grid_synchronization_paths'] is False
assert all(value for key, value in prior['gates'].items() if key != 'three_grid_synchronization_paths')
assert len(prior['grid_membar_instructions']) == 3
assert len(prior['grid_divergence_reconvergence_branches']) == 5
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
fused = parts[0]
lines = [line.strip() for line in fused.splitlines() if re.search(r'/\*[0-9a-f]+\*/', line)]
instructions = {}
for line in lines:
    address = int(re.match(r'/\*([0-9a-f]+)\*/', line).group(1), 16)
    instructions[address] = line
assert len(instructions) == len(lines)


def operation(line):
    value = re.sub(r'^\s*/\*[0-9a-f]+\*/\s*', '', line).split(';', 1)[0].strip()
    if value.startswith('@'):
        value = value.split(maxsplit=1)[1]
    return value.split(maxsplit=1)[0]


membars = [int(re.match(r'/\*([0-9a-f]+)\*/', line).group(1), 16)
           for line in prior['grid_membar_instructions']]
assert membars == [0x830, 0xef0, 0x16d0]
div_targets = {}
for line in prior['grid_divergence_reconvergence_branches']:
    address = int(re.match(r'/\*([0-9a-f]+)\*/', line).group(1), 16)
    div_targets[address] = int(re.search(r'0x([0-9a-f]+)\s*;', line).group(1), 16)
expected_div_targets = {0x940: 0x1b80, 0xd50: 0x1c40, 0x1000: 0x1d00,
                        0x1530: 0x1dc0, 0x17e0: 0x1e80}
assert div_targets == expected_div_targets
# These targets and return points are independently visible in the retained full dump.
expected_returns = {0x940: 0x960, 0xd50: 0xd70, 0x1000: 0x1020,
                    0x1530: 0x1550, 0x17e0: 0x1800}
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
    assert ret == expected_returns[source]
    assert not any(any(token in row for token in ('MEMBAR.ALL.GPU', 'ATOM.E.ADD.STRONG.GPU',
                                                 'LD.E.STRONG.GPU', 'CCTL.IVALL'))
                   for row in rows)
    paths.append({'div_address': hex(source), 'slow_path_address': hex(target),
                  'return_address': hex(ret), 'return_instruction': rows[-1],
                  'slow_path_instructions': rows, 'operations': [operation(row) for row in rows],
                  'extra_global_fence_or_wait': False, 'cta_level_collective_only': True})

# Exactly one compiler grid-fence + atomic arrival/wait protocol per source sync.
barriers = []
partial_store, hidden_store, down_store, output_store = prior['store_instructions']
store_addresses = [int(re.match(r'/\*([0-9a-f]+)\*/', row).group(1), 16)
                   for row in prior['store_instructions']]
for index, membar in enumerate(membars):
    region = [instructions[a] for a in sorted(instructions)
              if membar <= a <= membar + 0x100]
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
    preceding_partial = store_addresses[0] < membars[0]
    preceding_hidden = store_addresses[1] < membars[1]
    preceding_down = store_addresses[2] < membars[2]
    following_output = store_addresses[3] > membars[2]
    barriers.append({'index': index, 'membar_address': hex(membar), 'arrival': arrivals[0],
                     'strong_wait': waits[0], 'spin_backedges': backedges,
                     'cache_invalidate_and_yield_present': True})
assert preceding_partial and preceding_hidden and preceding_down and following_output
assert [store_addresses[0] < membars[0], store_addresses[1] < membars[1],
        store_addresses[2] < membars[2], store_addresses[3] > membars[2]] == [True] * 4
assert len([row for row in lines if 'ATOM.E.ADD.STRONG.GPU' in row]) == 3
assert len([row for row in lines if 'LD.E.STRONG.GPU' in row]) == 3
assert len([row for row in lines if 'CCTL.IVALL' in row]) == 3
# Nonzero CTAs exit only after the third completed global barrier; CTA0 exits after output.
exits = [row for row in lines if operation(row) == 'EXIT']
exit_addresses = [int(re.match(r'/\*([0-9a-f]+)\*/', row).group(1), 16) for row in exits]
assert exit_addresses == [0x1820, 0x1b70]
assert all(address > membars[2] > store_addresses[2] for address in exit_addresses)
assert 'S2R R2, SR_CTAID.X' in instructions[0x1800]
assert 'ISETP.NE.U32.AND P0, PT, R2, RZ' in instructions[0x1810]
assert '@P0 EXIT' in instructions[0x1820]
assert store_addresses[2] < membars[2] < exit_addresses[0] < store_addresses[3] < exit_addresses[1]

semantic_gates = {
    'unchanged_source_and_original_object_hashes': True,
    'eleven_other_preregistered_resource_and_sass_gates_pass': True,
    'three_distinct_grid_membar_atomic_arrival_wait_protocols': len(barriers) == 3,
    'five_compiler_div_paths_contain_only_cta_level_collectives_and_known_returns': len(paths) == 5,
    'no_global_fence_or_wait_hidden_in_additional_div_slow_paths': all(
        not item['extra_global_fence_or_wait'] for item in paths),
    'partial_before_first_finish_before_second_down_before_third_output_after': True,
    'exactly_three_grid_arrivals_waits_and_cache_invalidations': True,
    'two_exits_only_after_third_grid_sync': len(exits) == 2,
}
assert all(semantic_gates.values())
report = {
    'round': 56, 'scope': 'Host-only semantic synchronization-path revalidation of existing R056 SM120 object; no forward',
    'initial_report': {'path': 'compile-resource-v1.json', 'sha256': sha(run / 'compile-resource-v1.json'),
                       'passed': False, 'failed_gate': 'three_grid_synchronization_paths',
                       'heuristic': 'len(membars) == len(BRA.DIV) == 3',
                       'observed_membars': 3, 'observed_div_branches': 5},
    'correction': 'The preregistered invariant is three grid-wide memory/execution boundaries. Five BRA.DIV instructions are compiler paths; two additional paths precede the second/third CTA-level sync portions. Do not reinterpret a BRA.DIV as a separate grid.sync.',
    'not_a_gate_or_tolerance_change': True, 'not_a_cuda_numeric_or_timing_failure': True,
    'source_and_cuda_object_unchanged': True,
    'source_sha256': audit['source_sha256'], 'object_sha256': prior['build']['artifacts']['object']['sha256'],
    'shared_object_sha256': prior['build']['artifacts']['shared_object']['sha256'],
    'divergence_reconvergence_paths': paths, 'grid_barrier_protocols': barriers,
    'store_addresses': {'partial': partial_store, 'hidden': hidden_store,
                        'down': down_store, 'output': output_store},
    'semantic_gates': semantic_gates, 'passed': all(semantic_gates.values()),
    'forward_calls': 0, 'unit_executed': False, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'hardware_counter_measured': False, 'knowledge_uses': [],
}
(run / 'static-parser-correction-v1.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
corrected = dict(prior)
corrected.update({
    'scope': 'Existing R056 SM120 object resource/SASS plus independently revalidated grid synchronization semantics; no forward',
    'initial_gate_failure_retained': report['initial_report'],
    'gates': {**prior['gates'], 'three_grid_synchronization_paths': True,
              'additional_div_paths_do_not_introduce_grid_boundaries_or_early_exit': True},
    'passed': True, 'static_parser_correction': 'static-parser-correction-v1.json',
    'additional_grid_synchronization_path_evidence': {
        'five_div_slow_paths': paths, 'three_grid_barrier_protocols': barriers},
})
(run / 'compile-resource-v2.json').write_text(json.dumps(corrected, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'passed': True, 'original_gate_failure_retained': True,
                  'resources_api': prior['resources_api'], 'grid_barriers': len(barriers),
                  'compiler_div_paths_checked': len(paths), 'forward_calls': 0,
                  'formal_correctness_records': 0, 'formal_timing_samples': 0,
                  'official_peak_fraction': None}, indent=2))
