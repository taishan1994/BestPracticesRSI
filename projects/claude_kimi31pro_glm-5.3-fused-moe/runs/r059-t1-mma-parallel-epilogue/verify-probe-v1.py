"""Independently recompute R059 H20 and inspect the object that was actually timed."""
from pathlib import Path
import collections
import hashlib
import json
import re
import statistics
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
raw = json.loads((run / 'probe-v1.json').read_text())
audit = json.loads((run / 'source-audit-v2.json').read_text())
unit = json.loads((run / 'unit-v1-result.json').read_text())
static = json.loads((run / 'compile-resource-v1.json').read_text())
semantic = json.loads((run / 'synchronization-result-v1.json').read_text())
launcher = json.loads((run / 'probe-v1.log.launcher.json').read_text())
assert raw['variant'] == 'mma8parallelepilogue'
assert raw['tile']['w1_unroll_factor'] == 2
assert raw['tile']['workspace_bytes'] == 626688
assert raw['cooperative_phase_execution']['grid_wide_dependency_boundaries'] == 3
assert raw['cooperative_phase_execution']['physical_grid'] == [1128, 1, 1]
assert raw['cooperative_phase_execution']['w2_virtual_grid'] == [576, 2, 1]
assert raw['cooperative_phase_execution']['finish_ctas'] == 72
assert raw['cooperative_phase_execution']['combine_ctas'] == 16
assert raw['source_sha256'] == audit['source_sha256']['driver_sha256']
assert raw['cuda_sha256'] == audit['source_sha256']['cuda_sha256'] == static['source_sha256']['cuda_sha256']
reference_path = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/reference.py'
assert sha(reference_path) == raw['reference_sha256'] == '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9'
for kind in ('cuda', 'driver', 'unit'):
    canonical = (root if kind == 'unit' else project) / audit['canonical'][kind]
    assert sha(canonical) == sha(run / audit['frozen'][kind]) == audit['source_sha256'][kind + '_sha256'], kind
assert launcher['exit_code'] == (0 if raw['passed'] else 1)
assert launcher['environment_overrides'] == {
    'CUDA_VISIBLE_DEVICES': 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36',
    'TORCH_CUDA_ARCH_LIST': '12.0', 'KERNELBENCH_BUILD_DIR': str(run / 'build-c010-v1')}
assert unit['test_count'] == 1 and unit['skip'] is False and unit['log_exit_code'] == 0
assert unit['cooperative_forward_executed'] and unit['repeat_calls'] == 16
assert unit['workspace_poison_before_every_repeat'] and unit['fresh_input_and_route_verified']
assert unit['w1_and_w2_low_high_fp32_partial_dependencies_verified']
assert static['passed'] and all(static['gates'].values()) and static['forward_calls'] == 0
assert semantic['passed'] and all(semantic['semantic_gates'].values())
assert semantic['object_sha256'] == static['build']['artifacts']['object']['sha256']
assert static['resources_api']['num_regs'] <= 40
assert static['resources_api']['theoretical_max_active_blocks_per_sm'] >= 6
assert static['resources_api']['cooperative_grid_blocks'] == 1128
assert static['resources_api']['cooperative_grid_fits'] == 1
assert len(static['grid_membar_instructions']) == 3
assert len(semantic['grid_barrier_protocols']) == 3
records = raw['correctness_records']
expected = [(seed, case, implementation) for seed in (42, 123, 456)
            for case in ('nominal', 'small_hidden', 'large_hidden')
            for implementation in ('c010', 'gemv')]
actual_identities = [(item['seed'], item['case'], item['implementation']) for item in records]
assert actual_identities == expected[:len(records)] and len(records) <= 18
numeric_passed = len(records) == 18 and all(
    item['passed'] and item['finite'] and item['bad_elements'] == 0 for item in records)
assert collections.Counter(item['implementation'] for item in records)['c010'] <= 9
assert collections.Counter(item['implementation'] for item in records)['gemv'] <= 9
rounds = raw.get('rounds', [])
for index, item in enumerate(rounds):
    assert item['round'] == index
    assert list(item['measurements']) == (['c010', 'gemv'] if index % 2 == 0 else ['gemv', 'c010'])
    for name in ('c010', 'gemv'):
        measurement = item['measurements'][name]
        assert len(measurement['samples']) == 15
        assert measurement['median_ms'] == statistics.median(measurement['samples'])
        assert measurement['min_ms'] == min(measurement['samples'])
        assert measurement['max_ms'] == max(measurement['samples'])
    assert item['valid'] == (item['before'] is not None and item['before'] == item['after'])
valid = [item for item in rounds if item['valid']]
samples = sum(len(item['measurements'][name]['samples']) for item in rounds for name in ('c010', 'gemv'))
timing_complete = len(rounds) == 5 and samples == 150 and raw['status'] == 'completed'
timing = raw.get('timing', {})
assert ('H16_numeric_passed' not in timing) or bool(timing['H16_numeric_passed']) == numeric_passed
joint_passed = False
if valid:
    expected_c010 = statistics.median(item['measurements']['c010']['median_ms'] for item in valid)
    expected_candidate = statistics.median(item['measurements']['gemv']['median_ms'] for item in valid)
    assert timing['c010_median_ms'] == expected_c010
    assert timing['gemv_median_ms'] == expected_candidate
    assert timing['gemv_over_baseline_time_ratio'] == expected_candidate / expected_c010
    joint_passed = bool(timing_complete and len(valid) >= 3 and numeric_passed
                        and timing['gemv_over_baseline_time_ratio'] <= 0.90
                        and timing['gemv_median_ms'] <= 0.350)
if timing_complete:
    assert timing['valid_rounds'] == len(valid) and timing['paired_rounds'] == 5
    assert timing['H16_speed_passed'] == joint_passed
assert raw['passed'] == (numeric_passed and joint_passed)

# Re-dump only the object that presented these samples; preserve it independently.
obj = run / 'build-probe-v1/t1_packed_mma_parallel_epilogue_probe.cuda.o'
so = run / 'build-probe-v1/t1_bf16_mma_parallel_epilogue_v1.so'
cuobjdump = '/usr/local/cuda-13.2/bin/cuobjdump'
sass = subprocess.run([cuobjdump, '--dump-sass', str(so)], check=True, text=True, capture_output=True).stdout
resource = subprocess.run([cuobjdump, '--dump-resource-usage', str(obj)], check=True,
                          text=True, capture_output=True).stdout
elf = subprocess.run([cuobjdump, '--list-elf', str(so)], check=True,
                     text=True, capture_output=True).stdout
for name, contents in (('sass-probe-v1.txt', sass), ('resource-usage-probe-v1.txt', resource),
                       ('elf-probe-v1.txt', elf)):
    assert not (run / name).exists(), name
    (run / name).write_text(contents)


def body(text):
    selected = [part for part in re.split(r'\s*Function\s+:\s+', text)
                if 'cooperative_phases' in part.splitlines()[0]]
    assert len(selected) == 1
    return selected[0]


def instructions(text):
    result = [line.strip() for line in body(text).splitlines()
              if re.match(r'^\s*/\*[0-9a-f]+\*/', line)]
    assert result
    return result


unit_sass = (run / 'sass-unit-v1.txt').read_text()
unit_instructions = instructions(unit_sass)
probe_instructions = instructions(sass)
usage = {}
for match in re.finditer(
        r'Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)', resource):
    symbol, regs, stack, shared, local = match.groups()
    if 'cooperative_phases' in symbol:
        assert 'fused' not in usage
        usage['fused'] = {'symbol': symbol, 'registers': int(regs), 'stack': int(stack),
                          'shared': int(shared), 'local': int(local)}
assert set(usage) == set(static['cuobjdump_resource_usage']) == {'fused'}
resource_match = usage == static['cuobjdump_resource_usage']
vectors = [line.strip() for line in body(sass).splitlines() if 'LDG.E.128' in line]
assert vectors == static['w1_128bit_load_instructions'] and len(vectors) == 2
hmma = [line for line in probe_instructions if 'HMMA.16816.F32.BF16' in line]
unit_hmma = [line for line in unit_instructions if 'HMMA.16816.F32.BF16' in line]
assert len(hmma) == len(unit_hmma) == 8
assert hmma == unit_hmma == [row['instruction'] for row in static['fused_hmma_records']]
assert all(item['stack'] == item['local'] == 0 for item in usage.values())
object_consistent = (probe_instructions == unit_instructions and resource_match
                     and 'sm_120' in elf and sass == unit_sass)
assert object_consistent
clock_groups = {}
for item in rounds:
    key = str({'before': item['before'], 'after': item['after'], 'valid': item['valid']})
    group = clock_groups.setdefault(key, {
        'round_indices': [], 'valid': item['valid'], 'before': item['before'], 'after': item['after'],
        'c010_round_medians_ms': [], 'gemv_round_medians_ms': []})
    group['round_indices'].append(item['round'])
    for name in ('c010', 'gemv'):
        group[name + '_round_medians_ms'].append(item['measurements'][name]['median_ms'])
for group in clock_groups.values():
    group['round_count'] = len(group['round_indices'])
    for name in ('c010', 'gemv'):
        group['median_of_round_medians_ms'] = statistics.median(group.pop(name + '_round_medians_ms'))
status = 'numeric_pass_joint_t1_gate_pending_production' if raw['passed'] else 'failed_no_production_candidate'
failure_stage = None if raw['passed'] else (
    'correctness' if not numeric_passed else ('timing' if timing_complete else 'probe_or_clock_protocol'))
result = {
    'status': status, 'failure_stage': failure_stage, 'round': 59,
    'hypothesis': audit['hypothesis'],
    'unit_gate': {'test_count': unit['test_count'], 'skip': unit['skip'],
                  'log_sha256': unit['unit_log_sha256'],
                  'w1_w2_half_partials_packed_boundaries_and_repeatability_passed': True,
                  'grid_boundaries_in_frozen_source': 3},
    'numeric_gate': {'record_count': len(records), 'passed': numeric_passed,
                     'all_finite': all(item['finite'] for item in records),
                     'all_bad_elements_zero': all(item['bad_elements'] == 0 for item in records)},
    'timing_gate': {**timing, 'passed': joint_passed, 'relative_threshold': 0.90,
                    'absolute_threshold_ms': 0.350, 'timing_complete': timing_complete,
                    'actual_samples': samples, 'actual_valid_rounds': len(valid),
                    'all_samples_all_rounds_retained': True},
    'rounds': rounds, 'clock_groups': clock_groups, 'invalid_rounds_retained': True,
    'no_best_sample_selection': True, 'no_cross_round_best_selection': True,
    'actual_records_preserve_abba_order': True, 'same_round_medians_only': True,
    'source_hashes': audit['source_sha256'], 'sources': audit['canonical'],
    'source_audit_sha256': sha(run / 'source-audit-v2.json'),
    'probe_log_sha256': sha(run / 'probe-v1.log'),
    'launcher_sha256': sha(run / 'probe-v1.log.launcher.json'),
    'probe_object': str(obj.relative_to(run)), 'probe_object_bytes': obj.stat().st_size,
    'probe_object_sha256': sha(obj), 'probe_shared_object': str(so.relative_to(run)),
    'probe_shared_object_bytes': so.stat().st_size, 'probe_shared_object_sha256': sha(so),
    'probe_sass_sha256': sha(run / 'sass-probe-v1.txt'),
    'probe_resource_sha256': sha(run / 'resource-usage-probe-v1.txt'),
    'probe_elf_sha256': sha(run / 'elf-probe-v1.txt'),
    'unit_probe_instruction_match': {'fused_cooperative_phases': probe_instructions == unit_instructions,
                                     'hmma_exact_order': hmma == unit_hmma},
    'unit_probe_resource_match': resource_match, 'actual_timed_resources': usage,
    'actual_sm120_elf': 'sm_120' in elf, 'actual_timed_w1_128bit_loads': vectors,
    'actual_timed_hmma_count': len(hmma), 'unit_probe_full_sass_equal': sass == unit_sass,
    'timed_object_consistent': object_consistent,
    'cooperative_phase_metadata': raw['cooperative_phase_execution'],
    'candidate_created': False,
    'production_candidate_ready_for_native_validation': bool(raw['passed'] and object_consistent),
    'native54_completed': False, 'memcheck_completed': False, 'nine_audits_completed': False,
    'official_six_shape_completed': False, 'official_peak_fraction': None,
    'hardware_counter_or_occupancy_utilization_claimed': False, 'kernel_breakdown_claimed': False,
    'admission_scope': 'T=1 H20 diagnostic only; a joint pass would still need production/native54/memcheck/audits/official six-shape and would not be an official point.',
}
output = run / 'probe-build-result-v1.json'
assert not output.exists()
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'status': status, 'failure_stage': failure_stage, 'raw_probe_status': raw['status'],
                  'numeric_records': len(records), 'all_numeric_passed': numeric_passed,
                  'samples': samples, 'valid_rounds': len(valid),
                  'c010_median_ms': timing.get('c010_median_ms'),
                  'gemv_median_ms': timing.get('gemv_median_ms'),
                  'time_ratio': timing.get('gemv_over_baseline_time_ratio'),
                  'joint_t1_gate_passed': joint_passed, 'timed_object_consistent': object_consistent,
                  'actual_timed_resources': usage, 'actual_timed_hmma_count': len(hmma),
                  'probe_object_sha256': sha(obj), 'candidate_created': False,
                  'official_peak_fraction': None}, indent=2))
