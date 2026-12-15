"""Inventory actual R056 evidence and decision; a T=1 pass is not an official point."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json
import statistics


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(name):
    return json.loads((run / name).read_text())


raw = load('probe-v1.json')
probe = load('probe-build-result-v1.json')
audit = load('source-audit-v1.json')
static = load('compile-resource-v2.json')
unit = load('unit-v1-result.json')
correction = load('static-parser-correction-v1.json')
initial_static = load('compile-resource-v1.json')
for helper in run.glob('*.py'):
    ast.parse(helper.read_text(), filename=str(helper))
assert not (run / 'evidence-manifest-v1.json').exists()
assert probe['production_candidate_ready_for_native_validation'] == (raw['passed'] and probe['timed_object_consistent'])
assert probe['official_peak_fraction'] is None
assert unit['test_count'] == 1 and not unit['skip']
assert static['passed'] and correction['passed'] and correction['source_and_cuda_object_unchanged']
assert initial_static['passed'] is False and initial_static['forward_calls'] == 0
assert initial_static['gates']['three_grid_synchronization_paths'] is False
assert static['initial_gate_failure_retained']['sha256'] == sha(run / 'compile-resource-v1.json')
assert static['resources_api']['num_regs'] == 40
assert static['resources_api']['theoretical_max_active_blocks_per_sm'] == 6
assert static['resources_api']['cooperative_grid_blocks'] == 1128
assert len(static['grid_membar_instructions']) == 3
assert len(static['fused_hmma_records']) == 8
assert all(item['single_loop_carried_fp32_chain'] for item in static['phase_chains'].values())
for kind in ('cuda', 'driver', 'unit'):
    canonical = (root if kind == 'unit' else project) / audit['canonical'][kind]
    assert sha(canonical) == sha(run / audit['frozen'][kind]) == audit['source_sha256'][kind + '_sha256']
    assert sha(run / audit['frozen'][kind]) == probe['source_hashes'][kind + '_sha256']
for key, filename in (('probe_object_sha256', probe['probe_object']),
                      ('probe_shared_object_sha256', probe['probe_shared_object']),
                      ('probe_sass_sha256', 'sass-probe-v1.txt'),
                      ('probe_resource_sha256', 'resource-usage-probe-v1.txt'),
                      ('probe_elf_sha256', 'elf-probe-v1.txt')):
    assert sha(run / filename) == probe[key], filename
assert probe['timed_object_consistent'] and probe['unit_probe_full_sass_equal']
assert probe['unit_probe_resource_match']
assert all(probe['unit_probe_instruction_match'].values())
assert probe['actual_timed_resources']['fused']['registers'] == 40
assert probe['actual_timed_resources']['fused']['stack'] == 0
assert probe['actual_timed_resources']['fused']['local'] == 0
assert probe['actual_timed_resources']['fused']['shared'] == 1056
assert len(probe['actual_timed_w1_128bit_loads']) == 2
assert probe['actual_timed_hmma_count'] == 8
expected = [(seed, case, implementation) for seed in (42, 123, 456)
            for case in ('nominal', 'small_hidden', 'large_hidden')
            for implementation in ('c010', 'gemv')]
records = raw['correctness_records']
actual_identities = [(item['seed'], item['case'], item['implementation']) for item in records]
if len(records) == 18:
    assert actual_identities == expected
else:
    assert actual_identities == expected[:len(actual_identities)]
numeric_passed = len(records) == 18 and all(
    item['passed'] and item['finite'] and item['bad_elements'] == 0 for item in records)
assert numeric_passed == probe['numeric_gate']['passed']
assert raw['passed'] == (probe['numeric_gate']['passed'] and probe['timing_gate']['passed'])
assert len(raw.get('rounds', [])) <= 5
actual_samples = 0
valid_rounds = []
for index, item in enumerate(raw.get('rounds', [])):
    assert item['round'] == index
    assert item['valid'] == (item['before'] is not None and item['before'] == item['after'])
    for implementation in ('c010', 'gemv'):
        measurement = item['measurements'][implementation]
        assert len(measurement['samples']) == 15
        assert measurement['median_ms'] == statistics.median(measurement['samples'])
        assert measurement['min_ms'] == min(measurement['samples'])
        assert measurement['max_ms'] == max(measurement['samples'])
        actual_samples += 15
    if item['valid']:
        valid_rounds.append(item)
assert actual_samples == probe['timing_gate']['actual_samples']
assert len(valid_rounds) == probe['timing_gate']['actual_valid_rounds']
assert probe['failure_stage'] in (None, 'correctness', 'timing', 'probe_or_clock_protocol')
timing_complete = probe['timing_gate']['timing_complete']
if timing_complete:
    assert len(raw['rounds']) == 5 and actual_samples == 150
assert not probe['candidate_created'] and probe['official_peak_fraction'] is None
assert correction['forward_calls'] == correction['formal_correctness_records'] == correction['formal_timing_samples'] == 0
assert sha(project / 'AGENTS.md') == 'd152e5a4b3bb2c8e1cc332f7d54a2685d95a53ebf03056bc94e04443d7feb912'
for logname, exit_code in (('prepare-and-verify-sources-v1.log', 1),
                           ('prepare-and-verify-sources-v2.log', 1),
                           ('prepare-and-verify-sources-v3.log', 0),
                           ('inspect-build-v1.log', 1),
                           ('verify-synchronization-paths-v1.log', 1),
                           ('verify-synchronization-paths-v2.log', 1),
                           ('verify-synchronization-paths-v3.log', 0),
                           ('record-unit-v1.log', 0), ('unit-v1.log', 0),
                           ('derive-post-probe-verifier-v1.log', 0),
                           ('probe-v1.log', 0 if raw['passed'] else 1),
                           ('verify-probe-v1.log', 0)):
    assert load(logname + '.launcher.json')['exit_code'] == exit_code, logname
parent_path = run.parent / 'r055-t1-mma-cooperative-phases/evidence-manifest-v1.json'
parent = json.loads(parent_path.read_text())
assert not parent['passed'] and parent['parent']['files_revalidated'] == 82
for relative, item in parent['files'].items():
    path = root / relative
    assert path.is_file(), relative
    assert path.stat().st_size == item['bytes'], relative
    assert sha(path) == item['sha256'], relative
exclude = {'evidence-manifest-v1.json', 'evidence-generator-v1.log',
           'evidence-generator-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
        relative = str(path.relative_to(run))
        if relative not in exclude:
            files[str(path.relative_to(root))] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest = {
    'created_at': datetime.now(timezone.utc).isoformat(), 'round': 56,
    'id': 'round-056-t1-mma-cooperative-full-w1-01',
    'status': ('t1_h20_passed_pending_production_validation' if raw['passed']
               else 'failed_t1_no_production_candidate'),
    'passed': raw['passed'],
    'decision': ('H28 real 1128-CTA cooperative four-phase T=1 passed the preregistered joint H20 gate; this is only permission to start production/native validation, not an official point.'
                 if raw['passed'] else
                 'H28 real 1128-CTA cooperative four-phase T=1 failed admission. Raw correctness/protocol/failure stage retained; no official point.'),
    'parent': {'run': 'r055-t1-mma-cooperative-phases',
               'manifest_sha256': sha(parent_path), 'files_revalidated': len(parent['files']),
               'changed_or_missing_files': []},
    'source': audit,
    'source_stage_counts_are_pre_execution_snapshots': True,
    'static': static, 'initial_failed_static_gate': initial_static,
    'host_inspection_corrections': correction, 'unit': unit,
    'correctness': {'executed': bool(records), 'record_identities': actual_identities,
                     'expected_full_identities': expected, 'h20a_passed': numeric_passed,
                     'complete_records': len(records), 'records': records, 'native54': False,
                     'tolerances_unchanged': True, 'launcher_exit_code': 0 if raw['passed'] else 1},
    'timing': {**probe['timing_gate'], 'all_samples_retained': True,
               'invalid_rounds_retained': True, 'rounds': raw.get('rounds', []),
               'timing_complete': timing_complete, 'clock_groups': probe['clock_groups']},
    'timed_object': probe,
    'host_gate_note': 'The first object inspection passed the actual register/occupancy/HMMA/store/resource conditions but failed an exact-three-BRA.DIV host heuristic. Existing source/object hashes were preserved. Independent inspection found five CTA-level collective slow paths, exactly three grid membar/arrival/wait protocols and two exits only after the third grid boundary. The initial failed report and all helper errors are retained.',
    'candidate_created': False, 'score_claimed': False, 'official_peak_fraction': None,
    'native54_completed': False, 'memcheck_completed': False,
    'nine_audits_completed': False, 'official_six_shape_completed': False,
    'new_official_trajectory_point': None,
    'official_trajectory_points': [{'id': 'C001', 'peak_fraction': 0.0908},
                                    {'id': 'C004', 'peak_fraction': 0.0939},
                                    {'id': 'C008', 'peak_fraction': 0.0953},
                                    {'id': 'C010', 'peak_fraction': 0.0967}],
    'inventory_scope': 'All ordinary R056 files at this checkpoint: actual SM120 objects/SASS/resources, retained failed host inspections, frozen sources/unit/protocol, measured unit, raw H20 samples and independent post-verification. Excludes live generator log/sidecar, this manifest and bytecode caches.',
    'file_count': len(files), 'files': files,
    'knowledge_cards_used': [], 'knowledge_uses': [],
    'other_models_or_website_optimization_traces_used': False,
    'hardware_counter_measured': False, 'active_occupancy_utilization_measured': False,
    'logical_bytes_per_second_is_not_dram_bandwidth': True,
}
(run / 'evidence-manifest-v1.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'manifest_sha256': sha(run / 'evidence-manifest-v1.json'),
                  'bytes': (run / 'evidence-manifest-v1.json').stat().st_size,
                  'files': len(files), 'parent_files_revalidated': len(parent['files']),
                  'failure_stage': probe['failure_stage'], 'raw_passed': raw['passed'],
                  'formal_correctness_records': len(records), 'numeric_passed': numeric_passed,
                  'formal_timing_samples': actual_samples, 'valid_rounds': len(valid_rounds),
                  'time_ratio': raw.get('timing', {}).get('gemv_over_baseline_time_ratio'),
                  'gemv_median_ms': raw.get('timing', {}).get('gemv_median_ms'),
                  'candidate_created': False, 'official_peak_fraction': None}, indent=2))
