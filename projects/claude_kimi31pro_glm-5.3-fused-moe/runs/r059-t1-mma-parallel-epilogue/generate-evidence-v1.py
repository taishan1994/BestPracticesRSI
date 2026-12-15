"""Inventory actual R059 evidence, outcomes and all retained failed attempts."""
from datetime import datetime, timezone
from pathlib import Path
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
audit = load('source-audit-v2.json')
static = load('compile-resource-v1.json')
unit = load('unit-v1-result.json')
semantic = load('synchronization-result-v1.json')
initial_static = load('compile-resource-v1.json') if (run / 'compile-resource-v1.json').exists() else None
assert static['passed'] and all(static['gates'].values())
assert semantic['passed'] and all(semantic['semantic_gates'].values())
assert semantic['object_sha256'] == static['build']['artifacts']['object']['sha256']
assert unit['test_count'] == 1 and unit['skip'] is False and unit['log_exit_code'] == 0
assert probe['timed_object_consistent'] and probe['unit_probe_full_sass_equal']
assert probe['official_peak_fraction'] is None and not probe['candidate_created']
assert probe['production_candidate_ready_for_native_validation'] == (raw['passed'] and probe['timed_object_consistent'])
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
assert probe['unit_probe_resource_match'] and all(probe['unit_probe_instruction_match'].values())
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
assert actual_identities == expected[:len(records)]
numeric_passed = len(records) == 18 and all(
    item['passed'] and item['finite'] and item['bad_elements'] == 0 for item in records)
assert numeric_passed == probe['numeric_gate']['passed']
assert raw['passed'] == (probe['numeric_gate']['passed'] and probe['timing_gate']['passed'])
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
for name, status in (('prepare-r059-v2.log', 0), ('prepare-unit-v2.log', 1),
                     ('prepare-unit-v3.log', 0), ('prepare-validation-tools-v1.log', 0),
                     ('prepare-closeout-tools-v1.log', 1),
                     ('prepare-closeout-tools-v2.log', 1), ('prepare-closeout-tools-v3.log', 1),
                     ('prepare-close-v1.log', 0), ('inspect-build-v1.log', 0),
                     ('verify-synchronization-paths-v1.log', 0), ('unit-v1.log', 0),
                     ('record-unit-v1.log', 0), ('probe-v1.log', 0 if raw['passed'] else 1),
                     ('verify-probe-v1.log', 0)):
    assert load(name + '.launcher.json')['exit_code'] == status, name
parent_path = run.parent / 'r058-t1-mma-cooperative-w2-grid-lifetime/evidence-manifest-v1.json'
parent = json.loads(parent_path.read_text())
assert not parent['passed'] and parent['parent']['files_revalidated'] == 53
assert len(parent['files']) == 101
for relative, item in parent['files'].items():
    path = root / relative
    assert path.is_file(), relative
    assert path.stat().st_size == item['bytes'], relative
    assert sha(path) == item['sha256'], relative
assert not (run / 'evidence-manifest-v1.json').exists()
exclude = {'evidence-manifest-v1.json', 'evidence-generator-v1.log',
           'evidence-generator-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
        relative = str(path.relative_to(run))
        if relative not in exclude:
            files[str(path.relative_to(root))] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
launcher_records = {name: load(name + '.launcher.json')
                    for name in sorted(path.name for path in run.glob('*.log')
                                       if (run / (path.name + '.launcher.json')).is_file())
                    if name not in exclude}
manifest = {
    'created_at': datetime.now(timezone.utc).isoformat(), 'round': 59,
    'id': 'round-059-t1-mma-parallel-epilogue-01',
    'status': ('t1_h20_passed_pending_production_validation' if raw['passed']
               else 'failed_t1_no_production_candidate'),
    'passed': raw['passed'],
    'decision': ('H31 parallel finish/combine T=1 passed the preregistered joint H20 gate; only production/native validation may start, not an official point.'
                 if raw['passed'] else
                 'H31 parallel finish/combine T=1 failed admission. Actual numeric/timing outcomes and all host preparation failures retained; no production candidate or official point.'),
    'parent': {'run': 'r058-t1-mma-cooperative-w2-grid-lifetime',
               'manifest_sha256': sha(parent_path), 'files_revalidated': len(parent['files']),
               'changed_or_missing_files': []},
    'source': audit, 'source_stage_counts_are_pre_execution_snapshots': True,
    'static': static, 'synchronization': semantic,
    'unit': unit,
    'correctness': {'executed': bool(records), 'record_identities': actual_identities,
                    'expected_full_identities': expected, 'h20a_passed': numeric_passed,
                    'complete_records': len(records), 'records': records, 'native54': False,
                    'tolerances_unchanged': True, 'launcher_exit_code': 0 if raw['passed'] else 1},
    'timing': {**probe['timing_gate'], 'all_samples_retained': True,
               'invalid_rounds_retained': True, 'rounds': raw.get('rounds', []),
               'timing_complete': timing_complete, 'clock_groups': probe['clock_groups']},
    'timed_object': probe, 'launcher_records': launcher_records,
    'retained_host_and_unit_failures': {
        'preparation_v1_unterminated_metadata_literal_before_source_creation': True,
        'preparation_v1_bytes_write_text_error_after_unexecuted_canonical_source_creation': True,
        'unexecuted_unit_stale_variant_repaired_before_build': True,
        'checker_parent_audit_path_repaired_before_build': True,
        'unit_v2_helper_count_assertion_after_unit_freeze_retained': True,
        'completed_no_skip_unit_had_no_failure': True,
        'no_failed_log_or_frozen_v1_source_overwritten': True},
    'candidate_created': False, 'score_claimed': False, 'official_peak_fraction': None,
    'native54_completed': False, 'memcheck_completed': False,
    'nine_audits_completed': False, 'official_six_shape_completed': False,
    'new_official_trajectory_point': None,
    'official_trajectory_points': [{'id': 'C001', 'peak_fraction': 0.0908},
                                   {'id': 'C004', 'peak_fraction': 0.0939},
                                   {'id': 'C008', 'peak_fraction': 0.0953},
                                   {'id': 'C010', 'peak_fraction': 0.0967}],
    'inventory_scope': 'All ordinary R059 files at this checkpoint: actual SM120 objects/SASS/resources, frozen sources and host preparation repairs, successful no-skip unit, raw H20 samples and independent timed-object verification. Excludes live generator log/sidecar, this manifest and bytecode caches.',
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
