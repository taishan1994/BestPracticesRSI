"""Independently recompute R071 clock admission and medians from raw samples; no CUDA."""
from pathlib import Path
import hashlib
import json
import math
import statistics

run = Path(__file__).resolve().parent
raw_path = run / 'paired-result-v1.json'
output_path = run / 'paired-analysis-v1.json'
assert raw_path.is_file()
assert not output_path.exists()
raw = json.loads(raw_path.read_text())
expected_order = [4096, 4127, 1, 8192, 512, 1000]
shapes = raw['shapes']
complete = [shape['shape'] for shape in shapes] == expected_order
if not complete:
    assert raw.get('status') == 'correctness_failed', 'unexpected partial comparison result'

reanalyzed = []
for shape in shapes:
    assert len(shape['rounds']) == 5
    assert len(shape['telemetry']) == 150
    assert all(shape['candidate_checks'][i]['name'] == name
               for i, name in enumerate(('baseline', 'candidate')))
    assert all(item['passed'] for item in shape['candidate_checks'])
    recomputed_rounds = []
    for index, replay in enumerate(shape['rounds']):
        assert len(replay['samples']) == 30
        assert len(replay['timings_ms']['baseline']) == 15
        assert len(replay['timings_ms']['candidate']) == 15
        points = []
        times = {'baseline': [], 'candidate': []}
        for sample in replay['samples']:
            assert sample['round'] == index and 0 <= sample['sample'] < 15
            assert sample['name'] in times
            assert math.isfinite(sample['ms']) and sample['ms'] > 0.0
            for edge in ('before', 'after'):
                point = sample[edge]
                assert isinstance(point['sm_mhz'], int) and isinstance(point['mem_mhz'], int)
                assert isinstance(point['reasons'], str)
                assert math.isfinite(point['power_w'])
                points.append((point['sm_mhz'], point['mem_mhz'], point['reasons']))
            transition = points[-2] == points[-1]
            assert transition == sample['transition_compatible']
            times[sample['name']].append(sample['ms'])
        assert replay['timings_ms'] == times
        compatible = len(set(points)) == 1
        assert compatible == replay['clock_brackets_compatible']
        medians = {name: statistics.median(values) for name, values in times.items()}
        if compatible:
            assert medians == {'baseline': replay['baseline'], 'candidate': replay['candidate']}
            assert math.isclose(replay['speedup_candidate'], medians['baseline'] / medians['candidate'],
                                rel_tol=1e-13, abs_tol=0.0)
        else:
            assert medians == replay['median_ms'] and replay['speedup_candidate'] is None
        recomputed_rounds.append({
            'round': index, 'compatible': compatible,
            'baseline_median_ms': medians['baseline'],
            'candidate_median_ms': medians['candidate'],
            'ratio_baseline_over_candidate': (
                medians['baseline'] / medians['candidate'] if compatible else None),
            'clocks_sm_memory': sorted({(item['before']['sm_mhz'], item['before']['mem_mhz'])
                                       for item in replay['samples']}
                                      | {(item['after']['sm_mhz'], item['after']['mem_mhz'])
                                         for item in replay['samples']}),
            'event_states': sorted({item[edge]['reasons']
                                    for item in replay['samples'] for edge in ('before', 'after')}),
            'raw_sample_count': len(replay['samples']),
        })
    eligible = [entry for entry in recomputed_rounds if entry['compatible']]
    sufficiently_admitted = len(eligible) >= 3
    result = {
        'T': shape['shape'],
        'nominal_correctness_passed_both_models': shape['nominal_correctness_passed'],
        'candidate_checks': shape['candidate_checks'],
        'raw_timed_samples': 150,
        'baseline_timed_samples': 75, 'candidate_timed_samples': 75,
        'compatible_rounds': len(eligible),
        'incompatible_rounds_retained': 5 - len(eligible),
        'sufficiently_admitted_three_or_more': sufficiently_admitted,
        'diagnostic_status': 'paired_local_diagnostic' if sufficiently_admitted else 'inconclusive',
        'rounds': recomputed_rounds,
        'geometric_mean_eligible_round_ratio': (
            math.exp(statistics.fmean(math.log(entry['ratio_baseline_over_candidate'])
                                     for entry in eligible)) if sufficiently_admitted else None),
        'official_peak_fraction': None,
    }
    reanalyzed.append(result)

all_sufficient = complete and all(item['sufficiently_admitted_three_or_more'] for item in reanalyzed)
parent_summary_path = run / 'paired-completion-v1.json'
parent_summary = json.loads(parent_summary_path.read_text()) if parent_summary_path.is_file() else None
output = {
    'kind': 'r071_independent_cpu_reanalysis_from_raw_timing_samples',
    'created_at_utc': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
    'all_six_shapes_present': complete,
    'observed_shapes': [item['T'] for item in reanalyzed],
    'expected_order': expected_order,
    'raw_comparison_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    'raw_comparison_tool_sha256': raw['comparison_tool_sha256'],
    'original_seed_and_shape_order_preserved': (complete and all(item['seed'] == 2026 for item in shapes)),
    'raw_timing_samples': sum(len(shape['telemetry']) for shape in shapes),
    'completed_rounds': sum(len(shape['rounds']) for shape in shapes),
    'per_model_forward_counts_implied_by_complete_protocol': {
        'baseline': 516, 'candidate': 516,
        'breakdown_per_model': '6 nominal + 60 warmup + 450 CUDA-event timed',
    } if complete else None,
    'ordinary_reference_forward_count': 6 if complete else len(shapes),
    'sufficient_admission_requires_three_compatible_rounds': True,
    'parent_child_summary': parent_summary,
    'shapes': reanalyzed,
    'geometric_mean_of_six_per_shape_geometric_means': (
        math.exp(statistics.fmean(math.log(item['geometric_mean_eligible_round_ratio'])
                                 for item in reanalyzed)) if all_sufficient else None),
    'official_benchmark_invoked': False,
    'official_peak_fraction': None,
    'C011_created': False,
    'clock_fences_are_point_samples_not_continuous_frequency_certification': True,
    'knowledge_refs': [], 'knowledge_uses': [],
}
assert not output_path.exists()
output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({
    'complete': complete,
    'status_per_shape': [{'T': item['T'], 'compatible_rounds': item['compatible_rounds'],
                          'local_paired_ratio': item['geometric_mean_eligible_round_ratio'],
                          'status': item['diagnostic_status']} for item in reanalyzed],
    'overall_six_shape_ratio_if_fully_admitted': output['geometric_mean_of_six_per_shape_geometric_means'],
    'raw_timing_samples': output['raw_timing_samples'],
    'official_peak_fraction': None,
}, indent=2))
