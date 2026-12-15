"""Prepare the actual R056 failed diagnostic, never an official trajectory point."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import statistics


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / 'evidence-manifest-v1.json').read_text())
raw = json.loads((run / 'probe-v1.json').read_text())
external = json.loads((run / 'probe-build-result-v1.json').read_text())
record_id = 'round-056-t1-mma-cooperative-full-w1-01'
assert manifest['id'] == record_id
assert not manifest['passed'] and not raw['passed'] and not external['production_candidate_ready_for_native_validation']
assert manifest['correctness']['h20a_passed'] and manifest['correctness']['complete_records'] == 18
assert manifest['timing']['timing_complete'] and manifest['timing']['actual_samples'] == 150
assert manifest['timing']['actual_valid_rounds'] == 4
assert not manifest['timing']['passed'] and not manifest['timing']['H16_speed_passed']
assert sum(len(measurement['samples']) for item in raw['rounds'] for measurement in item['measurements'].values()) == 150
valid = [item for item in raw['rounds'] if item['valid']]
assert len(valid) == 4 and len(raw['rounds']) == 5
c010_ms = statistics.median(item['measurements']['c010']['median_ms'] for item in valid)
candidate_ms = statistics.median(item['measurements']['gemv']['median_ms'] for item in valid)
ratio = candidate_ms / c010_ms
assert raw['timing']['c010_median_ms'] == c010_ms
assert raw['timing']['gemv_median_ms'] == candidate_ms
assert raw['timing']['gemv_over_baseline_time_ratio'] == ratio
assert c010_ms == 0.41625599563121796
assert candidate_ms == 0.40140800178050995
assert ratio == 0.9643296576949186
assert manifest['parent']['files_revalidated'] == 66
assert manifest['parent']['changed_or_missing_files'] == []
assert manifest['status'] == 'failed_t1_no_production_candidate'
assert not manifest['candidate_created'] and manifest['official_peak_fraction'] is None
assert manifest['file_count'] == len(manifest['files'])
assert external['timed_object_consistent'] and external['unit_probe_full_sass_equal']
assert not external['candidate_created'] and external['official_peak_fraction'] is None
assert not (project / 'observability/iterations' / (record_id + '.json')).exists()
assert not (run / 'registration-input-v1.json').exists()
canonical = [str(((root if kind == 'unit' else project) / path).relative_to(root))
             for kind, path in manifest['source']['canonical'].items()]
extra = [str(run.relative_to(root)) + '/' + name for name in (
    'evidence-manifest-v1.json', 'evidence-generator-v1.log', 'evidence-generator-v1.log.launcher.json')]
record = {
    'schema_version': 1, 'id': record_id,
    'project': 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE', 'round': 56,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': '1128 CTA保留原W1并行：数值通过，0.964330/0.401408ms联合速度门限失败',
    'summary': (
        'H28把W1的原1152个virtual tiles交给1128 physical CTAs，每1104个CTA一块、24个两块，'
        '再在同一个256-thread cooperative kernel中做9路finish、576个W2 tile和fixed-order combine，'
        '保持三处真实grid.sync、R055的pair128 W1、单FP32链、W2、workspace、routing及数学不变。'
        '真实SM120对象40 registers、理论6 CTA/SM，1128 cooperative-grid fit、零stack/local，8条BF16 HMMA。'
        'unit 1 test/1.291s无skip，poison重复、动态输入/route及partial/hidden/down/output检查通过。'
        '完整H20 18/18数值全finite/bad_elements=0、150 samples、4轮同频；C010 median 0.416255995631218ms，'
        'R056 0.401408001780510ms，时间比0.964329657694919，两个速度门限均失败；不作生产候选。'
    ),
    'workload': (
        '固定UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36、SM120；冻结reference/C010/tolerance及timing函数。'
        '真实BF16 8 routed+shared专家、动态ids、全W1/W2及FP32 accumulate；15行zero padding不冒充实token。'
        'W1 virtual[576,2,1]全部覆盖，low+high FP32、BF16 gate/up、SiLU×up、hidden/down和fixed combine不变。'
        'seed42/123/456三stress，两实现18条；seed2026五轮AB/BA，每实现每轮10 warmup+15 CUDA-event samples，'
        '每sample前128MiB L2 flush。全部150样本、每轮clock边界及一个无效轮原样保留，未挑样本或跨窗口拼接。'
        'T=1诊断，不是native54、memcheck、生产对象或官方六shape。'
    ),
    'status': 'failed', 'comparison_key': None, 'baseline_id': 'round-054-t1-mma-w1-pair128-u2-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': (
        'H28证明1128个真实resident CTAs的four-phase kernel数学/对象成立，但0.964330相对时间比及0.401408ms均未达门限。'
        '不把理论6 CTA/SM当作active occupancy utilization，不与R055另一个timing窗口拼收益，不放宽门限。'
        '结构上W2目前只给blockIdx.x 0..575；尚无逐phase测量，不能据此认定瓶颈或声称某些SM闲置。'
        '下一候选应先以独立placement calibration确认physical CTA/SMID映射，再预登记将576 W2 tiles均衡映射到'
        '1128 resident CTAs，而不改变任何真实W1/W2数值、grid.sync或timing protocol； calibration不是正式score。'
    ),
    'limitations': (
        '没有新增official peak_fraction、native54、memcheck、9 audits或六shape，没有hardware counter、'
        '局部kernel phase时间或active occupancy利用率。逻辑权重bytes/s不是DRAM带宽。'
        '首次SASS启发式要求恰好3条BRA.DIV，实际为5条；独立核验5条均只有CTA-level collective/返回，'
        '3个grid membar/arrival/wait协议及third-grid后的EXIT均存在，原失败报告/对象/源不变。'
        '源冻结顺序比较及frozen复用、SASS检查SHF/EXIT预期错误也全部保留；这些不是CUDA numeric failure。'
        '未重跑unit或H20挑选较好样本，未改reference/tolerance/timing，未用其他模型或网站的优化trace。'
    ),
    'stages': [
        {'name': 'frozen_sources_exact_virtual_mapping_and_unmodified_protocol', 'status': 'completed'},
        {'name': 'real_sm120_1128_grid_resource_hmma_and_grid_synchronization_gate', 'status': 'completed'},
        {'name': 'one_dynamic_route_repeatability_unit_zero_skip', 'status': 'completed'},
        {'name': 'full_18_numeric_records', 'status': 'completed'},
        {'name': 'five_abba_rounds_all_150_samples_and_clock_boundaries', 'status': 'completed'},
        {'name': 'independent_actual_timed_object_and_protocol_revalidation', 'status': 'completed'},
        {'name': 'joint_090_relative_and_0350ms_absolute_gate', 'status': 'failed'},
        {'name': 'production_native54_memcheck_audits_official_six_shape', 'status': 'skipped'},
    ],
    'evidence': sorted(set(list(manifest['files']) + canonical + extra)),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': '保留原W1并行的1128-CTA cooperative映射数值正确，但增加resident CTA本身没有达到0.90/0.350ms速度门限。',
    'formal_correctness_records': 18, 'formal_timing_samples': 150,
    'profile_formal_timing_samples': 0, 'profile_custom_kernel_observations': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'raw_probe_sha256': sha(run / 'probe-v1.json'),
    'evidence_manifest_sha256': sha(run / 'evidence-manifest-v1.json'),
}
assert all((root / path).is_file() for path in record['evidence'])
(run / 'registration-input-v1.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'id': record_id, 'status': 'failed', 'peak_fraction': None,
                  'correctness_records': 18, 'timing_samples': 150, 'valid_rounds': 4,
                  'c010_median_ms': c010_ms, 'candidate_median_ms': candidate_ms, 'time_ratio': ratio,
                  'evidence_count': len(record['evidence']), 'knowledge_uses': []}, indent=2))
