"""Prepare the observed R059 failed diagnostic, never an official point."""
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
record_id = 'round-059-t1-mma-parallel-epilogue-01'
assert manifest['id'] == record_id and not manifest['passed'] and not raw['passed']
assert external['status'] == 'failed_no_production_candidate' and external['failure_stage'] == 'timing'
assert not external['production_candidate_ready_for_native_validation']
assert manifest['correctness']['h20a_passed'] and manifest['correctness']['complete_records'] == 18
assert manifest['timing']['timing_complete'] and manifest['timing']['actual_samples'] == 150
assert manifest['timing']['actual_valid_rounds'] == 4
assert not manifest['timing']['passed'] and not manifest['timing']['H16_speed_passed']
valid = [item for item in raw['rounds'] if item['valid']]
assert len(valid) == 4 and len(raw['rounds']) == 5
c010_ms = statistics.median(item['measurements']['c010']['median_ms'] for item in valid)
candidate_ms = statistics.median(item['measurements']['gemv']['median_ms'] for item in valid)
ratio = candidate_ms / c010_ms
assert raw['timing']['c010_median_ms'] == c010_ms
assert raw['timing']['gemv_median_ms'] == candidate_ms
assert raw['timing']['gemv_over_baseline_time_ratio'] == ratio
assert c010_ms == 0.4065280109643936 and candidate_ms == 0.3901439905166626
assert ratio == 0.959697683786011
assert manifest['parent']['files_revalidated'] == 101
assert manifest['status'] == 'failed_t1_no_production_candidate'
assert not manifest['candidate_created'] and manifest['official_peak_fraction'] is None
assert manifest['file_count'] == len(manifest['files'])
assert external['timed_object_consistent'] and external['unit_probe_full_sass_equal']
assert external['actual_timed_resources']['fused']['registers'] == 40
assert external['actual_timed_resources']['fused']['stack'] == 0
assert external['actual_timed_resources']['fused']['local'] == 0
assert external['actual_timed_resources']['fused']['shared'] == 1056
assert not (project / 'observability/iterations' / (record_id + '.json')).exists()
assert not (run / 'registration-input-v1.json').exists()
canonical = [str(((root if kind == 'unit' else project) / path).relative_to(root))
             for kind, path in manifest['source']['canonical'].items()]
extra = [str(run.relative_to(root)) + '/' + name for name in (
    'diagnosis-after.md', 'evidence-manifest-v1.json', 'evidence-generator-v1.log',
    'evidence-generator-v1.log.launcher.json')]
record = {
    'schema_version': 1, 'id': record_id,
    'project': 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE', 'round': 59,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': '并行finish/combine：数值通过，0.959698/0.390144ms联合门限失败',
    'summary': (
        'H31保持R058两套真实W1/W2、1128×256 cooperative grid、三条真实grid.sync、partial/workspace和动态路由，'
        '仅把18432个W1 finish元素映射为72 CTA×256 threads、4096个combine输出映射为16 CTA×256 threads，'
        '每线程一个元素，完整唯一覆盖，FP32与BF16 rounding以及shared-first/routed0..7顺序不变。'
        '真实SM120对象40 registers、理论6 CTA/SM、stack/local=0、shared1056B；8条HMMA的两条闭合FP32链、'
        '两条W1 128-bit loads、5个精确operand DIV paths和3个grid协议均通过独立审计。'
        'unit 1 test/1.166s无skip，包含两半partial、packed边界、动态路由和16次poison重算。'
        'H20为18/18全finite/bad_elements=0、150 samples、4轮同频；C010 0.4065280109643936ms，'
        f'R059 {candidate_ms:.15f}ms，时间比{ratio:.15f}，两个速度门限均失败，不生成候选。'),
    'workload': (
        '固定UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36、SM120，reference/C010/tolerance/timing函数未改。'
        'BF16八routed+shared专家，动态ids/weights，全部W1/W2 K与FP32 accumulation；15行zero padding不冒充token。'
        'W1/W2 grids均[576,2,1]，1128×256 cooperative CTAs，workspace626688B，三条真实grid.sync。'
        'finish 9×8×256映射、combine 16×256映射；无普通launch或提前sync绕行。'
        'seed42/123/456三stress，两实现18条；seed2026五轮AB/BA，每实现每轮10 warmup+15 event samples，'
        '每sample前128MiB L2 flush。全部150样本、无效轮和clock边界原样保留，未挑样本或跨窗口拼接。'
        'T=1诊断，不是native54、memcheck、生产候选或官方六shape。'),
    'status': 'failed', 'comparison_key': None,
    'baseline_id': 'round-058-t1-mma-cooperative-w2-grid-lifetime-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': (
        '本H20窗口的0.959698时间比和0.390144ms均未达原0.90/0.350ms联合门限，拒绝此T1结构，不创建候选。'
        '不得把R058不同窗口的0.945055/0.396288ms与本窗口拼成严格配对改进/退化。'
        '不再仅增加finish/combine CTA数，不重复W1 unroll4的44-reg拒绝、强制spill或只改launch-bound。'
        '后续需要真实对象/测量选择新的GEMM工作或访存关系；当前没有phase-local时间或counter证据。'),
    'limitations': (
        '无新增official peak_fraction、native54、memcheck、9 audits或六shape，也没有hardware counters、'
        'phase时间、stall、DRAM、cache hit或active occupancy利用率。理论6 CTA/SM不等于active utilization。'
        '预登记对父finish“每线程循环8个”的措辞不准确；父源实际仅threadIdx.x==0循环8个，后验以冻结源码为准。'
        '保留源准备syntax/write-bytes、unit variant绑定、checker audit路径及helper count/absent-marker失败；'
        '均在真实编译/前向前修复，修复后的unit无skip通过，不将宿主错误冒充CUDA numeric failure。'
        '未用其他模型或网站的优化trace，不commit/push。'),
    'stages': [
        {'name': 'frozen_sources_and_18432_finish_4096_combine_bijection', 'status': 'completed'},
        {'name': 'retained_host_preparation_and_binding_failures', 'status': 'failed'},
        {'name': 'sm120_resources_hmma_grid_operands_and_exit_audit', 'status': 'completed'},
        {'name': 'no_skip_dynamic_route_half_partial_mapping_repeatability_unit', 'status': 'completed'},
        {'name': 'full_18_numeric_records_all_finite_zero_bad', 'status': 'completed'},
        {'name': 'five_abba_rounds_all_150_samples_clock_boundaries', 'status': 'completed'},
        {'name': 'actual_timed_object_full_sass_and_resource_revalidation', 'status': 'completed'},
        {'name': 'joint_090_relative_and_0350ms_absolute_gate', 'status': 'failed'},
        {'name': 'production_native54_memcheck_audits_official_six_shape', 'status': 'skipped'},
    ],
    'evidence': sorted(set(list(manifest['files']) + canonical + extra)),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': '并行独立epilogue输出可减少父轮串行映射工作；实际数值成立，但本联合T=1门限拒绝该结构。',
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
                  'c010_median_ms': c010_ms, 'candidate_median_ms': candidate_ms,
                  'time_ratio': ratio, 'evidence_count': len(record['evidence']),
                  'knowledge_uses': []}, ensure_ascii=False, indent=2))
