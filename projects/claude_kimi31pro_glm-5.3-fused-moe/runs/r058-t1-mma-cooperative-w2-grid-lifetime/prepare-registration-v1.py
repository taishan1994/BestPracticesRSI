"""Prepare the actual failed R058 diagnostic, never an official trajectory point."""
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
record_id = 'round-058-t1-mma-cooperative-w2-grid-lifetime-01'
assert manifest['id'] == record_id
assert not manifest['passed'] and not raw['passed'] and not external['production_candidate_ready_for_native_validation']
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
assert manifest['parent']['files_revalidated'] == 53
assert manifest['status'] == 'failed_t1_no_production_candidate'
assert not manifest['candidate_created'] and manifest['official_peak_fraction'] is None
assert manifest['file_count'] == len(manifest['files'])
assert external['timed_object_consistent'] and external['unit_probe_full_sass_equal']
assert external['actual_timed_resources']['fused'] == {
    'symbol': external['actual_timed_resources']['fused']['symbol'],
    'registers': 40, 'stack': 0, 'shared': 1056, 'local': 0}
assert not (project / 'observability/iterations' / (record_id + '.json')).exists()
assert not (run / 'registration-input-v1.json').exists()
canonical = [str(((root if kind == 'unit' else project) / path).relative_to(root))
             for kind, path in manifest['source']['canonical'].items()]
extra = [str(run.relative_to(root)) + '/' + name for name in (
    'diagnosis-after.md', 'evidence-manifest-v1.json', 'evidence-generator-v1.log',
    'evidence-generator-v1.log.launcher.json')]
record = {
    'schema_version': 1, 'id': record_id,
    'project': 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE', 'round': 58,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': '均衡W2并缩短grid handle：数值通过，0.945055/0.396288ms联合门限失败',
    'summary': (
        'H30保留R056的W1 mapping与三处真实grid.sync，把576个W2输出tile拆成1152个完整覆盖的K1024 half tiles，'
        '映射到1128 resident CTAs，低半+高半FP32后再BF16 down，随后保持shared-first和routed 0..7 fixed order。'
        '临时this_grid().sync()消除了R057-v1的8-byte stack；实际对象为40 registers、理论6 CTA/SM、stack/local=0，'
        '1128 grid fit、8条BF16 HMMA和2条W1 128-bit load。'
        '独立精确operand审计覆盖5条CTA slow paths、3条grid arrival/wait/ivall/yield与2个post-third-grid EXIT。'
        '修复并保留host import和独立unit-reference错误后，unit 1 test/1.355s无skip，16次poison重复、'
        '真实W1/W2 half partial、fragment边界、动态input/route和独立输出全通过。'
        '完整H20为18/18全finite/bad_elements=0、150 samples、4轮同频；C010 0.4193280041217804ms，'
        f'R058 {candidate_ms:.15f}ms，时间比{ratio:.15f}，两个速度门限均失败，不生成候选。'),
    'workload': (
        '固定UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36、SM120，reference/C010/tolerance/timing函数未改。'
        'BF16八routed+shared专家，动态ids/weights，全部W1/W2 K与FP32 accumulation；15行zero padding不冒充实token。'
        'W1/W2 virtual grids均[576,2,1]，1128×256 cooperative CTAs，workspace626688B，三条真实grid.sync。'
        'seed42/123/456三stress，两实现18条；seed2026五轮AB/BA，每实现每轮10 warmup+15 event samples，'
        '每sample前128MiB L2 flush。全部150样本、无效轮和clock边界原样保留，未挑样本或跨窗口拼接。'
        'T=1诊断，不是native54、memcheck、生产候选或官方六shape。'),
    'status': 'failed', 'comparison_key': None, 'baseline_id': 'round-056-t1-mma-cooperative-full-w1-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': (
        'H29/H30均衡W2与零stack cooperative对象数学成立，但本窗口0.945055相对时间比和0.396288ms均未达门限。'
        '不得与R056/R055不同窗口拼收益，也不把理论6 CTA/SM当作active utilization。'
        '源码仍能直接确定finish仅9 CTA、每线程8元素，combine仅1 CTA、每线程16元素，'
        '但无局部计时，不能宣称它们是已测瓶颈。下一H31仅把18,432个finish元素映射到72 CTA×256，'
        '把4096个combine元素映射到16 CTA×256，保持两套GEMM、三条grid.sync、每个输出的rounding与route加法顺序。'),
    'limitations': (
        '无新增official peak_fraction、native54、memcheck、9 audits或六shape，也没有hardware counters、'
        'phase时间、stall、DRAM、cache hit或active occupancy利用率。'
        '旧host检查器只接受三条MOV而拒绝等价CS2R zero-pair；保留失败v2，v3以精确opcode/operand独立核验后通过。'
        '第一次unit因driver future前额外docstring在import期SyntaxError，0 tests/0 forward；'
        '第二次因独立W2 reference漏切hidden K half而matmul shape error，1 test error/1 forward；'
        '修复后第三次unit无skip通过，全部日志与frozen v1 source保留，没有改reference/tolerance/timing。'
        '未用其他模型或网站的优化trace，不commit/push。'),
    'stages': [
        {'name': 'frozen_source_revisions_and_full_mapping_protocol_audit', 'status': 'completed'},
        {'name': 'resource_zero_stack_hmma_exact_operands_grid_and_exit_audit', 'status': 'completed'},
        {'name': 'retained_import_and_independent_reference_failures', 'status': 'failed'},
        {'name': 'corrected_no_skip_dynamic_route_half_partial_repeatability_unit', 'status': 'completed'},
        {'name': 'full_18_numeric_records_all_finite_zero_bad', 'status': 'completed'},
        {'name': 'five_abba_rounds_all_150_samples_clock_boundaries', 'status': 'completed'},
        {'name': 'actual_timed_object_full_sass_and_protocol_revalidation', 'status': 'completed'},
        {'name': 'joint_090_relative_and_0350ms_absolute_gate', 'status': 'failed'},
        {'name': 'production_native54_memcheck_audits_official_six_shape', 'status': 'skipped'},
    ],
    'evidence': sorted(set(list(manifest['files']) + canonical + extra)),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': '均衡W2完整K覆盖并缩短grid handle后，真实对象零stack且数值正确，但联合T=1速度门限仍未通过。',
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
                  'evidence_count': len(record['evidence']), 'knowledge_uses': []}, ensure_ascii=False, indent=2))
