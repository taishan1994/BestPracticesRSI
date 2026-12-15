"""Prepare the actual failed R055 iteration, never an official trajectory candidate."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
raw = json.loads((run / "probe-v1.json").read_text())
assert manifest['id'] == 'round-055-t1-mma-cooperative-phases-01'
assert not manifest['passed'] and manifest['correctness']['h20a_passed']
assert manifest['correctness']['complete_records'] == 18
assert manifest['timing']['timing_complete'] and manifest['timing']['actual_samples'] == 150
assert not manifest['timing']['passed'] and not manifest['timing']['H16_speed_passed']
assert manifest['parent']['files_revalidated'] == 82
assert manifest['file_count'] == len(manifest['files'])
external = json.loads((run / 'probe-build-result-v1.json').read_text())
assert external['timed_object_consistent'] and external['unit_probe_full_sass_equal']
assert not external['candidate_created'] and external['official_peak_fraction'] is None
record_id = manifest['id']
assert not (project / 'observability/iterations' / (record_id + '.json')).exists()
assert not (run / 'registration-input-v1.json').exists()
canonical = [str(((root if kind == 'unit' else project) / path).relative_to(root))
             for kind, path in manifest['source']['canonical'].items()]
extra = [str(run.relative_to(root)) + '/' + name for name in (
    'evidence-manifest-v1.json', 'evidence-generator-v1.log', 'evidence-generator-v1.log.launcher.json')]
record = {
    'schema_version': 1, 'id': record_id,
    'project': 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE', 'round': 55,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': '真实单cooperative四阶段kernel：数值通过，0.905521/0.377856ms联合速度门限失败',
    'summary': (
        'H27将R054 W1 pair128/unroll2、两个half-K partial、fixed-order finish、W2及九路combine放入'
        '576 CTA×256 threads的单个cooperative kernel，每个CTA顺序做两个W1 half，三处真实grid.sync；'
        '实际cudaLaunchCooperativeKernel，不回退旧四kernel。真实SM120对象44 registers、理论5 CTA/SM，'
        '576-grid cooperative容量fit，8条BF16 HMMA、W1两条128-bit load、零stack/local。'
        'unit 1 test/1.127s无skip，16次poison后重复、fresh input/route及partial/hidden/down/output均通过。'
        '完整H20 18/18数值全finite/bad_elements=0、150 samples、4轮同频；C010 0.417279988527298ms，'
        'R055 0.3778560012578964ms，时间比0.9055215003035726，两个速度门限均失败。'
    ),
    'workload': (
        '固定UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36、SM120；冻结reference/C010/tolerance及timing函数。'
        'BF16真实8 routed+shared专家、动态ids、完整W1/W2，15行zero padding不冒充工作量，FP32 accumulate。'
        'W1保持virtual[576,2,1]，先low+high FP32再BF16 gate/up、SiLU×up、hidden/down和fixed combine。'
        'seed42/123/456三stress，共两实现18条数值；seed2026五轮AB/BA，每实现每轮10 warmup+15 '
        'CUDA-event samples，每sample前128MiB L2 flush，保留所有150样本及2265→2280的无效轮。'
        'T=1诊断，不是native54、生产候选或官方六shape。'
    ),
    'status': 'failed', 'comparison_key': None, 'baseline_id': 'round-054-t1-mma-w1-pair128-u2-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144, 'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': (
        'H27证明真实cooperative四阶段可通过完整数值，但0.905521相对时间比和0.377856ms绝对时间均未达门限，'
        '不放宽门限、不作生产候选。不把本窗口数字与R054不同频率/timing窗口拼成收益；尚无局部kernel phase'
        '测量或hardware counter。下一种结构独立预登记为保留原W1并行的cooperative映射：不能超过API容量，'
        '用最多6 CTA/SM的1128物理CTA覆盖1152 W1 virtual tiles，而不是重复576 CTA两段串行；先过对象/资源门禁。'
    ),
    'limitations': (
        '没有新增official peak_fraction、native54、memcheck、9 audits或六shape。没有NSYS逐phase测量或NCU '
        'counter，不能声称实测DRAM/stall/cache/MFU/active occupancy utilization。没有局部profile，'
        '四kernel NSYS关联只属于R054。CUDA API理论5 CTA/SM只是静态必要条件。'
        '首次检查错误地将runtime 32B和cuobjdump reserved-inclusive1056B混为一谈，并漏解析uniform BRA；'
        '旧报告保留。修正后的原始SASS/对象独立核验通过。两个辅助diff及dump命名失败的日志也均保留，'
        '没有重跑unit/H20挑选较好样本。unit只改了这一个API shared解释，计算/reference/protocol未改。'
    ),
    'stages': [
        {'name': 'frozen_cooperative_sources_and_prescribed_gate', 'status': 'completed'},
        {'name': 'real_sm120_cooperative_resource_and_sass_gate', 'status': 'completed'},
        {'name': 'one_dynamic_route_repeatability_unit_zero_skip', 'status': 'completed'},
        {'name': 'full_18_numeric_records', 'status': 'completed'},
        {'name': 'five_abba_rounds_all_150_samples_and_clock_boundaries', 'status': 'completed'},
        {'name': 'joint_090_relative_and_0350ms_absolute_gate', 'status': 'failed'},
        {'name': 'production_native54_memcheck_audits_official_six_shape', 'status': 'skipped'},
    ],
    'evidence': sorted(set(list(manifest['files']) + canonical + extra)),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': '单个grid-wide cooperative kernel可保持原四阶段数学并减少独立launch；本实现数值成立，但保留预登记0.90/0.350ms联合门限时速度失败。',
    'formal_correctness_records': 18, 'formal_timing_samples': 150,
    'profile_formal_timing_samples': 0, 'profile_custom_kernel_observations': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'raw_probe_sha256': sha(run / 'probe-v1.json'),
    'evidence_manifest_sha256': sha(run / 'evidence-manifest-v1.json'),
}
assert all((root / path).is_file() for path in record['evidence'])
(run / 'registration-input-v1.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'id': record_id, 'status': 'failed', 'peak_fraction': None,
                  'formal_correctness_records': 18, 'formal_timing_samples': 150,
                  'profile_formal_timing_samples': 0, 'evidence_count': len(record['evidence']),
                  'knowledge_uses': []}, indent=2, ensure_ascii=False))
