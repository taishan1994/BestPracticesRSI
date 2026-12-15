"""Seal standalone CPU-only residue analysis; no forward or official result."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r067-n192-hidden-bit-localization'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
r = json.loads((run / 'channel-localization-v1.json').read_text())
prior = project / 'runs/r066-n192-direct-so-stage-capture'
assert sha(prior / 'evidence-manifest-v1.json') == '7e26af0c1de3e262567b272e352e9ef0d66e9a0fb6f76a422762ff31c66f604d'
assert r['prior_run_manifest_sha256'] == '7e26af0c1de3e262567b272e352e9ef0d66e9a0fb6f76a422762ff31c66f604d'
assert not r['cuda_initialized_during_cpu_analysis'] and r['additional_gpu_forward_count'] == 0
assert r['near_scale_finite_elements'] == 16310
assert r['near_scale_c010_bitwise_different'] == 16300
assert r['near_scale_fp64_median_abs_delta_from_c010'] == 1.041015625
assert sum(x['extreme_finite_abs_gt_1e30'] for x in r['residues']['modulo_8']) == 247
assert sum(x['nan'] for x in r['residues']['modulo_16']) == 58
assert sum(x['inf'] for x in r['m128_tiles']) == 60
assert all(x['nan'] + x['inf'] + x['extreme_finite_abs_gt_1e30'] for x in r['m128_tiles'])
assert r['root_cause_proven'] is False and r['timing_samples'] == 0
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r067-v1.json'
observation = project / 'observability/iterations/round-067-n192-hidden-channel-localization-01.json'
assert not manifest.exists() and not iteration.exists() and not observation.exists()
files = {}
for path in sorted(run.iterdir()):
    if path.is_file() and path.name not in {manifest.name, iteration.name}:
        files[path.name] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest_record = {
    'kind': 'r067_post_close_cpu_only_n192_residue_analysis',
    'created_utc': datetime.now(timezone.utc).isoformat(), 'round': 67, 'files': files,
    'prior_r066_manifest_sha256': sha(prior / 'evidence-manifest-v1.json'),
    'additional_gpu_forward_count': 0, 'cuda_initialized': False,
    'near_scale_c010_bitwise_different_count': 16300,
    'near_scale_c010_bitwise_denominator': 16310,
    'root_cause_proven': False, 'formal_timing_samples': 0,
    'formal_correctness_records': 0, 'candidate_created': False,
    'official_peak_fraction': None,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2, ensure_ascii=False) + '\n')
record = {
    'schema_version': 1, 'id': observation.stem, 'project': str(project.relative_to(root)),
    'round': 67, 'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': '密封N192隐藏层bits的CPU定位：广泛数值差异，未获单一fragment根因',
    'summary': '仅CPU读取R066已封存真实workspace，不新增CUDA。非有限/极端值覆盖所有mod-8/16与M128半区；16310个不超过C010最大幅值的N192有限元素中16300与C010 bits不同，FP64误差中位数1.041015625。这些不支持仅低位舍入的解释，但也不证明某个fragment、编译器或predicate根因。',
    'workload': '读取R066真实N192 T=1/seed42 W1 raw bits和R063同输入/权重C010控制；按通道residue/M128分块统计，零GPU forward、零timing。C010不是逐元素bit-exact W1 oracle。',
    'status': 'inconclusive', 'comparison_key': None,
    'baseline_id': 'round-066-n192-direct-workspace-stage-bits-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144,
                'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': '没有足够证据选择性地重写某个N192 fragment或predicate；冻结N192仍淘汰。下一次只在独立新源码/对象中探索尚未实现过的N64 token tile并做数值准入，不复活N192计时。',
    'limitations': '控制器之间W1数值差并不独立证明GEMM真值错误，Root cause未确定，没有N192 memory-safety或硬件counter。无正式correctness/timing/score/C011。结果打印小helper误用了外层modulo_8 key，发生于完整JSON已保存之后；不伪作CUDA错误。没有实际交互式Dashboard检查。',
    'stages': [
        {'name': 'r066_manifest_and_saved_bits_verified', 'status': 'completed'},
        {'name': 'cpu_only_residue_and_difference_analysis', 'status': 'completed'},
        {'name': 'result_display_nested_key_correction', 'status': 'completed'},
        {'name': 'n192_root_cause_identification', 'status': 'inconclusive'},
        {'name': 'candidate_timing_and_official_score', 'status': 'skipped'},
    ],
    'evidence': [str(p.relative_to(root)) for p in [
        manifest, run / 'diagnosis-before.md', run / 'diagnosis-after.md',
        run / 'localize_failure_cpu_v1.py', run / 'cpu-localization-v1.log',
        run / 'channel-localization-v1.json',
        prior / 'evidence-manifest-v1.json', prior / 'w1_hidden-bf16-bits-v1.bin',
    ]],
    'hypothesis': '若N192异常有固定fragment residue可用bits定位；实际未出现紧凑residue，且普通幅值元素也大多显著不同。不能把残差异常硬归为单一地址映射。',
    'additional_gpu_forward_count': 0, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': manifest_record['official_trajectory_sha256'],
    'evidence_manifest_sha256': sha(manifest),
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 67, 'additional_forwards': 0, 'root_cause_proven': False,
                  'manifest_sha256': sha(manifest), 'dashboard_input_sha256': sha(iteration)}, indent=2))
