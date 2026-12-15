"""Seal R060 evidence and its honest failed-tooling Dashboard record."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

project = Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/claude_kimi31pro_GLM-5.3-Fused-MoE'))
run = project / 'runs/r060-production-grouped-dram-profile'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r060-v1.json'
assert not manifest.exists() and not iteration.exists()
assert not (project / 'observability/iterations/round-060-c010-dram-counter-permission-01.json').exists()
assert hashlib.sha256((project / 'observability/trajectory.json').read_bytes()).hexdigest() == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
profile = (run / 'profile-v3.log').read_text()
assert 'ERR_NVGPUCTRPERM' in profile
assert '"calls": 4' in profile
build = json.loads((run / 'build-result-v1.json').read_text())
driver = json.loads((run / 'driver-result-v3.json').read_text())
assert build['forward_count'] == 0 and driver['build_directory_reuses_r027'] is False
assert all(call['finite'] and call['dtype'] == 'torch.bfloat16' and call['shape'] == [call['T'], 4096] for call in driver['calls'])
assert [(call['T'], call['role']) for call in driver['calls']] == [(512, 'warmup'), (512, 'measured'), (4096, 'warmup'), (4096, 'measured')]
assert build['extension_sha256'] == driver['extension_sha256']
assert sha(run / 'build-c010-sm120-v1/glm52_moe_c010_device_groups_lda.so') == driver['extension_sha256']
audit = json.loads((run / 'source-audit-v2.json').read_text())
assert audit['compile_count'] == 0 and audit['forward_count'] == 0
assert audit['cuda_changed_lines'] == [31, 140, 453]
for name in ('n192-moe_fused_silu.cu-v1', 'n192-solution.py-v1'):
    assert (run / name).is_file()
required = [
    'diagnosis-before.md', 'diagnosis-after.md', 'source-validation-status.md',
    'source-audit-v2.json', 'prepare-n192-v7.log', 'prepare-n192-v6.log',
    'prepare-n192-v5.log', 'prepare-n192-v4.log', 'prepare-n192-v3.log',
    'prepare-n192-v2.log', 'prepare-n192-v1.log', 'prepare-n192-v2-successful.py',
    'n192-moe_fused_silu.cu-v1', 'n192-solution.py-v1', 'profile_c010.py',
    'build_c010_v1.py', 'profile_c010_v3.py', 'profile-v1.log', 'profile-v2.log',
    'profile-v3.log', 'build-c010-v1.log', 'build-result-v1.json', 'driver-result-v3.json',
    'c010-resource-sm120-v1.log', 'c010-sass-sm120-v1.log', 'close-r060-v1.py',
]
assert all((run / name).is_file() for name in required)
exclusions = {manifest.name, 'close-r060-v1.log', 'close-r060-v1.log.launcher.json', iteration.name}
files = {}
for path in sorted(run.rglob('*')):
    if not path.is_file():
        continue
    relative = str(path.relative_to(run))
    if relative in exclusions or '__pycache__' in relative:
        continue
    files[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
assert all(name in files for name in required)
manifest_record = {
    'kind': 'r060_closed_profiler_permission_failure_and_unexecuted_source_audit',
    'round': 60,
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'scope': 'All run files existing at close except the manifest, dashboard input, post-command closeout wrapper log, and Python bytecode caches.',
    'official_peak_fraction': None,
    'candidate_created': False,
    'n192_compile_count': 0,
    'n192_forward_count': 0,
    'driver_forward_count': 4,
    'formal_correctness_records': 0,
    'formal_timing_samples': 0,
    'profiled_gpu_counter_launches': 0,
    'dram_read_bytes': None,
    'h32_admitted': False,
    'h32_limitation': 'ERR_NVGPUCTRPERM; no metrics, not a zero-traffic observation or automatic rejection/promotion of N192.',
    'r027_build_local_rebuild_disclosed': True,
    'r027_official_build_untouched': True,
    'official_trajectory_sha256': 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793',
    'knowledge_uses': [],
    'files': files,
}
manifest.write_text(json.dumps(manifest_record, indent=2, sort_keys=True) + '\n')
record = {
    'schema_version': 1,
    'id': 'round-060-c010-dram-counter-permission-01',
    'project': 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE',
    'round': 60,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'C010真实GEMM profiling被计数器权限阻塞；N192仅源码审计',
    'summary': 'H32预登记要求检查实际C010 grouped GEMM DRAM读字节。修复Nsight CLI及all-process构建注入挂起后，在独立SM120构建上完成T512/T4096各一次warmup和一次measured forward；四输出均finite，但硬件计数器ERR_NVGPUCTRPERM，没有DRAM或kernel counter结果。另生成N192原型并通过完整源码逆变换及全warp/instruction/lane的host覆盖检查；它只是未执行原型，不表明H32通过。',
    'workload': '固定UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，SM120，BF16八routed+shared专家及完整K/FP32 accumulation不变。C010源/官方协议未改；独立SM120对象编译65.18秒。诊断driver使用seed2026、T512/T4096各一次warmup/measured forward，共4次，均输出[T,4096] BF16且finite；不是reference-matched54 correctness或官方六shape。NCU clock-control none、cache-control all、GemmGrouped regex、launch-skip2/count4，最终因ERR_NVGPUCTRPERM没有选定GPU counter。profile context event和finite记录原样保留，不冒充正式计时或通过。N192编译/前向均为0。',
    'status': 'failed',
    'comparison_key': None,
    'baseline_id': 'round-059-t1-mma-parallel-epilogue-01',
    'metrics': {'peak_fraction': None},
    'targets': {
        'strict_public_peak_fraction_exclusive': 0.144,
        'strong_peak_fraction_exclusive': 0.15,
        'beat_public_0_1440': False,
        'beat_strong_0_1500': False,
    },
    'decision': '无法访问硬件计数器，不能用逻辑tile字节替代DRAM测量，不能评价H32的14/15GiB阈值，也不能据profile上下文计时晋升。N192未编译未前向，不生成候选或C011。若下一轮调查其静态可行性，必须独立预登记并明确不继承H32通过。官方轨迹继续只有C001/C004/C008/C010，最好值C010 0.0967。',
    'limitations': '没有DRAM read/write、实际L2 reuse、active occupancy utilization、stall或MFU。四次诊断输出finite但不是官方correctness记录；所附event值不作为新timing sample比较或选择。v1 CLI错误、v2工具注入挂起与意外重用R027 build-local、v3计数器权限失败全部保留；R027 official-build未触碰。N192的CPU映射枚举只检查逻辑覆盖，不是GPU验证；多个host准备helper失败后完成严格源审计，所有日志保留。无native54、memcheck、9 audits或独立官方六shape，不commit/push，未使用其他模型或网站trace。',
    'stages': [
        {'name': 'preregister_h32_and_unchanged_c010', 'status': 'completed'},
        {'name': 'n192_source_frozen_and_full_inverse_host_audit', 'status': 'completed'},
        {'name': 'retained_cli_and_host_preparation_errors', 'status': 'failed'},
        {'name': 'profile_v2_all_process_injection_stall', 'status': 'failed'},
        {'name': 'fresh_sm120_c010_precompile_and_object_hashes', 'status': 'completed'},
        {'name': 'application_only_four_forward_finite_records', 'status': 'completed'},
        {'name': 'hardware_counter_permission_failure', 'status': 'failed'},
        {'name': 'h32_dram_threshold_and_n192_admission', 'status': 'skipped'},
        {'name': 'n192_object_numeric_timing_and_production', 'status': 'skipped'},
        {'name': 'production_native54_memcheck_audits_official_six_shape', 'status': 'skipped'},
    ],
    'evidence': [
        str(project / 'runs/r060-production-grouped-dram-profile' / name).removeprefix(str(Path.home() / 'p6000/BestPracticesRSI/'))
        for name in [
            'diagnosis-before.md', 'diagnosis-after.md', 'source-validation-status.md',
            'source-audit-v2.json', 'prepare-n192-v7.log', 'prepare-n192-v6.log',
            'prepare-n192-v5.log', 'prepare-n192-v4.log', 'prepare-n192-v3.log',
            'prepare-n192-v2.log', 'prepare-n192-v1.log', 'prepare-n192-v2-successful.py',
            'n192-moe_fused_silu.cu-v1', 'n192-solution.py-v1', 'profile_c010.py',
            'build_c010_v1.py', 'profile_c010_v3.py', 'profile-v1.log', 'profile-v2.log',
            'profile-v3.log', 'build-c010-v1.log', 'build-result-v1.json', 'driver-result-v3.json',
            'build-c010-sm120-v1/glm52_moe_c010_device_groups_lda.so',
            'build-c010-sm120-v1/moe_fused_silu.cuda.o',
            'c010-resource-sm120-v1.log', 'c010-sass-sm120-v1.log',
            'evidence-manifest-v1.json',
        ]
    ],
    'knowledge_refs': [],
    'knowledge_uses': [],
    'change_refs': [],
    'hypothesis': '若真实C010 grouped GEMM DRAM读量明显超过唯一选中权重，可评估扩token覆盖的tile；计数器权限缺失使H32不可测，逻辑tile算术不能替代该观测，也未自动排除独立静态可行性实验。',
    'formal_correctness_records': 0,
    'formal_timing_samples': 0,
    'profile_formal_timing_samples': 0,
    'profile_custom_kernel_observations': 0,
    'driver_finite_forwards': 4,
    'profiled_gpu_counter_launches': 0,
    'candidate_created': False,
    'official_peak_fraction': None,
    'official_trajectory_sha256': manifest_record['official_trajectory_sha256'],
    'evidence_manifest_sha256': sha(manifest),
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 60, 'status': record['status'],
                  'manifest_sha256': sha(manifest), 'dashboard_input_sha256': sha(iteration),
                  'files': len(files), 'official_peak_fraction': None,
                  'candidate_created': False}, indent=2), flush=True)
