"""Seal R062's bounded observation and create its explicit Dashboard input."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import struct

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r062-n192-failure-memory-staging'
r061 = project / 'runs/r061-n192-static-resource-audit'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
result = json.loads((run / 'diagnostic-result-v1.json').read_text())
launcher = json.loads((run / 'memcheck-v1.log.launcher.json').read_text())
raw_log = (run / 'memcheck-v1.log').read_text()
assert launcher['exit_code'] == 99
assert launcher['environment_overrides']['CUDA_VISIBLE_DEVICES'] == result['uuid'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert launcher['command'][1:4] == ['--tool', 'memcheck', '--error-exitcode=99']
assert 'CUDA API Warning: Selective device code recompilation in progress.' in raw_log
assert '========= ERROR SUMMARY: 1 error' in raw_log
assert 'Invalid __' not in raw_log and 'Invalid read' not in raw_log and 'Invalid write' not in raw_log
assert 'AFTER_REAL_FORWARD: sanitizer-visible CUDA completion; no timing recorded' in raw_log
assert result['actual_solution_forward_count'] == 1
assert result['diagnostic_completed'] is True
assert result['timing_samples'] == 0 and result['same_failed_driver_repeated_for_timing'] is False
assert result['official_check_correctness_pass'] is False
assert result['official_check_message'] == 'solution contains NaN'
assert result['new_weight_initialization']['same_as_r061_cpu_rng_weights_claimed'] is False
assert result['candidate_created'] is False and result['official_peak_fraction'] is None
assert set(result['stages']) == {'gathered_x', 'w1_hidden', 'w2_down', 'output'}
assert result['driver_sha256'] == sha(run / 'memcheck_stage_driver_v1.py')
for name, digest in result['source_sha256'].items():
    assert sha(r061.parent.parent / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype' / name) == digest
assert sha(r061 / 'build-n192-sm120-v1/moe_fused_silu.cuda.o') == result['object_sha256']
assert sha(r061 / 'build-n192-sm120-v1/glm52_moe_n192_prototype.so') == result['extension_sha256']
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'

raw_checks = {}
for name, stage in result['stages'].items():
    path = run / f'{name}-bf16-bits-v1.bin'
    bits = path.read_bytes()
    assert len(bits) == 2 * stage['elements']
    if name != 'output':
        assert bits == b'\xff' * len(bits)
        assert stage['nan'] == stage['elements'] and stage['finite'] == stage['inf'] == 0
    else:
        exponents = ((value >> 7) & 0xff for value, in struct.iter_unpack('<H', bits))
        finite = sum(exponent != 255 for exponent in exponents)
        assert finite == stage['finite'] == 1344
        assert stage['nan'] == 2752 and stage['inf'] == 0
    raw_checks[name] = {'file': path.name, 'sha256': sha(path),
                        'all_bytes_ff': name != 'output', 'counts_match_result': True}
assert (run / 'reference-output-bf16-bits-v1.bin').stat().st_size == 8192
assert result['reference_output_all_finite'] is True

manifest = run / 'evidence-manifest-v1.json'
iteration = run / 'dashboard-r062-v1.json'
observation = project / 'observability/iterations/round-062-n192-memcheck-warning-poisoned-stages-01.json'
interpretation = run / 'interpretation-v1.json'
for path in (manifest, iteration, observation, interpretation):
    assert not path.exists(), path
interpretation_record = {
    'kind': 'r062_raw_log_and_bf16_bit_file_interpretation_only',
    'new_forward_count': 0, 'new_timing_samples': 0,
    'sanitizer_exit_code': launcher['exit_code'],
    'sanitizer_error_summary': 'ERROR SUMMARY: 1 error',
    'selective_device_code_recompilation_warning': True,
    'invalid_access_diagnostic_in_raw_log': False,
    'clean_memcheck_claimed': False, 'invalid_memory_access_proven': False,
    'unchanged_official_checker_pass': False,
    'output_finite': 1344, 'output_nan': 2752, 'output_inf': 0,
    'poisoned_gathered_hidden_down_observed': True,
    'all_custom_kernels_skipped_inferred': False,
    'uninitialized_access_tested': False,
    'root_cause_confirmed': False,
    'stage_files': raw_checks,
    'candidate_created': False, 'official_peak_fraction': None,
}
interpretation.write_text(json.dumps(interpretation_record, indent=2) + '\n')

excluded = {manifest.name, iteration.name, 'close-r062-v1.log', 'close-r062-v1.log.launcher.json'}
files = {}
for path in sorted(run.rglob('*')):
    relative = str(path.relative_to(run))
    if path.is_file() and relative not in excluded and '__pycache__' not in relative:
        files[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
manifest_record = {
    'kind': 'r062_single_forward_memcheck_warning_stage_poison_observation',
    'round': 62, 'created_utc': datetime.now(timezone.utc).isoformat(),
    'files': files, 'actual_n192_forward_count': 1,
    'reference_matched_pass_count': 0, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'sanitizer_exit_code': 99,
    'reported_sanitizer_error_count': 1, 'invalid_access_diagnostic': False,
    'clean_memcheck': False, 'candidate_created': False,
    'official_peak_fraction': None, 'root_cause_confirmed': False,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
    'knowledge_uses': [],
}
manifest.write_text(json.dumps(manifest_record, indent=2, ensure_ascii=False) + '\n')

record = {
    'schema_version': 1,
    'id': observation.stem, 'project': str(project.relative_to(root)), 'round': 62,
    'recorded_at': datetime.now(timezone.utc).isoformat(),
    'title': 'N192单次memcheck遇到重编译警告，真实中间缓冲区保留poison',
    'summary': '冻结的N192对象在指定GPU上完成一次真实T=1前向；使用新GPU种子权重，未声称与R061权重相同。原始官方checker返回solution contains NaN，4096个输出中1344 finite、2752 NaN。gathered XG、W1 hidden和W2 down原始值仍全部0xFFFF poison。memcheck未给出Invalid access，但出现Selective device code recompilation API warning，总计1 error并exit 99，因此既不是越界证据也不是clean memcheck。',
    'workload': '固定GPU UUID、SM120、T=1/seed42输入、八个不同routed experts和一个shared expert，真实完整H4096/I2048/BF16前向，新设备权重seed2026及RNG状态已记录，工作区预填0xFF。保存三个9行中间stage及输出BF16 bits，官方checker名义tolerance验收失败。没有重复失败case、没有计时、没有官方评分。',
    'status': 'failed', 'comparison_key': None, 'baseline_id': 'round-061-n192-static-pass-numeric-fail-01',
    'metrics': {'peak_fraction': None},
    'targets': {'strict_public_peak_fraction_exclusive': 0.144,
                'strong_peak_fraction_exclusive': 0.15,
                'beat_public_0_1440': False, 'beat_strong_0_1500': False},
    'decision': 'H35未获得可判定的invalid access，也未通过clean memcheck；N192仍淘汰且不恢复计时。保存的poison数据不能推出所有自定义kernel没有执行，不能定位pair epilogue，更不能推断动态指令/DRAM/occupancy。下一轮若做C010同条件控制必须独立预登记，不能用重跑N192挑选窗口。',
    'limitations': '不同于R061的GPU生成权重和poison条件；只有本次一个前向。API warning偏后的host backtrace指向BF16 finite谓词，但尚无证据证明它导致前序kernel结果。没有initcheck、每个kernel的执行trace或时钟实测，没有后续54 correctness、native54、九项audit、官方分数或C011。diagnostic_completed只表示脚本完成，不是候选通过。未读其他模型/网站trace，不commit/push。',
    'stages': [
        {'name': 'frozen_object_and_required_uuid_verified', 'status': 'completed'},
        {'name': 'one_real_n192_forward_and_reference', 'status': 'completed'},
        {'name': 'unchanged_official_numeric_checker', 'status': 'failed'},
        {'name': 'raw_stage_bits_preserved', 'status': 'completed'},
        {'name': 'memcheck_invalid_access_conclusion', 'status': 'inconclusive'},
        {'name': 'timing_native54_audits_and_official_score', 'status': 'skipped'},
    ],
    'evidence': [str(p.relative_to(root)) for p in [
        manifest, run / 'diagnosis-before.md', run / 'diagnosis-after.md',
        run / 'memcheck_stage_driver_v1.py', run / 'memcheck-v1.log',
        run / 'memcheck-v1.log.launcher.json', run / 'diagnostic-result-v1.json',
        run / 'interpretation-v1.json', run / 'gathered_x-bf16-bits-v1.bin',
        run / 'w1_hidden-bf16-bits-v1.bin', run / 'w2_down-bf16-bits-v1.bin',
        run / 'output-bf16-bits-v1.bin', run / 'reference-output-bf16-bits-v1.bin',
        r061 / 'build-n192-sm120-v1/moe_fused_silu.cuda.o',
        r061 / 'build-n192-sm120-v1/glm52_moe_n192_prototype.so',
    ]],
    'knowledge_refs': [], 'knowledge_uses': [], 'change_refs': [],
    'hypothesis': 'H35能否用一次真实memcheck/staging观察检测无效访问并缩小N192失败阶段：日志未给invalid access，上游三stage全部保留poison，recompilation warning让clean pass和kernel级归因均不成立。',
    'actual_n192_forward_count': 1, 'formal_correctness_records': 0,
    'reference_matched_pass_count': 0, 'formal_timing_samples': 0,
    'memcheck_exit_code': 99, 'memcheck_reported_errors': 1,
    'invalid_access_reported': False, 'clean_memcheck': False,
    'output_finite_count': 1344, 'output_nan_count': 2752,
    'poisoned_intermediate_stage_count': 3,
    'candidate_created': False, 'official_peak_fraction': None,
    'official_trajectory_sha256': manifest_record['official_trajectory_sha256'],
    'evidence_manifest_sha256': sha(manifest),
}
iteration.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'round': 62, 'status': 'failed', 'memcheck_conclusion': 'inconclusive',
                  'files': len(files), 'actual_n192_forwards': 1,
                  'formal_timing_samples': 0, 'candidate_created': False,
                  'official_peak_fraction': None, 'manifest_sha256': sha(manifest),
                  'dashboard_input_sha256': sha(iteration)}, indent=2))
