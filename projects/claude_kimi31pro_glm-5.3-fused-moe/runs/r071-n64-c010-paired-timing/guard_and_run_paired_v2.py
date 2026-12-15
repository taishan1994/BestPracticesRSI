"""Bind frozen C010/N64 objects, then optionally run one approved local paired fixture.

Without --launch-approved-local this performs CPU-only preparation, including guards and
read-only-directory symlinks for the existing comparison tool. No torch import in preparation.
The timing child uses the pinned direct-SO import adapter after the existing C010 lock guard.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
baseline = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
candidate = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
base_build = project / 'runs/r027-c010-device-groups-lda/build-local'
candidate_build = project / 'runs/r068-n64-local-admission/build-n64-sm120-v1'
layout = run / 'frozen-import-layout-v2'
preparation_path = run / 'preparation-v2.json'
result_path = run / 'paired-result-v1.json'
summary_path = run / 'paired-completion-v1.json'
tool = project / 'benchmarks/tools/compare_moe.py'
stage = run / 'direct_so_compare_stage_v1.py'
uuid = 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
expected_source = {
    'baseline_moe_fused_silu.cu': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
    'baseline_solution.py': '2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2',
    'candidate_moe_fused_silu.cu': '2f5e361ef0ecd989a09ffdc278f0fb2dce15d6d8b25c8d09b59ba293bd1760ba',
    'candidate_solution.py': '747f024c9e68734f2212a7a8f69a3a896cd7b25b85f0304b01841ed777c834ca',
}
expected_object = {
    'baseline': '3446592ec3887c7d7e4abdcacc91a4e850e9d1a7b89572526cf7afe077e0d75f',
    'candidate': '92568dbd567a320e980f91b7ae3d5dde4603ede390a613602724e9cd49b7be8e',
}
expected_so = {
    'baseline': '4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6',
    'candidate': '7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(problem):
    paths = [problem / name for name in (
        'solution.py', 'reference.py', 'check.py', 'benchmark.py', 'problem.yaml', 'shapes.py')]
    for pattern in ('*.cu', '*.cuh', '*.cpp', '*.h'):
        paths.extend(problem.glob(pattern))
    return {path.name: sha(path) for path in sorted(set(paths))}


def guard():
    assert sha(baseline / 'moe_fused_silu.cu') == expected_source['baseline_moe_fused_silu.cu']
    assert sha(baseline / 'solution.py') == expected_source['baseline_solution.py']
    assert sha(candidate / 'moe_fused_silu.cu') == expected_source['candidate_moe_fused_silu.cu']
    assert sha(candidate / 'solution.py') == expected_source['candidate_solution.py']
    assert sha(baseline / 'reference.py') == sha(candidate / 'reference.py') == '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9'
    assert sha(base_build / 'moe_fused_silu.cuda.o') == expected_object['baseline']
    assert sha(candidate_build / 'moe_fused_silu.cuda.o') == expected_object['candidate']
    assert sha(base_build / 'glm52_moe_c010_device_groups_lda.so') == expected_so['baseline']
    assert sha(candidate_build / 'glm52_moe_n64_prototype.so') == expected_so['candidate']
    assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
    assert sha(project / 'runs/r070-n64-memcheck/evidence-manifest-v1.json') == 'da33ab41a5bcf2dfb29e4e08c62dbcf1b2d673cc102d1891e7b50eafb21bd9b8'


def prepare():
    guard()
    assert not preparation_path.exists()
    assert not result_path.exists() and not summary_path.exists()
    assert not layout.exists() and not layout.is_symlink()
    layout.mkdir()
    (layout / 'baseline').symlink_to(base_build, target_is_directory=True)
    (layout / 'candidate').symlink_to(candidate_build, target_is_directory=True)
    assert (layout / 'baseline').is_symlink()
    assert (layout / 'candidate').is_symlink()
    assert (layout / 'baseline').resolve() == base_build.resolve()
    assert (layout / 'candidate').resolve() == candidate_build.resolve()
    command = [sys.executable, str(stage), '--project', str(project),
               '--candidate', str(candidate), '--baseline', str(baseline),
               '--build', str(layout), '--output', str(result_path),
               '--shapes', '4096', '4127', '1', '8192', '512', '1000',
               '--samples', '15', '--warmup', '10', '--rounds', '5', '--seed', '2026']
    record = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'cpu_preparation_complete_not_launched',
        'authorization': 'User explicitly selected 允许本地配对计时（推荐） for local non-official N64/C010 A/B only.',
        'official_benchmark_authorized': False, 'c011_authorized': False,
        'official_benchmark_invoked': False, 'formal_timing_samples': 0,
        'candidate_created': False, 'official_peak_fraction': None,
        'driver_sha256': sha(Path(__file__).resolve()),
        'diagnosis_before_sha256': sha(run / 'diagnosis-before.md'),
        'comparison_tool_sha256': sha(tool),
        'direct_so_stage_sha256': sha(stage),
        'host_preparation_v2_sha256': sha(run / 'host-preparation-v2.md'),
        'fixed_protocol_sha256': sha(project / 'benchmarks/experiment-protocol.md'),
        'host_loader_boundary': 'only import-time torch cpp_extension.load redirects to the exact retained SO; original wrappers and comparison/timing logic are unchanged; no JIT lock is touched or awaited',
        'layout': {'baseline': str((layout / 'baseline').resolve()),
                   'candidate': str((layout / 'candidate').resolve())},
        'source_hashes': {'baseline': source_hashes(baseline), 'candidate': source_hashes(candidate)},
        'object_sha256': expected_object, 'extension_sha256': expected_so,
        'child_command': command,
        'cuda_executed': False, 'gpu_clocks_queried': False,
        'knowledge_refs': [], 'knowledge_uses': [],
    }
    preparation_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': record['status'], 'driver_sha256': record['driver_sha256'],
                      'comparison_tool_sha256': record['comparison_tool_sha256'],
                      'preparation_path': str(preparation_path),
                      'object_identity_guards_passed': True}, indent=2))


def launch():
    assert preparation_path.is_file(), 'prepare CPU layout before launching'
    preparation = json.loads(preparation_path.read_text())
    assert preparation['status'] == 'cpu_preparation_complete_not_launched'
    assert preparation['driver_sha256'] == sha(Path(__file__).resolve())
    assert preparation['diagnosis_before_sha256'] == sha(run / 'diagnosis-before.md')
    assert preparation['comparison_tool_sha256'] == sha(tool)
    assert preparation['direct_so_stage_sha256'] == sha(stage)
    assert preparation['host_preparation_v2_sha256'] == sha(run / 'host-preparation-v2.md')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == uuid
    assert os.environ.get('TORCH_CUDA_ARCH_LIST') == '12.0'
    assert (layout / 'baseline').resolve() == base_build.resolve()
    assert (layout / 'candidate').resolve() == candidate_build.resolve()
    guard()
    command = preparation['child_command']
    assert command[1] == str(stage)
    assert command[command.index('--shapes') + 1:command.index('--samples')] == [
        '4096', '4127', '1', '8192', '512', '1000']
    assert command[command.index('--samples') + 1] == '15'
    assert command[command.index('--warmup') + 1] == '10'
    assert command[command.index('--rounds') + 1] == '5'
    assert command[command.index('--seed') + 1] == '2026'
    assert not result_path.exists(), 'the one bounded result must not be overwritten'
    assert not summary_path.exists()
    print('START_APPROVED_LOCAL_PAIRED_ONLY; no official benchmark or C011', flush=True)
    completed = subprocess.run(command, cwd=project)
    print(f'COMPARISON_CHILD_EXIT: {completed.returncode}', flush=True)
    guard()
    summary = {
        'kind': 'r071_paired_child_finished_pending_independent_analysis',
        'child_exit_code': completed.returncode,
        'finished_at_utc': datetime.now(timezone.utc).isoformat(),
        'driver_sha256': sha(Path(__file__).resolve()),
        'comparison_tool_sha256': sha(tool),
        'direct_so_stage_sha256': sha(stage),
        'direct_so_staging_result_exists': (run / 'direct-so-staging-v1.json').is_file(),
        'host_preparation_v2_sha256': sha(run / 'host-preparation-v2.md'),
        'preparation_sha256': sha(preparation_path),
        'source_object_hashes_verified_after_child': True,
        'official_benchmark_invoked': False, 'candidate_created': False,
        'official_peak_fraction': None,
        'raw_result_path': str(result_path),
        'raw_result_exists': result_path.is_file(),
        'no_pursuit_of_new_rounds_for_better_result': True,
        'formal_timing_samples_before_independent_analysis': None,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    raise SystemExit(completed.returncode)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--launch-approved-local', action='store_true')
args = parser.parse_args()
if args.launch_approved_local:
    launch()
else:
    prepare()
