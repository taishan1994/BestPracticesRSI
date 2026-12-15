"""Register the R058 failure, validate Dashboard, and prove official trajectory unchanged."""
from pathlib import Path
import hashlib
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
runner = project / 'benchmarks/tools/run_logged.py'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def logged(name, args):
    status = subprocess.run(['python', str(runner), '--log', str(run / name), '--', *args],
                            cwd=root, check=False).returncode
    sidecar = json.loads((run / (name + '.launcher.json')).read_text())
    assert status == sidecar['exit_code']
    return status


manifest = json.loads((run / 'evidence-manifest-v1.json').read_text())
record_id = manifest['id']
assert record_id == 'round-058-t1-mma-cooperative-w2-grid-lifetime-01'
assert not manifest['passed'] and manifest['correctness']['h20a_passed']
assert manifest['correctness']['complete_records'] == 18
assert manifest['timing']['actual_samples'] == 150
assert manifest['timing']['actual_valid_rounds'] == 4
assert manifest['status'] == 'failed_t1_no_production_candidate'
assert not manifest['candidate_created'] and manifest['official_peak_fraction'] is None
assert not (run / 'registration-input-v1.json').exists()
assert logged('registration-prepare-v1.log',
              ['python', str(run / 'prepare-registration-v1.py')]) == 0
registration = json.loads((run / 'registration-input-v1.json').read_text())
assert registration['knowledge_uses'] == []
iteration = project / 'observability/iterations' / (record_id + '.json')
trajectory = project / 'observability/trajectory.json'
artifact = root / 'dashboard/artifacts/dashboard.html'
assert not iteration.exists() and not (run / 'dashboard-validation-v1.json').exists()
assert all((root / path).is_file() for path in registration['evidence'])
iteration_ids_before = {path.name for path in (project / 'observability/iterations').glob('*.json')}
assert sha(trajectory) == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
assert logged('dashboard-record-v1.log', [
    'python', '-m', 'dashboard', 'record', 'iteration', '--input',
    str(run / 'registration-input-v1.json')]) == 0
record = json.loads(iteration.read_text())
for key in ('id', 'project', 'round', 'status', 'comparison_key', 'metrics', 'evidence', 'knowledge_uses'):
    assert record[key] == registration[key], key
assert record['status'] == 'failed' and record['metrics']['peak_fraction'] is None
assert record['formal_correctness_records'] == 18
assert record['formal_timing_samples'] == 150 and record['profile_formal_timing_samples'] == 0
iteration_ids_after = {path.name for path in (project / 'observability/iterations').glob('*.json')}
assert iteration_ids_after - iteration_ids_before == {iteration.name}
before = {'iteration_sha256': sha(iteration), 'trajectory_sha256': sha(trajectory),
          'artifact_sha256': sha(artifact), 'artifact_bytes': artifact.stat().st_size}
assert record_id not in trajectory.read_text()
check_exit = logged('dashboard-check-v1.log', ['python', '-m', 'dashboard', 'check'])
check = json.loads((run / 'dashboard-check-v1.log').read_text())
own_warnings = [warning for warning in check['warnings'] if record_id in warning]
assert not own_warnings, own_warnings
export_exit = logged('dashboard-export-v1.log', [
    'python', '-m', 'dashboard', 'export', '--output', str(artifact)])
assert export_exit == 0
assert sha(iteration) == before['iteration_sha256']
assert sha(trajectory) == before['trajectory_sha256']
assert record_id in artifact.read_text() and record_id not in trajectory.read_text()
official_ids = ['round-000-c001-official-baseline-01', 'round-010-c004-official-measured-01',
                'round-024-c008-official-measured-01', 'round-027-c010-device-groups-01']
official_values = [0.0908, 0.0939, 0.0953, 0.0967]
trajectory_data = json.loads(trajectory.read_text())
assert len(trajectory_data['tracks']) == 1
points = trajectory_data['tracks'][0]['points']
assert [item['id'] for item in points] == official_ids
assert [item['label'] for item in points] == [f'C001 · 0.0908', 'C004 · 0.0939',
                                                  'C008 · 0.0953', 'C010 · 0.0967']
assert all(item in trajectory.read_text() for item in official_ids)
result = {
    'round': 58, 'record_id': record_id, 'iteration': str(iteration.relative_to(root)),
    'iteration_sha256': sha(iteration), 'trajectory_sha256': sha(trajectory), 'before': before,
    'artifact': str(artifact.relative_to(root)), 'artifact_bytes_after': artifact.stat().st_size,
    'artifact_sha256_after': sha(artifact), 'record_id_in_artifact_after': True,
    'record_exit_code': 0, 'check_exit_code': check_exit, 'export_exit_code': export_exit,
    'iteration_count_before': len(iteration_ids_before),
    'iteration_count_after': len(iteration_ids_after), 'iteration_count_added': 1,
    'check_summary': {key: check[key] for key in ('projects', 'iterations', 'knowledge', 'changes')},
    'raw_warnings': check['warnings'], 'warnings_for_r058': own_warnings,
    'other_project_or_core_warnings_modified': False,
    'official_trajectory_ids': official_ids, 'official_trajectory_values': official_values,
    'official_trajectory_point_added': False,
    'peak_fraction': None, 'formal_correctness_records': 18, 'formal_timing_samples': 150,
    'profile_formal_timing_samples': 0, 'knowledge_uses': [],
    'evidence_manifest_sha256': sha(run / 'evidence-manifest-v1.json'),
    'parent_files_revalidated': manifest['parent']['files_revalidated'],
    'graphical_click_test_performed': False, 'browser_service_verified': False,
    'verification_scope': 'Actual one-record insertion, check/export, warning ownership, trajectory SHA and offline HTML; no browser/live-service/graphical click-through.',
}
(run / 'dashboard-validation-v1.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'record_id': record_id, 'status': 'failed', 'peak_fraction': None,
                  'check_exit_code': check_exit, 'export_exit_code': export_exit,
                  'check_summary': result['check_summary'], 'warning_count': len(check['warnings']),
                  'r058_warning_count': len(own_warnings),
                  'iteration_count_before': len(iteration_ids_before),
                  'iteration_count_after': len(iteration_ids_after), 'iteration_count_added': 1,
                  'artifact_contains_record': True, 'official_trajectory_point_added': False,
                  'formal_correctness_records': 18, 'formal_timing_samples': 150},
                 ensure_ascii=False, indent=2))
