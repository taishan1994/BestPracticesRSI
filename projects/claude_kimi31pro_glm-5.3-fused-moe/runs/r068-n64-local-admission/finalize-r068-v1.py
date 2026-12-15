"""Finalize post-close raw log hashes and schema-valid dashboard input; no GPU work."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r068-n64-local-admission'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest_path = run / 'evidence-manifest-v1.json'
assert sha(manifest_path) == 'fb0605f86e692eb0468b1d004c67996dbc2ac1bb65a7d7355c2308180b7a5544'
manifest = json.loads(manifest_path.read_text())
current = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)}
           for p in sorted(run.iterdir()) if p.is_file()
           and p.name not in {'evidence-manifest-v1.json', 'dashboard-r068-v1.json', 'dashboard-r068-v2.json'}}
changed = {name for name in manifest['files'] if '/' not in name and manifest['files'][name] != current[name]}
assert changed == {'close-r068-v4.log', 'close-r068-v4.log.launcher.json'}, changed
completed = {name: current[name] for name in sorted(changed)}
launcher = json.loads((run / 'close-r068-v4.log.launcher.json').read_text())
assert launcher['exit_code'] == 0
finalization = run / 'closure-finalization-v1.json'
assert not finalization.exists()
finalization.write_text(json.dumps({
    'kind': 'r068_log_completion_after_manifest', 'created_utc': datetime.now(timezone.utc).isoformat(),
    'supplements_not_rewrites': 'evidence-manifest-v1.json',
    'evidence_manifest_v1_sha256': sha(manifest_path),
    'entries_hashed_while_closure_was_active': completed,
    'unchanged_non_log_entries_verified': True,
    'additional_forwards': 0, 'timing_samples': 0, 'candidate_created': False,
}, indent=2) + '\n')
failed_input = sha(run / 'dashboard-r068-v1.json')
record = json.loads((run / 'dashboard-r068-v1.json').read_text())
assert record['metrics'].keys() == {'peak_fraction', 'local_reference_matched_records', 'actual_n64_forwards', 'tb_token_tile'}
record['metrics'] = {'peak_fraction': None}
assert record['formal_correctness_records'] == 130 and record['candidate_created'] is False
record['evidence'].append(str(finalization.relative_to(root)))
record['closure_manifest_sha256'] = sha(manifest_path)
record['closure_finalization_sha256'] = sha(finalization)
record['dashboard_input_v1_rejected_for_unknown_metric_keys_sha256'] = failed_input
out = run / 'dashboard-r068-v2.json'
assert not out.exists()
assert not (project / ('observability/iterations/' + record['id'] + '.json')).exists()
out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'manifest_sha256': sha(manifest_path), 'closure_finalization_sha256': sha(finalization),
                  'schema_valid_dashboard_input_sha256': sha(out),
                  'failed_dashboard_input_retained_sha256': failed_input}, indent=2))
