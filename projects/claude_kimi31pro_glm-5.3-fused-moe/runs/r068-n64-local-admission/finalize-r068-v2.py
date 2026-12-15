"""Preserve rejected dashboard v2 and supply supported status; do not alter CUDA evidence."""
from pathlib import Path
import hashlib
import json

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r068-n64-local-admission'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
record = json.loads((run / 'dashboard-r068-v2.json').read_text())
record['dashboard_input_v2_rejected_for_unsupported_stage_status_sha256'] = sha(run / 'dashboard-r068-v2.json')
for stage in record['stages']:
    if stage['status'] == 'not_admitted':
        stage['status'] = 'skipped'
assert all(set(stage) == {'name', 'status'} for stage in record['stages'])
assert all(stage['status'] in {'completed', 'failed', 'pending', 'skipped', 'running', 'inconclusive'}
           for stage in record['stages'])
assert record['metrics'].keys() == {'peak_fraction'}
assert record['formal_timing_samples'] == 0 and record['candidate_created'] is False
assert not (project / ('observability/iterations/' + record['id'] + '.json')).exists()
out = run / 'dashboard-r068-v3.json'
assert not out.exists()
out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'dashboard_input_v3_sha256': sha(out), 'metrics': record['metrics'],
                  'timing_samples': 0, 'candidate_created': False}, indent=2))
