"""Local schema dry-run of the final record; rejected v3 is retained."""
from pathlib import Path
import hashlib
import json
import hashlib
import json
import sys

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
sys.path.insert(0, str(root))
from dashboard.model import validate_record

project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
run = project / 'runs/r068-n64-local-admission'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
record = json.loads((run / 'dashboard-r068-v3.json').read_text())
record['dashboard_input_v3_rejected_for_pending_stage_status_sha256'] = sha(run / 'dashboard-r068-v3.json')
for stage in record['stages']:
    if stage['status'] == 'pending':
        stage['status'] = 'planned'
out = run / 'dashboard-r068-v4.json'
assert not out.exists()
assert not (project / ('observability/iterations/' + record['id'] + '.json')).exists()
validate_record(record, 'iteration', root)
out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
validate_record(json.loads(out.read_text()), 'iteration', root)
print(json.dumps({'schema_validation': 'passed', 'dashboard_input_v4_sha256': sha(out)}, indent=2))
