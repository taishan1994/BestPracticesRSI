"""Fix only the R048 manifest dictionary traversal; preserve the failed generator and raw log."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old = run / "generate-evidence-v1.py"
log = run / "evidence-generator-v1.log"
assert json.loads((run / "evidence-generator-v1.log.launcher.json").read_text())["exit_code"] == 1
assert "AssertionError: 0" in log.read_text()
assert not (run / "evidence-manifest-v1.json").exists()
for name in ("generate-evidence-v2.py", "evidence-generator-audit-v2.json", "evidence-manifest-v1.json"):
    assert not (run / name).exists(), name
text = old.read_text()
previous = '''inventories = [value for value in parent_manifest.values() if isinstance(value, list) and len(value) == 144
               and all(isinstance(item, dict) and "path" in item and "sha256" in item for item in value)]
assert len(inventories) == 1, len(inventories)
parent_files = inventories[0]
'''
replacement = '''assert isinstance(parent_manifest["files"], dict)
parent_files = [{"path": path, **item} for path, item in parent_manifest["files"].items()]
assert len(parent_files) == 144
'''
assert text.count(previous) == 1
text = text.replace(previous, replacement)
text = text.replace('exclude = {"evidence-manifest-v1.json", "evidence-generator-v1.log", "evidence-generator-v1.log.launcher.json"}',
                    'exclude = {"evidence-manifest-v1.json", "evidence-generator-v2.log", "evidence-generator-v2.log.launcher.json"}')
new = run / "generate-evidence-v2.py"
new.write_text(text)
compile(text, str(new), "exec")
parent = json.loads((run.parent / "r048-t1-mma-w1-cross-cta-k-split/evidence-manifest-v1.json").read_text())
assert len(parent["files"]) == 144
assert all(isinstance(key, str) and isinstance(value, dict) for key, value in parent["files"].items())
audit = {
    "failed_generator": old.name, "failed_generator_sha256": sha(old),
    "raw_log": log.name, "raw_log_sha256": sha(log),
    "failure": "The helper assumed parent_manifest['files'] was a list of path dictionaries; it is a path-to-bytes/hash dict",
    "manifest_was_written_by_failed_generator": False,
    "repair": "Enumerate the actual parent file dictionary; no performance data or gate changed",
    "new_generator": new.name, "new_generator_sha256": sha(new),
    "current_generator_live_log_excluded": "evidence-generator-v2.log",
    "previous_failure_log_retained_in_inventory": True,
    "formal_timing_samples": 0, "official_peak_fraction": None,
}
(run / "evidence-generator-audit-v2.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
