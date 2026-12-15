"""Preserve the failed R048 evidence helper and fix only its v3 log-hash field."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
source = run / "generate-evidence-v1.py"
assert not (run / "evidence-manifest-v1.json").exists()
assert json.loads((run / "evidence-generator-v1.log.launcher.json").read_text())["exit_code"] == 1
log = (run / "evidence-generator-v1.log").read_text()
assert 'KeyError: \'unit_log_sha256\'' in log and ', line 88, in <module>' in log
bytes_before = source.read_bytes()
assert not (run / "generate-evidence-attempt-v1.py").exists()
(run / "generate-evidence-attempt-v1.py").write_bytes(bytes_before)
text = bytes_before.decode()
old = '    assert sha(log) == result["unit_log_sha256"] if version != 2 else True\n'
new = ('    expected_log_hash = (sha(log) if version == 2 else\n'
       '                         result["raw_log_sha256"] if version == 3 else\n'
       '                         result["unit_log_sha256"])\n'
       '    assert sha(log) == expected_log_hash\n')
assert text.count(old) == 1
assert text.count('"evidence-generator-v1.log"') == 1
text = text.replace(old, new).replace(
    '"evidence-generator-v1.log"', '"evidence-generator-v2.log"')
text = text.replace(
    '"Finalize actual R048 evidence; never modify a raw measurement or prior run."',
    '"Fix v3 raw log hash field; preserve v1 and use a new R048 producer log."')
target = run / "generate-evidence-v2.py"
audit_path = run / "evidence-generator-audit-v2.json"
assert not target.exists() and not audit_path.exists()
target.write_text(text)
compile(text, str(target), "exec")
audit = {
    "scope": "Ancillary evidence helper repair only; no runtime measurement or kernel source changed",
    "failed_producer": source.name,
    "failed_producer_launcher_exit_code": 1,
    "failure": "unit-v3 uses raw_log_sha256 rather than unit_log_sha256",
    "failed_producer_log_unchanged": True,
    "original_source_snapshot": "generate-evidence-attempt-v1.py",
    "repaired_producer": target.name,
    "manifest_exists_before_repair": False,
    "changes": [
        "Select raw_log_sha256 for unit-v3, retaining unit-v1/v2 checks.",
        "Use evidence-generator-v2.log, preserving failed evidence-generator-v1.log.",
        "No CUDA, driver, unit, profile, tolerance or official configuration changes."
    ],
}
for name, path in (("failed_source", source), ("original_source_snapshot", run / "generate-evidence-attempt-v1.py"),
                   ("repaired_source", target), ("failed_log", run / "evidence-generator-v1.log")):
    audit[name] = {"path": path.name, "bytes": path.stat().st_size,
                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
assert audit["failed_source"] == audit["original_source_snapshot"]
audit_path.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps({"audit": str(audit_path), "new_generator": str(target),
                  "failed_raw_measurements_deleted": False, "candidate_created": False}, indent=2))
