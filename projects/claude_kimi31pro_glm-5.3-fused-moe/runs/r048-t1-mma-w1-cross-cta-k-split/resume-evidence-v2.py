"""Check the staged R048 helper bytes, then finalize its audit after the bad path comparison."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
original = run / "generate-evidence-v1.py"
snapshot = run / "generate-evidence-attempt-v1.py"
target = run / "generate-evidence-v2.py"
repair = run / "repair-evidence-v2.py"
audit_path = run / "evidence-generator-audit-v2.json"
assert original.read_bytes() == snapshot.read_bytes()
assert target.is_file() and repair.is_file()
compile(target.read_text(), str(target), "exec")
assert not audit_path.exists()
assert not (run / "evidence-manifest-v1.json").exists()
assert not (run / "evidence-generator-v2.log").exists()
for name in ("evidence-generator-v1.log", "evidence-repair-v2.log"):
    assert json.loads((run / f"{name}.launcher.json").read_text())["exit_code"] == 1
repair_log = (run / "evidence-repair-v2.log").read_text()
assert ', line 53, in <module>' in repair_log
assert 'assert audit["failed_source"] == audit["original_source_snapshot"]' in repair_log
text = original.read_text()
old = '    assert sha(log) == result["unit_log_sha256"] if version != 2 else True\n'
new = ('    expected_log_hash = (sha(log) if version == 2 else\n'
       '                         result["raw_log_sha256"] if version == 3 else\n'
       '                         result["unit_log_sha256"])\n'
       '    assert sha(log) == expected_log_hash\n')
expected = text.replace(old, new).replace(
    '"evidence-generator-v1.log"', '"evidence-generator-v2.log"').replace(
    '"Finalize actual R048 evidence; never modify a raw measurement or prior run."',
    '"Fix v3 raw log hash field; preserve v1 and use a new R048 producer log."')
assert target.read_text() == expected
assert 'result["raw_log_sha256"] if version == 3' in expected
assert '"evidence-generator-v2.log"' in expected
assert sha(original) == sha(snapshot)
audit = {
    "scope": "Ancillary evidence helper repair only; no measurement, kernel source, tolerance or official config changed",
    "failed_producer": original.name,
    "failure": "unit-v3 key is raw_log_sha256 rather than unit_log_sha256",
    "repair_helper_first_stop": "Entries contained unequal path fields; comparing sha256 and bytes separately passes",
    "repair_helper_executed_again": False,
    "failed_producer_log_unchanged": True,
    "failed_raw_measurements_deleted": False,
    "manifest_exists_before_repair": False,
    "files": {},
}
for name in (
        "generate-evidence-v1.py", "generate-evidence-attempt-v1.py",
        "generate-evidence-v2.py", "repair-evidence-v2.py",
        "evidence-generator-v1.log", "evidence-generator-v1.log.launcher.json",
        "evidence-repair-v2.log", "evidence-repair-v2.log.launcher.json"):
    path = run / name
    audit["files"][name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
assert audit["files"]["generate-evidence-v1.py"]["sha256"] == audit["files"]["generate-evidence-attempt-v1.py"]["sha256"]
assert audit["files"]["generate-evidence-v1.py"]["bytes"] == audit["files"]["generate-evidence-attempt-v1.py"]["bytes"]
audit_path.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps({"audit": str(audit_path), "new_generator": str(target),
                  "target_syntax": "OK", "expected_target_exactly_matches": True,
                  "original_generator_unchanged": True, "candidate_created": False}, indent=2))
