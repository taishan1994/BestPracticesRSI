"""Account for the parent generator's post-manifest sidecar write and preserve the second helper failure."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old = run / "generate-evidence-v2.py"
assert json.loads((run / "evidence-generator-v2.log.launcher.json").read_text())["exit_code"] == 1
assert not (run / "evidence-manifest-v1.json").exists()
for name in ("generate-evidence-v3.py", "evidence-generator-audit-v3.json", "parent-evidence-revalidation-v1.json"):
    assert not (run / name).exists(), name
text = old.read_text()
start = text.index("for item in parent_files:\n")
end = text.index('exclude = {"evidence-manifest-v1.json"', start)
new_block = '''stable_parent_files = []
post_inventory_finalization = []
for item in parent_files:
    path = root / item["path"]
    if path.is_file() and path.stat().st_size == item["bytes"] and sha(path) == item["sha256"]:
        stable_parent_files.append(item)
        continue
    # The parent's own launcher finished after manifest generation and finalized its sidecar.
    assert item["path"] == str((run.parent / "r048-t1-mma-w1-cross-cta-k-split/evidence-generator-v2.log.launcher.json").relative_to(root))
    assert path.is_file()
    closure = json.loads(path.read_text())
    assert closure["exit_code"] == 0 and closure["environment_overrides"] == {}
    assert Path(closure["command"][-1]).name == "generate-evidence-v2.py"
    assert closure["started_at"] <= parent_manifest["created_at"] <= closure["finished_at"]
    actual = {"bytes": path.stat().st_size, "sha256": sha(path)}
    post_inventory_finalization.append({"path": item["path"], "at_manifest_inventory": {
        "bytes": item["bytes"], "sha256": item["sha256"]}, "current_closed_file": actual,
        "reason": "The launcher sidecar was populated with finish time/exit code after the parent manifest inventory; not a computation or score asset."})
assert len(stable_parent_files) == 143
assert len(post_inventory_finalization) == 1
parent_file_record = {
    "parent_manifest": str(parent_manifest_path.relative_to(root)),
    "parent_manifest_sha256": sha(parent_manifest_path), "file_count": len(parent_files),
    "verified_unchanged": len(stable_parent_files), "changed_or_missing_experiment_files": [],
    "post_manifest_finalization": post_inventory_finalization,
    "parent_cuda_canonical_and_frozen_hashes_still_match_parent_audit": True,
}
(run / "parent-evidence-revalidation-v1.json").write_text(json.dumps(parent_file_record, indent=2) + "\\n")
'''
text = text[:start] + new_block + text[end:]
text = text.replace('"evidence-generator-v2.log", "evidence-generator-v2.log.launcher.json"',
                    '"evidence-generator-v3.log", "evidence-generator-v3.log.launcher.json"')
text = text.replace('"revalidated_files": len(parent_files), "revalidation_failed_files": 0,',
                    '"revalidated_files": len(stable_parent_files), "revalidation_failed_files": 0,\n'
                    '        "post_manifest_finalization_sidecars": post_inventory_finalization,')
text = text.replace('"previous_manifest_revalidated_files": len(parent_files)',
                    '"previous_manifest_revalidated_files": len(stable_parent_files)')
text = text.replace('"previous_files_revalidated": len(parent_files)',
                    '"previous_files_revalidated": len(stable_parent_files)')
new = run / "generate-evidence-v3.py"
new.write_text(text)
compile(text, str(new), "exec")
audit = {
    "failure": "Parent inventory comparison correctly detected a changed launcher sidecar after manifest generation",
    "prior_failed_generator": old.name, "prior_failed_generator_sha256": sha(old),
    "prior_failed_log": "evidence-generator-v2.log", "manifest_written_before_repair": False,
    "repair": "Require 143 stable files and exactly one explained launcher finalization sidecar crossing parent manifest creation; all other mismatches fail",
    "new_generator": new.name, "new_generator_sha256": sha(new),
    "parent_experiment_data_ignored": False, "timing_or_candidate_gate_changed": False,
    "r049_formal_timing_samples": 0, "official_peak_fraction": None,
}
(run / "evidence-generator-audit-v3.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
