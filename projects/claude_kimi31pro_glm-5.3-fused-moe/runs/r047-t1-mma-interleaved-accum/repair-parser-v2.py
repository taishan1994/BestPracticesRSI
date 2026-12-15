"""Add the omitted parser persistence in a new file, preserving v1 and raw data."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
source = run / "parse-profile-v1.py"
destination = run / "parse-profile-v2.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


text = source.read_text()
assert "report_path.write_text(" not in text
assert "profile-analysis-v1.json" in text
phase_hash = sha(run / "phase-nsys-v1.json")
probe_hash = sha(run / "probe-v1.json")
sqlite_hash = sha(run / "nsys-phase-v1.sqlite")
text = text.replace("profile-analysis-v1.json", "profile-analysis-v2.json")
text += """report_path.write_text(json.dumps(report, indent=2) + "\\n")
print(json.dumps({key: report[key] for key in (
    "capture_call_count", "captured_kernel_count_by_kind", "kernel_summary",
    "per_call_sum_target_kernel_duration_ns", "per_call_target_kernel_span_ns",
    "clock_before_after_all_equal", "analysis_script_sha256")}, indent=2))
"""
compile(text, str(destination), "exec")
assert not destination.exists(), destination
destination.write_text(text)
audit = {
    "kind": "r047_parser_persistence_repair",
    "previous_parser": source.name,
    "previous_parser_sha256": sha(source),
    "previous_parser_launcher_exit_code": 0,
    "previous_parser_log_bytes": (run / "profile-analysis-v1.log").stat().st_size,
    "previous_parser_output_exists": (run / "profile-analysis-v1.json").exists(),
    "exact_defect": "The generator replaced the parent tail without retaining report_path.write_text or result printing.",
    "new_parser": destination.name,
    "new_parser_sha256": sha(destination),
    "new_output": "profile-analysis-v2.json",
    "raw_phase_sha256": phase_hash,
    "raw_probe_sha256": probe_hash,
    "raw_sqlite_sha256": sqlite_hash,
    "formal_timing_or_numeric_data_modified": False,
    "original_v1_parser_or_log_modified": False,
}
output = run / "parser-source-audit-v2.json"
assert not output.exists(), output
output.write_text(json.dumps(audit, indent=2) + "\n")
assert sha(run / "phase-nsys-v1.json") == phase_hash
assert sha(run / "probe-v1.json") == probe_hash
assert sha(source) == audit["previous_parser_sha256"]
assert not (run / "profile-analysis-v1.json").exists()
print(json.dumps(audit, indent=2))
