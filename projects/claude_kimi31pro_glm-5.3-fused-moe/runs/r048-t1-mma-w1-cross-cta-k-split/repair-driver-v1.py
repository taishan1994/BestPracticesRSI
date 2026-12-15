"""Fix the pre-probe H20 median lookup without changing the CUDA or thresholds."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old_audit = json.loads((run / "source-audit-v5.json").read_text())
driver = tools / "t1_packed_mma_w1_split_probe.py"
cuda = tools / "t1_packed_mma_w1_split_probe.cu"
unit = root / "tests/test_t1_mma_w1_split_probe.py"
assert sha(driver) == old_audit["driver_sha256"] == sha(run / "driver-source-v2.py")
assert sha(cuda) == old_audit["cuda_sha256"] == sha(run / "cuda-source-v3.cu")
assert sha(unit) == old_audit["unit_sha256"] == sha(run / "unit-source-v4.py")
assert not (run / "probe-v1.json").exists()
assert not (run / "probe-v1.log").exists()
assert not (run / "unit-v4-result.json").stat().st_size == 0
for name in ("driver-prep-probe-v1.py", "driver-source-v3.py", "source-audit-v6.json"):
    assert not (run / name).exists(), name
text = driver.read_text()
old = 'and report_median_ms <= 0.35)'
new = 'and report["timing"]["gemv_median_ms"] <= 0.35)'
assert text.count(old) == 1
assert text.count('report["timing"]["gemv_over_baseline_time_ratio"] <= 0.90') == 1
assert text.count('args.rounds != 5') == 1
assert text.count('for _ in range(10):') == 1
assert text.count('for _ in range(15):') == 1
assert text.count('128 * 1024 * 1024') == 1
assert 'if not all(item["passed"] and item["finite"]' in text
updated = text.replace(old, new, 1)
assert text[:text.index(old)] == updated[:updated.index(new)]
(run / "driver-prep-probe-v1.py").write_text(text)
(run / "driver-source-v3.py").write_text(updated)
driver.write_text(updated)
assert sha(driver) == sha(run / "driver-source-v3.py")
compile(driver.read_text(), str(driver), "exec")
audit = dict(old_audit)
audit.update({
    "version": 6, "supersedes": "source-audit-v5.json",
    "source_audit_v5_sha256": sha(run / "source-audit-v5.json"),
    "driver_revision": 3, "driver_sha256": sha(driver),
    "driver_frozen": "driver-source-v3.py",
    "unit_context_driver_sha256": old_audit["driver_sha256"],
    "driver_pre_probe_median_lookup_repaired": True,
    "driver_main_gate_not_executed_by_engineering_unit": True,
    "unit_change_or_recompilation_required_for_this_driver_fix": False,
    "unit_extension_api_pack_variant_and_cuda_unchanged": True,
    "ratio_threshold": 0.90, "median_threshold_ms": 0.350,
    "tolerance_or_reference_changed": False,
    "h20a_or_h20b_passed": None,
    "official_timing_samples": 0,
    "official_score_claimed": False, "candidate_created": False,
})
(run / "source-audit-v6.json").write_text(json.dumps(audit, indent=2) + "\n")
result = json.loads((run / "unit-v4-result.json").read_text())
assert result["source_audit_version"] == 5
assert result["sources"][1]["sha256"] == old_audit["driver_sha256"]
after = driver.read_text()
for token in ("VARIANTS", "def prepare_probe_packed_weights", "def extension", "def timed", "def stats", "def error_metrics"):
    before_start = text.index(token)
    before_end = updated.index(token)
    assert text[before_start:before_start + len(token)] == after[before_end:before_end + len(token)]
print(json.dumps({"old_driver_sha256": old_audit["unit_context_driver_sha256"],
                  "new_driver_sha256": audit["driver_sha256"],
                  "cuda_unchanged": True, "unit_and_tolerance_unchanged": True,
                  "only_pre_probe_median_lookup_repaired": True,
                  "ratio_threshold": 0.90, "median_threshold_ms": 0.350,
                  "probe_launched": False, "official_peak_fraction": None}, indent=2))
