"""Record the correctly UUID-masked R050 unit; preserve the first mask-typo attempt without calling it a valid unit gate."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
uuid = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
audit = static_resource = None
audit = json.loads((run / "source-audit-v1.json").read_text())
static = json.loads((run / "compile-resource-v1.json").read_text())
assert static["passed"] is True and all(static["gates"].values())
for kind, key in (("cuda", "cuda_sha256"), ("driver", "driver_sha256"), ("unit", "unit_sha256")):
    frozen = run / audit[kind + "_frozen"]
    canonical = root / audit["canonical"][kind]
    assert sha(frozen) == sha(canonical) == audit[key]
launcher = json.loads((run / "unit-v2.log.launcher.json").read_text())
log = (run / "unit-v2.log").read_text()
assert launcher["exit_code"] == 0 and launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == uuid
assert launcher["environment_overrides"]["R050_TEST_BUILD_DIR"] == str(run / "build-unit-v1")
match = re.search(r"\nRan 1 test in ([0-9.]+)s\n\nOK\n", log)
assert match and "skipped=" not in log and "\ns\n" not in log
invalid_launcher = json.loads((run / "unit-v1.log.launcher.json").read_text())
assert invalid_launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] != uuid
assert "OK\n" in (run / "unit-v1.log").read_text()
for name in ("unit-v2-result.json", "probe-v1.json", "probe-v1.log", "build-probe-v1", "build-c010-v1"):
    assert not (run / name).exists(), name
object_path = run / static["build"]["object"]
object_hash = None
shared_path = run / static["build"]["shared_object"]
assert static["build"]["object_bytes"] == object_path.stat().st_size
assert static["build"]["object_sha256"] == sha(object_path)
assert static["build"]["shared_object_bytes"] == shared_path.stat().st_size
assert static["build"]["shared_object_sha256"] == sha(shared_path)
assert static["resources_api"]["w1"]["local_bytes"] == 0
assert static["resources_api"]["w1"]["theoretical_max_active_blocks_per_sm"] == 6
assert static["w1_loop_chain"]["all_unrolled_hmma_instructions_covered"] is True
result = {
    "status": "unit_passed_only_not_h20a_or_official_score",
    "round": 50, "test_count": 1, "skip": False, "exit_code": 0,
    "seconds": float(match.group(1)), "required_uuid": uuid,
    "unit_log": "unit-v2.log", "unit_log_sha256": sha(run / "unit-v2.log"),
    "launcher": "unit-v2.log.launcher.json", "launcher_sha256": sha(run / "unit-v2.log.launcher.json"),
    "static_resource_report": "compile-resource-v1.json", "static_resource_report_sha256": sha(run / "compile-resource-v1.json"),
    "static_analysis_script": "inspect-build-v1.py", "static_analysis_script_sha256": sha(run / "inspect-build-v1.py"),
    "object": static["build"]["object"], "object_bytes": static["build"]["object_bytes"],
    "object_sha256": static["build"]["object_sha256"], "shared_object": static["build"]["shared_object"],
    "shared_object_bytes": static["build"]["shared_object_bytes"], "shared_object_sha256": static["build"]["shared_object_sha256"],
    "sass": static["build"]["sass"], "sass_sha256": static["build"]["sass_sha256"],
    "resource_usage": static["build"]["resource"], "resource_usage_sha256": static["build"]["resource_sha256"],
    "resources": static["cuobjdump_resource_usage"], "cuda_api_resources": static["resources_api"],
    "w1_independent_chains_in_compiled_body": 1, "loop_chain": static["w1_loop_chain"],
    "w2_instruction_body_unchanged": True, "partial_address_equivalence": audit["address_equality"],
    "dynamic_routes_repeated_ids_input_recompute_independent_output_pack_identity_and_partials_checked": True,
    "first_attempt": {
        "status": "invalid_launcher_not_counted_as_validated_unit_or_numeric_failure",
        "raw_log": "unit-v1.log", "raw_log_sha256": sha(run / "unit-v1.log"),
        "raw_launcher_sha256": sha(run / "unit-v1.log.launcher.json"),
        "recorded_mask": invalid_launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"],
        "expected_mask": uuid, "raw_unittest_reported_ok": True,
        "used_for_promotion": False, "corrected_repetition": "unit-v2.log",
    },
    "engineering_tolerance_not_official": 0.002,
    "formal_correctness_records": 0, "formal_timing_samples": 0,
    "h20a_passed": None, "h20b_passed": None, "candidate_created": False, "official_peak_fraction": None,
}
(run / "unit-v2-result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"status": result["status"], "test_count": 1, "skip": False, "seconds": result["seconds"],
                  "required_uuid": uuid, "object_sha256": result["object_sha256"],
                  "w1_resources": result["cuda_api_resources"]["w1"],
                  "first_mask_typo_used_for_promotion": False,
                  "formal_timing_samples": 0, "official_peak_fraction": None}, indent=2))
