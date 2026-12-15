"""Verify the complete R050 probe, raw samples, clock boundaries and actual timed object."""
from pathlib import Path
import collections
import hashlib
import json
import statistics
import subprocess


run = Path(__file__).resolve().parent
root = run.parents[2]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
raw = json.loads((run / "probe-v1.json").read_text())
audit = json.loads((run / "source-audit-v1.json").read_text())
unit = json.loads((run / "unit-v2-result.json").read_text())
static = json.loads((run / "compile-resource-v1.json").read_text())
launcher = json.loads((run / "probe-v1.log.launcher.json").read_text())
assert raw["variant"] == "mma8w1kcompact"
assert raw["source_sha256"] == audit["driver_sha256"]
assert raw["cuda_sha256"] == audit["cuda_sha256"] == static["source_sha256"]["cuda_sha256"]
assert launcher["exit_code"] == 1
assert launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
records = raw["correctness_records"]
assert len(records) == 18
assert collections.Counter(item["implementation"] for item in records) == {"c010": 9, "gemv": 9}
assert set((item["seed"], item["case"]) for item in records) == {
    (seed, case) for seed in (42, 123, 456) for case in ("nominal", "small_hidden", "large_hidden")}
assert all(item["passed"] and item["finite"] and item["bad_elements"] == 0 for item in records)
assert raw["timing"]["H16_numeric_passed"] is True
assert len(raw["rounds"]) == 5
for index, item in enumerate(raw["rounds"]):
    assert item["round"] == index
    assert set(item["measurements"]) == {"c010", "gemv"}
    order_population = None
    for implementation, measurement in item["measurements"].items():
        assert len(measurement["samples"]) == 15
        assert measurement["median_ms"] == statistics.median(measurement["samples"])
        assert measurement["min_ms"] == min(measurement["samples"])
        assert measurement["max_ms"] == max(measurement["samples"])
    assert item["valid"] == (item["before"] == item["after"] and item["before"] is not None)
    assert item["before"][1] == item["after"][1] == 12481
    if not item["valid"]:
        assert item["before"] != item["after"]
valid = [item for item in raw["rounds"] if item["valid"]]
assert len(valid) == 4
assert [item["round"] for item in raw["rounds"] if not item["valid"]] == [3]
assert sum(len(m["samples"]) for r in raw["rounds"] for m in r["measurements"].values()) == 150
timing = raw["timing"]
expected_c010 = statistics.median(item["measurements"]["c010"]["median_ms"] for item in valid)
expected_candidate = statistics.median(item["measurements"]["gemv"]["median_ms"] for item in valid)
assert timing["c010_median_ms"] == expected_c010
assert timing["gemv_median_ms"] == expected_candidate
assert timing["gemv_over_baseline_time_ratio"] == expected_candidate / expected_c010
assert timing["valid_rounds"] == 4 and timing["paired_rounds"] == 5
assert timing["gemv_over_baseline_time_ratio"] > 0.90
assert timing["gemv_median_ms"] > 0.350
assert timing["H16_speed_passed"] is False and raw["passed"] is False

obj = run / "build-probe-v1/t1_packed_mma_w1_compact_partial_probe.cuda.o"
so = run / "build-probe-v1/t1_bf16_mma_w1_compact_v1.so"
cuobjdump = "/usr/local/cuda-13.2/bin/cuobjdump"
sass = subprocess.run([cuobjdump, "--dump-sass", str(so)], check=True, text=True, capture_output=True).stdout
resource = subprocess.run([cuobjdump, "--dump-resource-usage", str(obj)], check=True, text=True, capture_output=True).stdout
for name, content in (("sass-probe-v1.txt", sass), ("resource-usage-probe-v1.txt", resource)):
    assert not (run / name).exists(), name
    (run / name).write_text(content)
unit_sass = (run / unit["sass"]).read_text()
full_sass_equal = sass == unit_sass
assert full_sass_equal
clock_groups = {}
for item in raw["rounds"]:
    key = tuple(item["before"] + item["after"])
    group = clock_groups.setdefault(str(key), {"rounds": [], "valid": item["valid"],
                                               "c010_round_medians_ms": [], "gemv_round_medians_ms": []})
    assert group["valid"] == item["valid"]
    group["rounds"].append(item["round"])
    for name in ("c010", "gemv"):
        group[name + "_round_medians_ms"].append(item["measurements"][name]["median_ms"])
for group in clock_groups.values():
    group["round_count"] = len(group["rounds"])
    for name in ("c010", "gemv"):
        values = group[name + "_round_medians_ms"]
        group[name + "_median_of_round_medians_ms"] = statistics.median(values)
group_at_2272 = [group for group in clock_groups.values() if group["rounds"] == [4]][0]
assert group_at_2272["valid"] and group_at_2272["round_count"] == 1
previous_r048 = json.loads((run.parent / "r048-t1-mma-w1-cross-cta-k-split/probe-v1.json").read_text())
assert all(tuple(item["before"]) == (2272, 12481) and item["valid"] for item in previous_r048["rounds"])
comparison_at_2272 = {
    "scope": "Only the one R050 valid round at the R048 common frequency; diagnostic, not a repeated same-clock promotion result",
    "r050_round": 4, "r048_rounds": [0, 1, 2, 3, 4],
    "r050_c010_median_ms": group_at_2272["c010_median_of_round_medians_ms"],
    "r050_gemv_median_ms": group_at_2272["gemv_median_of_round_medians_ms"],
    "r048_c010_median_ms": previous_r048["timing"]["c010_median_ms"],
    "r048_gemv_median_ms": previous_r048["timing"]["gemv_median_ms"],
    "no_r050_variant_round_selected_or_discarded": True,
    "not_used_for_gate_or_score": True,
}
result = {
    "status": "numeric_pass_h20b_failed_no_candidate",
    "unit_gate": {"test_count": 1, "skip": False, "log_sha256": unit["unit_log_sha256"]},
    "numeric_gate": {"record_count": 18, "passed": True, "all_finite": True, "all_bad_elements_zero": True},
    "timing_gate": {**timing, "passed": False,
                    "relative_threshold": 0.90, "absolute_threshold_ms": 0.350,
                    "raw_combined_valid_round_median_not_cross_clock_improvement_claim": True},
    "rounds": raw["rounds"], "clock_groups": clock_groups,
    "comparison_at_2272": comparison_at_2272,
    "invalid_round_retained": True, "all_raw_samples_retained": True,
    "no_best_sample_selection": True, "no_frequency_window_stitching_for_gain": True,
    "sources": audit["canonical"], "source_sha256": audit["cuda_sha256"],
    "probe_log_sha256": sha(run / "probe-v1.log"), "launcher_sha256": sha(run / "probe-v1.log.launcher.json"),
    "probe_object": str(obj.relative_to(run)), "probe_object_bytes": obj.stat().st_size, "probe_object_sha256": sha(obj),
    "probe_shared_object": str(so.relative_to(run)), "probe_shared_object_bytes": so.stat().st_size,
    "probe_shared_object_sha256": sha(so), "probe_sass_sha256": sha(run / "sass-probe-v1.txt"),
    "unit_sass_sha256": unit["sass_sha256"], "unit_probe_full_sass_equal": full_sass_equal,
    "candidate_created": False, "native54_completed": False, "memcheck_completed": False,
    "nine_audits_completed": False, "official_six_shape_completed": False, "official_peak_fraction": None,
}
(run / "probe-build-result-v1.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"status": result["status"], "numeric_records": 18, "all_numeric_passed": True,
                  "timing_samples": 150, "valid_rounds": 4, "invalid_rounds": [3],
                  "c010_median_ms": expected_c010, "gemv_median_ms": expected_candidate,
                  "time_ratio": timing["gemv_over_baseline_time_ratio"],
                  "clock_groups": {key: value["round_count"] for key, value in clock_groups.items()},
                  "unit_probe_full_sass_equal": full_sass_equal,
                  "object_sha256": sha(obj), "shared_object_sha256": sha(so),
                  "official_peak_fraction": None}, indent=2))
