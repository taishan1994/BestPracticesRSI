"""Independently verify R054 measurements and profile, then inventory all evidence."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sqlite3
import statistics


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(name):
    return json.loads((run / name).read_text())


def stats(values):
    assert values and all(isinstance(value, int) for value in values)
    return {"count": len(values), "min_ns": min(values),
            "median_ns": statistics.median(values),
            "mean_ns": statistics.fmean(values), "max_ns": max(values),
            "sum_ns": sum(values)}


audit = load("source-audit-v1.json")
static = load("compile-resource-v1.json")
unit = load("unit-v1-result.json")
probe = load("probe-build-result-v1.json")
raw = load("probe-v1.json")
profile_driver = load("profile-driver-v1.json")
profile_summary = load("profile-summary-v2.json")
profile_rows = load("profile-kernel-rows-v2.json")
name_inspection = json.loads((run / "timeline-names-v1.log").read_text())
incident = load("file-write-incident-v1.json")
assert not (run / "evidence-manifest-v1.json").exists()

# Recompute source identity, the actual production-scope probe object and all
# formal records from the existing raw report; never rerun or replace samples.
for kind in ("cuda", "driver", "unit"):
    canonical = (root if kind == "unit" else project) / audit["canonical"][kind]
    frozen = run / audit["frozen"][kind]
    assert canonical.is_file() and frozen.is_file()
    assert sha(canonical) == sha(frozen) == audit["source_sha256"][kind + "_sha256"]
    assert sha(frozen) == probe["source_hashes"][kind + "_sha256"]
for key, relative in (("probe_object_sha256", probe["probe_object"]),
                      ("probe_shared_object_sha256", probe["probe_shared_object"]),
                      ("probe_sass_sha256", "sass-probe-v1.txt"),
                      ("probe_resource_sha256", "resource-usage-probe-v1.txt"),
                      ("probe_elf_sha256", "elf-probe-v1.txt")):
    assert sha(run / relative) == probe[key], relative
assert probe["actual_sm120_elf"] and probe["timed_object_consistent"]
assert probe["unit_probe_resource_match"] and probe["unit_probe_full_sass_equal"]
assert all(probe["unit_probe_instruction_match"].values())
assert probe["actual_timed_resources"]["w1"]["registers"] == 40
assert probe["actual_timed_resources"]["w2"]["registers"] == 40
assert all(item["stack"] == item["local"] == 0
           for item in probe["actual_timed_resources"].values())
assert len(probe["actual_timed_w1_128bit_loads"]) == 2
assert unit["test_count"] == 1 and not unit["skip"]
assert unit["test_elapsed_seconds"] == 1.104
assert unit["w1_independent_chains_in_compiled_body"] == 1
assert unit["w1_unroll_factor"] == 2

records = raw["correctness_records"]
expected_identities = [(seed, case, implementation)
                       for seed in (42, 123, 456)
                       for case in ("nominal", "small_hidden", "large_hidden")
                       for implementation in ("c010", "gemv")]
assert [(item["seed"], item["case"], item["implementation"])
        for item in records] == expected_identities
assert len(records) == probe["numeric_gate"]["record_count"] == 18
assert all(item["passed"] and item["finite"] and item["bad_elements"] == 0
           for item in records)
assert raw["status"] == "completed" and raw["passed"] is False
assert probe["failure_stage"] == "timing"
assert probe["status"] == "failed_no_production_candidate"
assert len(raw["rounds"]) == 5
valid_rounds = []
formal_sample_count = 0
for index, item in enumerate(raw["rounds"]):
    assert item["round"] == index
    assert item["valid"] == (item["before"] == item["after"])
    assert list(item["measurements"]) == (["c010", "gemv"] if index % 2 == 0
                                          else ["gemv", "c010"])
    for implementation in ("c010", "gemv"):
        measurements = item["measurements"][implementation]
        assert len(measurements["samples"]) == 15
        assert measurements["median_ms"] == statistics.median(measurements["samples"])
        assert measurements["min_ms"] == min(measurements["samples"])
        assert measurements["max_ms"] == max(measurements["samples"])
        formal_sample_count += 15
    if item["valid"]:
        valid_rounds.append(item)
assert formal_sample_count == probe["timing_gate"]["actual_samples"] == 150
assert len(valid_rounds) == probe["timing_gate"]["valid_rounds"] == 4
assert raw["rounds"][2]["before"] == [2272, 12481]
assert raw["rounds"][2]["after"] == [2280, 12481]
assert not raw["rounds"][2]["valid"]
round_medians = {name: [item["measurements"][name]["median_ms"]
                       for item in valid_rounds]
                 for name in ("c010", "gemv")}
medians = {name: statistics.median(values) for name, values in round_medians.items()}
ratio = medians["gemv"] / medians["c010"]
speedup = medians["c010"] / medians["gemv"]
assert medians["c010"] == probe["timing_gate"]["c010_median_ms"]
assert medians["gemv"] == probe["timing_gate"]["gemv_median_ms"]
assert ratio == probe["timing_gate"]["gemv_over_baseline_time_ratio"]
assert speedup == probe["timing_gate"]["baseline_over_gemv_speedup"]
assert not (ratio <= 0.90 and medians["gemv"] <= 0.350)
assert probe["timing_gate"]["timing_complete"]
assert not probe["timing_gate"]["passed"] and not probe["candidate_created"]
assert probe["official_peak_fraction"] is None

for log, code in (("unit-v1.log", 0), ("probe-v1.log", 1),
                  ("verify-probe-v1.log", 1), ("verify-probe-v2.log", 0),
                  ("profile-v1.log", 0), ("profile-tools-v1.log", 0),
                  ("profile-inspect-v1.log", 0),
                  ("extract-timeline-v1.log", 1), ("timeline-names-v1.log", 0),
                  ("extract-timeline-v2.log", 0)):
    assert load(log + ".launcher.json")["exit_code"] == code, log

# Parent closure is independently revalidated rather than inheriting a claim.
parent_run = run.parent / "r053-t1-mma-w1-pair128"
parent_file = parent_run / "evidence-manifest-v1.json"
parent = json.loads(parent_file.read_text())
assert parent["file_count"] == len(parent["files"]) == 28
for relative, item in parent["files"].items():
    path = root / relative
    assert path.is_file(), relative
    assert path.stat().st_size == item["bytes"], relative
    assert sha(path) == item["sha256"], relative

# Directly regenerate the filtered per-call CUDA observations from the raw
# SQLite StringIds, independently of the v2 parser's classified output.
assert profile_driver["status"] == "completed"
assert profile_driver["actual_outputs_finite"]
assert profile_driver["labelled_calls_per_implementation"] == 15
assert profile_driver["formal_timing_samples"] == 0
assert not profile_driver["clock_before_after_equal"]
assert not profile_driver["clock_locking_claimed"]
assert not profile_driver["hardware_counters_measured"]
assert profile_driver["shared_object"] == probe["probe_shared_object"]
assert profile_driver["shared_object_sha256"] == probe["probe_shared_object_sha256"]
assert profile_summary["scope_and_limitations"]["official_score"] is None
assert profile_summary["scope_and_limitations"]["new_formal_timing_samples"] == 0
assert profile_summary["scope_and_limitations"]["protocol_timing_comparison"] is None
assert profile_summary["nvtx_range_count"] == 30
assert profile_rows["join"]["kernel_row_count"] == 330
ordered_labels = [f"r054_profile/{implementation}/{index:02d}"
                  for index in range(15) for implementation in ("c010", "gemv")]
assert profile_summary["all_nvtx_labels"] == ordered_labels
query = r"""
    SELECT n.text AS label, k.start AS start, k.end AS end,
           k.correlationId AS correlation, names.value AS name
    FROM NVTX_EVENTS AS n
    JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r
      ON r.globalTid = n.globalTid AND r.start >= n.start AND r.end <= n.end
    JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k ON k.correlationId = r.correlationId
    JOIN StringIds AS names ON names.id = k.demangledName
    WHERE n.text IS NOT NULL
    ORDER BY n.start, n.rowid, k.start, k.end, k.correlationId
"""
connection = sqlite3.connect((run / "profile-v1.sqlite").resolve().as_uri()
                             + "?mode=ro", uri=True)
try:
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    direct_rows = [dict(row) for row in connection.execute(query)]
finally:
    connection.close()
assert len(direct_rows) == 330
assert {row["label"] for row in direct_rows} == set(ordered_labels)
patterns = (("w1", "mma_kernel<(bool)1>"), ("w2", "mma_kernel<(bool)0>"),
            ("finish", "w1_finish("), ("combine", "combine_one("))
custom = {label: [] for label in ordered_labels if "/gemv/" in label}
for row in direct_rows:
    matches = [kind for kind, pattern in patterns if pattern in row["name"]]
    assert len(matches) <= 1, row
    if matches and "/gemv/" in row["label"]:
        row["kind"] = matches[0]
        custom[row["label"]].append(row)
for label, rows in custom.items():
    assert len(rows) == 4, (label, len(rows))
    assert tuple(row["kind"] for row in rows) == ("w1", "finish", "w2", "combine")
    for row in rows:
        assert row["start"] is not None and row["end"] >= row["start"]
        row["duration_ns"] = row["end"] - row["start"]
for kind in ("w1", "finish", "w2", "combine"):
    direct = [row["duration_ns"] for rows in custom.values() for row in rows
              if row["kind"] == kind]
    parsed = [item["duration_ns"]
              for item in profile_summary["custom_kernel_statistics"][kind]["per_call"]]
    assert direct == parsed, kind
    for key, value in stats(direct).items():
        assert profile_summary["custom_kernel_statistics"][kind]["duration_statistics"][key] == value
# The finite checks remain in the NVTX scope but are never counted as custom GEMMs.
first_gemv = [row for row in name_inspection["rows"]
              if row["label"] == "r054_profile/gemv/00"]
assert name_inspection["count"] == len(first_gemv) == 9
assert [row["short_value"] for row in first_gemv[:4]] == ["mma_kernel", "w1_finish",
                                                              "mma_kernel", "combine_one"]
assert [row["correlation"] for row in first_gemv[:4]] == [
    row["correlation"] for row in custom["r054_profile/gemv/00"]]
assert all(isinstance(row["demangled_id"], int) and row["demangled_value"]
           for row in first_gemv)
assert "does not contain exactly four custom kernels" in (run / "extract-timeline-v1.log").read_text()

per_call_totals = {label: sum(row["duration_ns"] for row in rows)
                   for label, rows in custom.items()}
assert (project / "AGENTS.md").stat().st_size == 559
assert sha(project / "AGENTS.md") == incident["prior_content_sha256"]
assert incident["status"] == "restored_exact_bytes_verified"

exclude = {"evidence-manifest-v1.json", "evidence-generator-v2.log",
           "evidence-generator-v2.log.launcher.json"}
files = {}
for path in sorted(run.rglob("*")):
    if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
        relative = str(path.relative_to(run))
        if relative not in exclude:
            files[str(path.relative_to(root))] = {
                "bytes": path.stat().st_size, "sha256": sha(path)}
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(), "round": 54,
    "id": "round-054-t1-mma-w1-pair128-u2-01",
    "status": "failed_joint_t1_speed_gate_numeric_pass", "passed": False,
    "decision": "R054 pair128 W1 unroll-2 changed W1 code and passed all numeric checks, but the complete T=1 paired timing failed both 0.90 relative and 0.350ms absolute gates. No candidate or official point.",
    "parent": {"run": parent_run.name, "manifest_sha256": sha(parent_file),
               "files_revalidated": len(parent["files"]), "changed_or_missing_files": []},
    "source": audit,
    "source_snapshot_note": "source-audit-v1.json formal_correctness_records=0 and formal_timing_samples=0 are immutable source-preparation snapshots. Final actual counts are recomputed here from probe-v1.json.",
    "static": static, "unit": unit,
    "correctness": {"executed": True, "record_identities": expected_identities,
                    "records": probe["numeric_gate"], "h20a_passed": True,
                    "native54": False, "tolerances_unchanged": True},
    "timing": {**probe["timing_gate"], "h20b_passed": False,
               "recomputed_medians_ms": medians,
               "recomputed_time_ratio": ratio, "recomputed_speedup": speedup,
               "valid_round_medians_ms": round_medians, "records": raw["rounds"],
               "invalid_round_retained": True, "all_samples_retained": True},
    "timed_object": probe,
    "profile": {
        "executed": True, "tool": "Nsight Systems 2026.1.2.63-261237296639v0",
        "nsys_rep_sha256": sha(run / "profile-v1.nsys-rep"),
        "sqlite_sha256": sha(run / "profile-v1.sqlite"),
        "driver": profile_driver, "timeline_extractor_v1": "failed_stringid_name_classification",
        "timeline_extractor_v2": "passed_unchanged_correlation_cardinality_order_and_object_checks",
        "direct_sql_independent_recompute_passed": True,
        "label_count": 30, "associated_gpu_rows": 330, "custom_kernel_count": 60,
        "custom_phase_statistics": {kind: item["duration_statistics"]
                                     for kind, item in profile_summary["custom_kernel_statistics"].items()},
        "sum_of_four_custom_durations_per_call_ns": stats(list(per_call_totals.values())),
        "per_call_sums_ns": per_call_totals,
        "formal_timing_samples": 0, "clock_before_after_equal": False,
        "per_sample_l2_flush_in_profile": False, "nvtx_contains_finite_check": True,
        "not_same_clock_comparison": True, "kernel_time_difference_is_not_host_overhead": True,
        "ncu_counters_executed": False, "hardware_counter_claimed": False,
        "logical_bytes_per_second_is_not_dram_bandwidth": True,
        "api_is_theoretical_not_active_occupancy": True,
        "probe_build_report_kernel_breakdown_claimed": "Immutable pre-profile snapshot; superseded only by this explicitly limited profile section.",
        "rows_sha256": sha(run / "profile-kernel-rows-v2.json"),
        "summary_sha256": sha(run / "profile-summary-v2.json"),
    },
    "host_incidents": {
        "incident_record": incident,
        "agents_current_sha256": sha(project / "AGENTS.md"),
        "agents_restoration_exact": True, "invalid_agents_content_executed": False,
        "verifier_launcher_check_v1_failed": True, "verifier_v2_passed_without_rerun": True,
        "evidence_generator_v1_first_run_failed_host_alias_only": True,
        "evidence_generator_first_failure_log": "generator-run-v1.log",
        "evidence_generator_fix": "Changed correlationId to the direct query's correlation alias; no GPU run, parser output or raw evidence modification.",
        "external_permission_and_path_errors_retained": True,
        "raw_cuda_numeric_or_timing_evidence_deleted": False,
    },
    "candidate_created": False, "score_claimed": False, "official_peak_fraction": None,
    "native54_completed": False, "memcheck_completed": False,
    "nine_audits_completed": False, "official_six_shape_completed": False,
    "new_official_trajectory_point": None,
    "official_trajectory_points": [{"id": "C001", "peak_fraction": 0.0908},
                                    {"id": "C004", "peak_fraction": 0.0939},
                                    {"id": "C008", "peak_fraction": 0.0953},
                                    {"id": "C010", "peak_fraction": 0.0967}],
    "inventory_scope": "All ordinary R054 files at closure, actual objects/SASS/resources, profile raw data, helpers and failed parsers/incident logs. Excludes this manifest, its live log/launcher and bytecode caches. Dashboard record/check/export follow separately.",
    "file_count": len(files), "files": files,
    "knowledge_cards_used": [], "other_models_or_website_optimization_traces_used": False,
}
(run / "evidence-manifest-v1.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"manifest_sha256": sha(run / "evidence-manifest-v1.json"),
                  "bytes": (run / "evidence-manifest-v1.json").stat().st_size,
                  "files": len(files), "parent_files_revalidated": len(parent["files"]),
                  "passed": False, "formal_correctness_records": 18,
                  "formal_timing_samples": formal_sample_count, "valid_rounds": 4,
                  "time_ratio": ratio, "gemv_median_ms": medians["gemv"],
                  "profile_custom_kernels": 60, "profile_formal_samples": 0,
                  "official_peak_fraction": None}, indent=2))
