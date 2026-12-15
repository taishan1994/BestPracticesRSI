"""Close R046 with presence-checked, hash-linked evidence; not a new measurement."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


root = Path(__file__).resolve().parents[4]
run = Path(__file__).resolve().parent
manifest_path = run / "evidence-manifest-v1.json"
assert not manifest_path.exists()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


raw = json.loads((run / "probe-v1.json").read_text())
profile = json.loads((run / "profile-analysis-v1.json").read_text())
assert raw["variant"] == "mma8" and raw["kind"] == "t1_bf16_mma_fragment_probe"
assert raw["passed"] is False and not raw["timing"]["H16_speed_passed"]
assert raw["timing"]["H16_numeric_passed"]
assert raw["cuda_sha256"] == "28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311"
assert raw["source_sha256"] == "99df30d3575345c3eb71aafa26d0fe6cf8172332f6bebd0fb93cc39c647bc994"
assert sha(run / "probe-v1.json") == "7e5b921010097316ed29552af4b998b7fae28dc336a89acf47702aee3da32340"
assert sha(run / "probe-v1.log") == "f3b3780334617a806c864a1721a34adcec17204352cdb1ea8c8d213ea7f1141a"

# The hand-invented `t-probe-v1.cu` lookup was invalid, and the v2 .so suffix
# was also wrong. The canonical original snapshot has a different, complete
# filename: presence-check it rather than overwriting it with a reconstruction.
canonical = root / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/t1_packed_mma_probe.cu"
snapshot = run / "t1_packed_mma_probe-probe-v1.cu"
assert sha(canonical) == raw["cuda_sha256"]
assert snapshot.is_file() and not snapshot.is_symlink()
assert sha(snapshot) == raw["cuda_sha256"]
note = run / "source-snapshot-path-audit-v1.md"
assert not note.exists()
note.write_text(
    "# R046 source snapshot path audit\n\n"
    "The first manifest attempt checked an invalid short path `t-probe-v1.cu`: "
    "`exists=False`, `lexists=False`, `is_symlink=False` at that lookup. The "
    "actual preserved snapshot is the differently named "
    "`t1_packed_mma_probe-probe-v1.cu`. Its rechecked SHA256 is "
    "`28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311`, "
    "matching both the canonical source and `probe-v1.json.cuda_sha256`.\n\n"
    "The manifest stops before replacing this source; no source is reconstructed, "
    "removed or overwritten. The presumed `build-unit-v2/t1_bf16_mma_fragment_v3.so` "
    "name was likewise incorrect: the actual file is `t1_bf16_mma_fragment_v2.so`, "
    "whose hash is checked against `unit-v2-result.json`. The failed manifest "
    "presence checks and launcher logs are retained. The manifest is generated "
    "only from subsequently presence-checked real files; no result is changed.\n"
)
assert json.loads((run / "probe-v1.log.launcher.json").read_text())["exit_code"] == 1
assert json.loads((run / "unit-v3.log.launcher.json").read_text())["exit_code"] == 0
assert json.loads((run / "unit-v1.log.launcher.json").read_text())["exit_code"] is None
assert (run / "unit-v1.log").stat().st_size == 0
assert not any(p.suffix in (".o", ".so") for p in
               (run / "build-unit-v1").rglob("*") if p.is_file())
unit_v2 = json.loads((run / "unit-v2-result.json").read_text())
assert unit_v2["status"] == "failed_test_before_any_mma_kernel_launch"
assert not unit_v2["mma_forward_called"] and unit_v2["timing_samples"] == 0

records = raw["correctness_records"]
assert len(records) == 18 and all(item["passed"] and item["finite"] for item in records)
mma = [item for item in records if item["implementation"] == "gemv"]
assert len(mma) == 9 and all(item["bad_elements"] == 0 for item in mma)
assert len(raw["rounds"]) == 5
assert all(item["valid"] and item["before"] == item["after"] == [2422, 12481]
           for item in raw["rounds"])
sample_count = sum(len(item["measurements"][implementation]["samples"])
                   for item in raw["rounds"] for implementation in ("c010", "gemv"))
assert sample_count == 150
assert raw["timing"]["gemv_over_baseline_time_ratio"] <= 0.90
assert raw["timing"]["gemv_median_ms"] > 0.350
assert profile["capture_call_count"] == 10
assert profile["captured_kernel_count_by_kind"] == {
    "l2_flush": 10, "w1_mma": 10, "w2_mma": 10, "combine": 10}

names = [
    "diagnosis-before.md", "fragment-coordinate-correction-v1.md",
    "revision-note-v1.md", "shape-contract-revision-v2.md", "diagnosis-after.md",
    "profile-plan.md", "vendor-abi-evidence-v1.json", "profiling-tool-help-v1.txt",
    "ncu-query-v1.log", "ncu-query-v1.log.launcher.json", "launch-nsys-v1.py",
    "parse-profile-v1.py", "profile-analysis-v1.log", "profile-analysis-v1.json",
    "profile-analysis-v1.log.launcher.json", "nsys-v1.log", "nsys-v1.log.launcher.json",
    "phase-nsys-v1.json", "nsys-phase-v1.nsys-rep", "nsys-phase-v1.sqlite",
    "probe-v1.log", "probe-v1.log.launcher.json", "probe-v1.json", "launch-probe-v1.py",
    "t1_packed_mma_probe-probe-v1.cu", "t1_packed_gemv_probe-probe-v1.py",
    "resource-usage-probe-v1.txt", "mma-instruction-shape-contract-v2.txt",
    "sass-main-v1.txt", "w1-k-loop-sass-v1.txt", "source-snapshot-path-audit-v1.md",
    "unit-v1.log", "unit-v1.log.launcher.json", "unit-v1-stop.json",
    "t1_packed_mma_probe-tile-address-draft-v2.cu", "unit-v2.log",
    "unit-v2.log.launcher.json", "unit-v2-result.json",
    "t1_packed_mma_probe-shape-contract-v2.cu", "t1_packed_gemv_probe-shape-contract-v2.py",
    "test_t1_mma_fragment_probe-v2.py", "resource-usage-shape-contract-v2.txt",
    "unit-v3.log", "unit-v3.log.launcher.json", "unit-v3-result.json",
    "test_t1_mma_fragment_probe-unit-v3.py", "t1_packed_mma_probe-unit-v3.cu",
    "t1_packed_gemv_probe-unit-v3.py", "resource-usage-unit-v3.txt",
]
paths = [run / name for name in names]
paths.extend([
    canonical,
    root / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/t1_packed_gemv_probe.py",
    run / "build-mma-v1/t1_packed_mma_probe.cuda.o",
    run / "build-mma-v1/t1_bf16_mma_fragment_v3.so",
    run / "build-unit-v2/t1_packed_mma_probe.cuda.o",
    run / "build-unit-v2/t1_bf16_mma_fragment_v2.so",
    run / "build-unit-v3/t1_packed_mma_probe.cuda.o",
    run / "build-unit-v3/t1_bf16_mma_fragment_v3.so",
])
assert all(p.is_file() for p in paths), [str(p) for p in paths if not p.is_file()]
digest = {str(path.relative_to(root)): {"bytes": path.stat().st_size, "sha256": sha(path)}
          for path in paths}
assert digest[str((run / "build-mma-v1/t1_packed_mma_probe.cuda.o").relative_to(root))]["sha256"] == "0567a4d42730d9ac5a57133e14d419645272956800b5cbc75e30c3b6b3642333"
assert digest[str((run / "build-mma-v1/t1_bf16_mma_fragment_v3.so").relative_to(root))]["sha256"] == "f3d958f9a5a23dac663102e01663d1351ee459307a1c0f8edf5a00501f99f3f0"
assert digest[str((run / "build-unit-v2/t1_packed_mma_probe.cuda.o").relative_to(root))]["sha256"] == unit_v2["object_sha256"]
assert digest[str((run / "build-unit-v2/t1_bf16_mma_fragment_v2.so").relative_to(root))]["sha256"] == unit_v2["shared_object_sha256"]
assert digest[str((run / "build-unit-v3/t1_bf16_mma_fragment_v3.so").relative_to(root))]["sha256"] == "3e70113b1e3b45cf3a60ae36876a422dfb72cb8e422103f9645403f2370fad23"

manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "round": 46,
    "status": "failed_h18b_closed_probe_not_project",
    "passed": False,
    "decision": "H18a passed; H18b failed. No C011, native54, memcheck, nine audits, official six-shape score or new trajectory point.",
    "numeric_gate": {
        "passed": True, "record_count": len(records), "mma_record_count": len(mma),
        "mma_max_abs_diff_by_case": {
            case: max(item["max_abs_diff"] for item in mma if item["case"] == case)
            for case in sorted({item["case"] for item in mma})},
        "official_tolerances_retained": True,
    },
    "speed_gate": {
        "timing": raw["timing"], "required_ratio_max": 0.90,
        "required_probe_median_ms_max": 0.350,
        "ratio_passed": True, "absolute_passed": False,
        "absolute_gate_excess_ms": raw["timing"]["gemv_median_ms"] - 0.350,
        "valid_pairs": 5, "all_pair_clocks": [2422, 12481],
        "raw_timing_sample_count": sample_count, "launcher_exit_code": 1,
    },
    "profile": {
        "scope": "Separate lower-SM-clock diagnostic only; never substitute its kernel duration for formal timing or an official score",
        "call_count": profile["capture_call_count"],
        "kernel_counts": profile["captured_kernel_count_by_kind"],
        "kernel_summary": profile["kernel_summary"],
        "counter_permission": "ERR_NVGPUCTRPERM; no DRAM/cache/stall/occupancy counter metrics",
        "clocks": profile["clock_samples"],
    },
    "official_best_peak_fraction": 0.0967,
    "official_trajectory_points": [
        "round-000-c001-official-baseline-01",
        "round-010-c004-official-measured-01",
        "round-024-c008-official-measured-01", "round-027-c010-device-groups-01"],
    "score_claimed": False, "candidate_created": False,
    "native_54_completed": False, "memcheck_completed": False,
    "nine_audit_completed": False, "six_shape_official_evaluation_completed": False,
    "other_models_or_website_optimization_traces_used": False,
    "knowledge_cards_used": [],
    "source_snapshot_audit": "Presence-checked existing frozen source with a hash matching the raw probe; corrected the invalid short filename and v2 .so suffix without regenerating or overwriting source artifacts",
    "files": digest,
}
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"manifest": str(manifest_path), "bytes": manifest_path.stat().st_size,
                  "file_entries": len(digest), "raw_timing_samples": sample_count,
                  "mma_max_abs_diff_by_case": manifest["numeric_gate"]["mma_max_abs_diff_by_case"],
                  "ratio": raw["timing"]["gemv_over_baseline_time_ratio"],
                  "median_ms": raw["timing"]["gemv_median_ms"],
                  "passed": manifest["passed"]}, indent=2))
