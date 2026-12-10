"""Verify the FA4 closeout CSV and optionally verify reconstructed source trees."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "2026-11-23"
PHASES = (("prefill", "forward.json", 165), ("decode", "decode.json", 120))
SM_MHZ, MEMORY_MHZ, REPEATS = 2422, 12481, 5
CSV_SHA256 = "846242c9c9819e9d8bfc81357975bd5a7e8e4aedac11b2189d357a5622fa8cb4"


def sha256(contents):
    return hashlib.sha256(contents).hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify_source(tree, expected):
    actual = {
        path.relative_to(tree).as_posix(): sha256(path.read_bytes())
        for path in (tree / "flash_attn").rglob("*.py")
    }
    differences = sorted(path for path in set(actual) | set(expected)
                         if actual.get(path) != expected.get(path))
    require(not differences, f"Source mismatch under {tree}: {differences}")


def verify(csv_path, cases_dir):
    digest = sha256(csv_path.read_bytes())
    if csv_path.resolve() == (HERE / "attention-compare-r15-2422mhz.csv").resolve():
        require(digest == CSV_SHA256, "Archived CSV SHA-256 mismatch")
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    require(len(rows) == 285, f"Expected 285 result rows; got {len(rows)}")
    require(len({row["id"] for row in rows}) == len(rows), "Duplicate case IDs")
    metrics = {}
    for phase, file, count in PHASES:
        wanted = {case["id"] for case in json.loads((cases_dir / file).read_text(encoding="utf-8"))["cases"]}
        group = [row for row in rows if row["phase"] == phase]
        require(len(wanted) == len(group) == count and {r["id"] for r in group} == wanted,
                f"Unexpected {phase} case IDs")
        for row in group:
            case = row["id"]
            require(row["matched_clock_samples"] == "5", f"Clock pair count mismatch: {case}")
            require(row["output_match"] == row["lse_match"] == "True", f"Numerical mismatch: {case}")
            require(int(row["cache_flush_bytes"]) >= 256 * 1024**2, f"Cache scrub buffer too small: {case}")
            averages = []
            for arm in ("baseline", "candidate"):
                samples = json.loads(row[f"{arm}_samples_us"])
                require(len(samples) == REPEATS and all(math.isfinite(x) and x > 0 for x in samples),
                        f"Invalid samples: {case}, {arm}")
                require(json.loads(row[f"{arm}_sm_mhz"]) == [[SM_MHZ, SM_MHZ]] * REPEATS,
                        f"SM frequency mismatch: {case}, {arm}")
                require(json.loads(row[f"{arm}_mem_mhz"]) == [[MEMORY_MHZ, MEMORY_MHZ]] * REPEATS,
                        f"Memory frequency mismatch: {case}, {arm}")
                average = mean(samples)
                require(math.isclose(float(row[f"{arm}_mean_us"]), average, rel_tol=1e-12),
                        f"Average mismatch: {case}, {arm}")
                averages.append(average)
            require(math.isclose(float(row["speedup"]), averages[0] / averages[1], rel_tol=1e-12),
                    f"Speedup mismatch: {case}")
        fastest = max(group, key=lambda row: float(row["speedup"]))
        metrics[phase] = {
            "count": len(group),
            "geomean_speedup": geometric_mean(float(row["speedup"]) for row in group),
            "faster_cases": sum(float(row["speedup"]) > 1 for row in group),
            "bitwise_output_cases": sum(row["output_bitwise_equal"] == "True" for row in group),
            "bitwise_lse_cases": sum(row["lse_bitwise_equal"] == "True" for row in group),
            "max_abs_output_difference": max(float(row["max_abs_output_diff"]) for row in group),
            "max_abs_lse_difference": max(float(row["max_abs_lse_diff"]) for row in group),
            "highest_speedup": {
                "id": fastest["id"], "speedup": float(fastest["speedup"]),
                "baseline_mean_us": float(fastest["baseline_mean_us"]),
                "candidate_mean_us": float(fastest["candidate_mean_us"]),
            },
        }
    overall = geometric_mean(metrics[phase]["geomean_speedup"] for phase, _, _ in PHASES)
    return {
        "baseline_commit": "064643897f27c3d7b2058743d9e4dbdbf0d66325",
        "candidate": "R15",
        "csv_sha256": digest,
        "requested_sm_lock_mhz": 2430,
        "verified_sm_mhz": SM_MHZ,
        "verified_memory_mhz": MEMORY_MHZ,
        "timed_samples_per_case_per_arm": REPEATS,
        "clock_rejections": sum(int(r[f"{arm}_clock_rejections"]) for r in rows
                                 for arm in ("baseline", "candidate")),
        "phases": metrics,
        "phase_balanced_speedup": overall,
        "target_speedup": 1.20,
        "target_met": overall >= 1.20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "attention-compare-r15-2422mhz.csv")
    parser.add_argument("--cases", type=Path, default=REFERENCE / "cases")
    parser.add_argument("--baseline-source", type=Path)
    parser.add_argument("--candidate-source", type=Path)
    args = parser.parse_args()
    manifest = json.loads((HERE / "source-manifest.json").read_text(encoding="utf-8"))
    require(sha256(gzip.decompress((HERE / "r15-vs-pr3109.patch.gz").read_bytes())) == manifest["patch_sha256"],
            "Candidate patch SHA-256 mismatch")
    if args.baseline_source:
        verify_source(args.baseline_source.resolve(), manifest["baseline_files"])
    if args.candidate_source:
        verify_source(args.candidate_source.resolve(), manifest["candidate_files"])
    print(json.dumps(verify(args.csv, args.cases), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
