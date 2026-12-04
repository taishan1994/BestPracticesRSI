#!/usr/bin/env python3
"""Assess three seed-matched 1P1D pairs using the frozen C20 promotion gate."""

import argparse
import json
import math
from pathlib import Path
import statistics

SEEDS = (42, 43, 44)
ORDER = ("baseline_first", "candidate_first", "baseline_first")
T_CRIT_95_DF2 = 4.302652729911275


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_run(file, seed):
    run = json.loads(file.read_text(encoding="utf-8"))
    provenance = run["provenance"]
    require(provenance["run_info"]["random_seed"] == seed, "Resolved seed does not match pair")
    require(provenance.get("benchmark_id") and provenance.get("records_sha256"),
            "Incomplete run identity")
    workload = run["workload"]
    require(workload["concurrency"] == 20 and workload["duration_sec"] in (1200, "1200", "1200s"),
            "Expected a C20 profile configured for 1200 seconds")
    require(workload["dataset"]["loader"] == "semianalysis_cc_traces_weka_062126",
            "Unexpected AgentX corpus")
    require(workload["submission_valid"] is not False and run["profile_cancelled"] is False,
            "Cancelled or invalid profile")
    require(run["gpu_count"] == 16, "Expected the two-node, 16-GPU resource budget")
    counts = run["requests"]
    require(counts["succeeded"] >= 100 and counts["without_timestamps"] == 0,
            "Insufficient finished requests or incomplete drain timing")
    require(run["elapsed_with_drain_sec"] >= 1140 and run["formal_start_ns"] < run["formal_end_ns"],
            "Measured requests cover less than 95% of the configured window")
    require(counts["skipped_context_overflow"] == 0, "Profile skipped oversized requests")
    require(1 - counts["succeeded"] / counts["total"] <= 0.010000000001, "Error rate over 1%")
    sla = run["sla_including_all_profile_requests"]
    require((sla["ttft_limit_ms"], sla["tpot_limit_ms"]) == (2000, 70), "Wrong SLA thresholds")
    require(sla["request_pass_rate"] >= 0.95, "SLA pass rate below 95%")
    goodput = sla["output_goodput_tok_s"]
    require(goodput is not None and math.isfinite(goodput) and goodput > 0,
            "No positive finite measured goodput")
    return {
        "id": provenance["benchmark_id"], "records": provenance["records_sha256"],
        "start": run["formal_start_ns"], "end": run["formal_end_ns"],
        "goodput": goodput, "aiperf_version": provenance["aiperf_version"],
    }


def compare(pair_manifest):
    pairs = json.loads(pair_manifest.read_text(encoding="utf-8"))
    require(len(pairs) == 3, "Expected three independent pairs")
    observations = []
    identities = set()
    record_hashes = set()
    last_end = 0
    versions = set()
    for seed, order, pair in zip(SEEDS, ORDER, pairs, strict=True):
        require(pair["seed"] == seed and pair["order"] == order,
                f"Expected seed {seed} and order {order}")
        runs = {}
        order_of_roles = ("baseline", "candidate") if order == "baseline_first" else ("candidate", "baseline")
        for role in order_of_roles:
            path = pair_manifest.parent / pair[role]
            try:
                run = read_run(path, seed)
                require(run["id"] not in identities and run["records"] not in record_hashes,
                        "A benchmark run or raw record export was reused")
                require(run["start"] >= last_end, "Runs did not occur sequentially in the declared order")
            except (KeyError, TypeError, OSError, ValueError) as exc:
                raise ValueError(f"seed {seed} {role}: {exc}") from exc
            last_end = run["end"]
            identities.add(run["id"])
            record_hashes.add(run["records"])
            versions.add(run["aiperf_version"])
            runs[role] = run
        base, candidate = runs["baseline"], runs["candidate"]
        observations.append({
            "seed": seed, "order": order, "baseline": base["id"], "candidate": candidate["id"],
            "baseline_goodput_tok_s": base["goodput"], "candidate_goodput_tok_s": candidate["goodput"],
            "gain_pct": 100 * (candidate["goodput"] / base["goodput"] - 1),
        })
    require(len(versions) == 1 and None not in versions, "Harness versions do not match")
    gains = [row["gain_pct"] for row in observations]
    mean = statistics.mean(gains)
    margin = T_CRIT_95_DF2 * statistics.stdev(gains) / math.sqrt(len(gains))
    return {
        "pairs": observations,
        "mean_gain_pct": mean,
        "gain_pct_ci95": [mean - margin, mean + margin],
        "statistical_gate_passed": mean - margin > 5,
        "still_requires": ["hardware", "engine/corpus identity", "quality", "stability", "clean rebuild"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON list of ordered baseline/candidate summary paths")
    args = parser.parse_args()
    try:
        comparison = compare(args.manifest)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        print(json.dumps({"statistical_gate_passed": False, "reason": str(exc)}, indent=2))
        raise SystemExit(1) from None
    print(json.dumps(comparison, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
