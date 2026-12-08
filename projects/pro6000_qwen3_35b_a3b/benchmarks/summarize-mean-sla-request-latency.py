"""Inspect request-level latency across the first burst and later replenishment."""
import argparse
import json
import math
from pathlib import Path
import runpy
from statistics import mean, median, quantiles


VALIDATE = runpy.run_path(
    str(Path(__file__).with_name("compare-mean-sla-frontiers.py"))
)["validate_point"]


def stats(values):
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Invalid request latency")
    return {
        "mean_ms": mean(values),
        "p50_ms": median(values),
        "p95_ms": quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0],
    }


def summarize_group(requests):
    tpots = [request["tpot_ms"] for request in requests]
    return {
        "requests": len(requests),
        "ttft": stats([request["ttft_ms"] for request in requests]),
        "tpot": stats(tpots),
        "fraction_tpot_at_most_30_ms": mean(tpot <= 30 for tpot in tpots),
    }


def summarize(path):
    data = json.loads(path.read_text())
    metrics, requests = data["metrics"], data["requests"]
    concurrency = metrics["concurrency"]
    if concurrency < 1:
        raise ValueError(f"{path}: concurrency must be positive")
    VALIDATE(path, metrics, 1024, "mean_tpot_ms", 30)
    return {
        "path": str(path),
        "concurrency": concurrency,
        "throughput_output_tok_s": metrics["output_tok_s"],
        "meets_mean_tpot_sla": metrics["eligible"],
        "complete_run": summarize_group(requests),
        "initial_submissions": summarize_group(requests[:concurrency]),
        "later_submissions": summarize_group(requests[concurrency:]),
    }


def summarize_verification(root):
    evidence = json.loads((root / "verification.json").read_text(encoding="utf-8"))
    scenarios = []
    for scenario in evidence["scenarios"]:
        if scenario["output_tokens"] != 1024:
            continue
        concurrency = scenario["concurrency"]
        pairs = []
        for pair in scenario["pairs"]:
            seed = pair["seed"]
            result = {"seed": seed}
            for role in ("control", "candidate"):
                leg = root / f"seed-{seed}" / role / "points" / f"o1024-c{concurrency}.json"
                summary = summarize(leg)
                expected = pair[role]
                total = summary["complete_run"]
                if (summary["concurrency"] != expected["concurrency"]
                        or summary["throughput_output_tok_s"] != expected["output_tok_s"]
                        or summary["meets_mean_tpot_sla"] != expected["eligible"]
                        or total["requests"] != expected["completed_exact"]
                        or not math.isclose(total["ttft"]["mean_ms"], expected["mean_ttft_ms"])
                        or not math.isclose(total["tpot"]["mean_ms"], expected["mean_tpot_ms"])):
                    raise ValueError(f"Paired summary differs from raw point: {leg}")
                result[role] = summary
            pairs.append(result)
        scenarios.append({"concurrency": concurrency, "pairs": pairs})
    if not scenarios:
        raise ValueError("No verified decode scenarios")
    return scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path, nargs="*")
    parser.add_argument("--verification-root", type=Path)
    args = parser.parse_args()
    if bool(args.points) == bool(args.verification_root):
        parser.error("provide raw points or --verification-root")
    result = (summarize_verification(args.verification_root) if args.verification_root
              else [summarize(path) for path in args.points])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
