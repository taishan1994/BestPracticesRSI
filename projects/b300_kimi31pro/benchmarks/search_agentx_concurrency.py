#!/usr/bin/env python3
"""Find an observed AgentX boundary under a mean-latency SLA."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


TTFT_LIMIT_MS = 10_000
TPOT_LIMIT_MS = 50


def verdict(summary):
    latencies = summary["latencies_ms"]
    ttft = latencies["ttft"].get("mean")
    tpot = latencies["tpot_from_first_to_last_content_and_output_length"].get("mean")
    valid = (
        summary["profile_cancelled"] is False
        and summary["workload"]["submission_valid"] is True
        and ttft is not None and tpot is not None
        and summary["requests"]["without_timestamps"] == 0
        and summary["requests"]["skipped_context_overflow"] == 0
    )
    if not valid:
        return "invalid"
    return "pass" if ttft <= TTFT_LIMIT_MS and tpot <= TPOT_LIMIT_MS else "fail"


def next_concurrency(results, start, lower, upper):
    """First bracket high loads, then bisect the bracket to one session."""
    if not results:
        return start
    best = max((c for c, status in results.items() if status == "pass"), default=None)
    if best is None:
        first_failure = min(results)
        return max(lower, first_failure // 2) if first_failure > lower else None
    above = min((c for c, status in results.items() if c > best and status == "fail"),
                default=None)
    if above is None:
        return min(upper, max(best + 1, best * 2)) if best < upper else None
    return (best + above) // 2 if above - best > 1 else None


def run_point(args, concurrency, seed, seconds, stage):
    directory = args.output / f"{stage}-c{concurrency}-s{seed}"
    summary_path = directory / "summary.json"
    if not summary_path.exists():
        if directory.exists():
            raise RuntimeError(f"An incomplete run exists at {directory}")
        env = dict(os.environ, AGENTX_CONCURRENCY=str(concurrency),
                   AGENTX_RANDOM_SEED=str(seed), AGENTX_DURATION_SECONDS=str(seconds))
        here = Path(__file__).resolve().parent
        execution = subprocess.run(
            ["bash", str(here / "run-agentx-c20.sh"), args.url, args.tokenizer, str(directory)],
            env=env, check=False,
        )
        profile = directory / "aiperf_artifacts" / "profile_export_aiperf.json"
        records = profile.with_name("profile_export.jsonl")
        if not profile.is_file() or not records.is_file():
            raise RuntimeError(f"C{concurrency} produced no complete export (exit {execution.returncode})")
        if key := env.get("VLLM_API_KEY"):
            for path in (profile, records):
                with path.open("rb") as stream:
                    if any(key.encode() in line for line in stream):
                        raise RuntimeError("Raw evidence contains the API credential")
        raw = subprocess.check_output([sys.executable, str(here / "report_agentx.py"),
                                       str(profile), "--gpus", str(args.gpus)])
        summary = json.loads(raw)
        summary["agentx_exit_code"] = execution.returncode
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary["workload"]["concurrency"] != concurrency
            or summary["workload"]["duration_sec"] != seconds
            or summary["provenance"]["run_info"]["random_seed"] != seed):
        raise RuntimeError(f"Existing report has a different workload at {directory}")
    decision = verdict(summary) if summary["agentx_exit_code"] == 0 else "invalid"
    point = {
        "concurrency": concurrency,
        "seed": seed,
        "stage": stage,
        "seconds": seconds,
        "status": decision,
        "ttft_mean_ms": summary["latencies_ms"]["ttft"].get("mean"),
        "tpot_mean_ms": summary["latencies_ms"]["tpot_from_first_to_last_content_and_output_length"].get("mean"),
        "tok_s_user": summary["harness_output_tok_s_per_user"],
        "tok_s_gpu": summary["harness_output_tok_s_per_gpu"],
        "requests": summary["requests"],
        "summary": str(summary_path.relative_to(args.output)),
    }
    print("AgentX search point " + json.dumps(point), flush=True)
    return point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=64)
    parser.add_argument("--lower", type=int, default=4)
    parser.add_argument("--upper", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--gpus", type=int, default=16)
    parser.add_argument("--point", type=int, action="append",
                        help="Run explicit concurrency points instead of binary search")
    args = parser.parse_args()
    if not 0 < args.lower <= args.start <= args.upper or min(args.gpus, args.seconds) <= 0:
        parser.error("Expected positive bounds, GPU count, duration and start inside the bounds")
    if args.seed < 0 or any(c <= 0 for c in args.point or []):
        parser.error("Expected a nonnegative seed and positive concurrency points")
    args.output.mkdir(parents=True, exist_ok=True)
    points = []
    decisions = {}
    stage = "probe" if args.point else "search"
    planned = iter(args.point or [])
    while True:
        concurrency = (next(planned, None) if args.point else
                       next_concurrency(decisions, args.start, args.lower, args.upper))
        if concurrency is None:
            break
        point = run_point(args, concurrency, args.seed, args.seconds, stage)
        points.append(point)
        result = {"ttft_limit_ms": TTFT_LIMIT_MS, "tpot_limit_ms": TPOT_LIMIT_MS,
                  "points": points}
        if point["status"] != "invalid":
            decisions[concurrency] = point["status"]
        best = max((c for c, status in decisions.items() if status == "pass"), default=None)
        result["maximum_observed_passing_concurrency"] = best
        result["adjacent_failure_observed"] = best is not None and decisions.get(best + 1) == "fail"
        target = args.output / f"{stage}-points.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(target)
        if point["status"] == "invalid":
            raise SystemExit(f"C{concurrency} was invalid; it has not set the SLA boundary.")


if __name__ == "__main__":
    main()
