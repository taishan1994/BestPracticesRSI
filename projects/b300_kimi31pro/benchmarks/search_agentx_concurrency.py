#!/usr/bin/env python3
"""Find an observed AgentX boundary under a mean-latency SLA."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener


TTFT_LIMIT_MS = 10_000
TPOT_LIMIT_MS = 50
MIN_AGENTX_DURATION_SECONDS = 900


class IncompletePoint(RuntimeError):
    pass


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


def worker_idle(opener, url):
    names = {"vllm:num_requests_running", "vllm:num_requests_waiting"}
    observed = set()
    try:
        with opener.open(url, timeout=3) as response:
            for line in response.read().decode().splitlines():
                name = line.split("{", 1)[0].split(" ", 1)[0]
                if name in names:
                    fields = line.rsplit(maxsplit=1)
                    if len(fields) != 2 or float(fields[1]) != 0:
                        return False
                    observed.add(name)
    except (OSError, ValueError):
        return False
    return observed == names


def wait_for_idle_workers(urls):
    opener = build_opener(ProxyHandler({}))
    started = time.monotonic()
    while True:
        if all(worker_idle(opener, url) for url in urls):
            print(f"AgentX workers idle after {time.monotonic() - started:.1f}s", flush=True)
            return
        if time.monotonic() - started >= 900:
            raise IncompletePoint("Inference workers did not drain within 900 seconds")
        time.sleep(5)


def run_point(args, concurrency, seed, seconds, stage, attempt=1):
    suffix = "" if attempt == 1 else f"-attempt{attempt}"
    directory = args.output / f"{stage}-c{concurrency}-s{seed}{suffix}"
    summary_path = directory / "summary.json"
    if not summary_path.exists():
        status_file = directory / "run.txt"
        env = dict(os.environ, AGENTX_CONCURRENCY=str(concurrency),
                   AGENTX_RANDOM_SEED=str(seed), AGENTX_DURATION_SECONDS=str(seconds),
                   AGENTX_WARMUP_REQUESTS_PER_LANE=str(args.warmup_requests_per_lane))
        here = Path(__file__).resolve().parent
        if directory.exists():
            status = dict(line.split("=", 1) for line in status_file.read_text().splitlines()
                          if "=" in line) if status_file.is_file() else {}
            if not {"finished", "status", "tee_status"} <= status.keys():
                raise IncompletePoint(f"An incomplete run exists at {directory}")
            exit_code = int(status["status"]) or int(status["tee_status"])
        else:
            if args.worker_metrics:
                wait_for_idle_workers(args.worker_metrics)
            exit_code = subprocess.run(
                ["bash", str(here / "run-agentx-c20.sh"), args.url, args.tokenizer, str(directory)],
                env=env, check=False,
            ).returncode
        profile = directory / "aiperf_artifacts" / "profile_export_aiperf.json"
        records = profile.with_name("profile_export.jsonl")
        if not profile.is_file() or not records.is_file():
            raise IncompletePoint(f"C{concurrency} produced no complete export (exit {exit_code})")
        if key := env.get("VLLM_API_KEY"):
            for path in (profile, records):
                with path.open("rb") as stream:
                    if any(key.encode() in line for line in stream):
                        raise RuntimeError("Raw evidence contains the API credential")
        raw = subprocess.check_output([sys.executable, str(here / "report_agentx.py"),
                                       str(profile), "--gpus", str(args.gpus)])
        summary = json.loads(raw)
        summary["agentx_exit_code"] = exit_code
        temporary = summary_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary.replace(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary["workload"]["concurrency"] != concurrency
            or summary["workload"]["duration_sec"] != seconds
            or summary["workload"].get("warmup_requests_per_lane", 10) != args.warmup_requests_per_lane
            or summary["provenance"]["run_info"]["random_seed"] != seed):
        raise RuntimeError(f"Existing report has a different workload at {directory}")
    decision = verdict(summary) if summary["agentx_exit_code"] == 0 else "invalid"
    point = {
        "concurrency": concurrency,
        "seed": seed,
        "stage": stage,
        "attempt": attempt,
        "seconds": seconds,
        "warmup_requests_per_lane": args.warmup_requests_per_lane,
        "status": decision,
        "ttft_mean_ms": summary["latencies_ms"]["ttft"].get("mean"),
        "tpot_mean_ms": summary["latencies_ms"]["tpot_from_first_to_last_content_and_output_length"].get("mean"),
        "tok_s_user": summary["harness_output_tok_s_per_user"],
        "tok_s_user_e2e_p90": summary.get("harness_e2e_p90_tok_s_per_user"),
        "tok_s_gpu": summary["harness_output_tok_s_per_gpu"],
        "requests": summary["requests"],
        "harness_profiling_phase": summary.get("harness_profiling_phase"),
        "summary": str(summary_path.relative_to(args.output)),
    }
    print("AgentX search point " + json.dumps(point), flush=True)
    return point


def search(args):
    points = []
    decisions = {}
    stage = "probe" if args.point else "search"
    planned = iter(args.point or [])
    while True:
        concurrency = (next(planned, None) if args.point else
                       next_concurrency(decisions, args.start, args.lower, args.upper))
        if concurrency is None:
            return
        for attempt in range(1, 3 if args.retry_invalid else 2):
            try:
                point = run_point(args, concurrency, args.seed, args.seconds, stage, attempt)
            except (IncompletePoint, subprocess.CalledProcessError) as exc:
                point = {"concurrency": concurrency, "seed": args.seed, "stage": stage,
                         "attempt": attempt, "seconds": args.seconds, "status": "invalid",
                         "reason": str(exc)}
            points.append(point)
            if point["status"] != "invalid":
                decisions[concurrency] = point["status"]
            best = max((c for c, status in decisions.items() if status == "pass"), default=None)
            result = {
                "ttft_limit_ms": TTFT_LIMIT_MS,
                "tpot_limit_ms": TPOT_LIMIT_MS,
                "points": points,
                "maximum_observed_passing_concurrency": best,
                "adjacent_failure_observed": best is not None and decisions.get(best + 1) == "fail",
            }
            target = args.output / f"{stage}-points.json"
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(target)
            if point["status"] != "invalid":
                break
        else:
            raise SystemExit(f"C{concurrency} was invalid; it has not set the SLA boundary.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=64)
    parser.add_argument("--lower", type=int, default=4)
    parser.add_argument("--upper", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=int, default=MIN_AGENTX_DURATION_SECONDS)
    parser.add_argument("--warmup-requests-per-lane", type=int, default=10,
                        help="AgentX cache-pressure requests after the mandatory primers")
    parser.add_argument("--gpus", type=int, default=16)
    parser.add_argument("--point", type=int, action="append",
                        help="Run explicit concurrency points instead of binary search")
    parser.add_argument("--retry-invalid", action="store_true",
                        help="Allow a second archived attempt after an invalid point")
    parser.add_argument("--worker-metrics", action="append", default=[], metavar="URL",
                        help="Wait for this worker's running and waiting queues to drain before a new run")
    args = parser.parse_args()
    if (not 0 < args.lower <= args.start <= args.upper
            or min(args.gpus, args.seconds, args.warmup_requests_per_lane) <= 0):
        parser.error("Expected positive bounds, GPU count, duration and warmup, with start inside the bounds")
    if args.seconds < MIN_AGENTX_DURATION_SECONDS:
        parser.error("AgentX 1.0.14 requires at least 900 seconds for a valid profile")
    if args.seed < 0 or any(c <= 0 for c in args.point or []):
        parser.error("Expected a nonnegative seed and positive concurrency points")
    import fcntl

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".search.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"An AgentX search owns {args.output}")
        search(args)


if __name__ == "__main__":
    main()
