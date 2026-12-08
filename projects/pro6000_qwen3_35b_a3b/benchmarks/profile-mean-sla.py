"""Capture short traces on the fixed-length workload for bottleneck diagnosis."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import runpy
import time
from urllib.request import Request, urlopen


BENCHMARK = runpy.run_path(str(Path(__file__).with_name("mean-sla-frontier.py")))
BASE = BENCHMARK["BASE"]
RUNNING = re.compile(r"^vllm:num_requests_running\{[^}]*\} ([0-9.eE+-]+)$", re.M)
FIRST_TOKEN = re.compile(r"^vllm:time_to_first_token_seconds_count\{[^}]*\} ([0-9.eE+-]+)$", re.M)


def profile_command(endpoint, payload):
    data = json.dumps(payload).encode()
    request = Request(BASE + endpoint, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        response.read()


def metric_count(metric):
    with urlopen(BASE + "/metrics", timeout=3) as response:
        counts = metric.findall(response.read().decode())
    if not counts:
        raise RuntimeError(f"Missing profiler metric {metric.pattern}")
    return sum(float(count) for count in counts)


def wait_for_count(metric, minimum, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if metric_count(metric) >= minimum:
            return
        time.sleep(0.2)
    raise RuntimeError(f"Profiler metric {metric.pattern} did not reach {minimum}")


def capture(folder, output_tokens, concurrency, prefix, prefill_complete=False, mixed_prefix=None):
    payload = BENCHMARK["payload"]
    request = BENCHMARK["request"]
    exact = BENCHMARK["exact"]
    warmup = request(payload(output_tokens, concurrency, 0, warmup=True))
    if not exact(warmup, output_tokens):
        raise RuntimeError(f"Profiler warmup failed: {warmup}")
    requests = [payload(output_tokens, concurrency, i) for i in range(concurrency)]
    before = BENCHMARK["cache_hits"]()
    target_first_tokens = metric_count(FIRST_TOKEN) + concurrency if prefill_complete else None
    profiling = False
    options = {
        "profile_prefix": prefix,
        "delay_iterations": 0 if output_tokens == 1 else 8,
        "max_iterations": 12 if output_tokens == 1 else 32,
    }
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        try:
            if output_tokens == 1:
                profile_command("/start_profile", options)
                profiling = True
            futures = [executor.submit(request, body) for body in requests]
            if output_tokens > 1:
                if mixed_prefix:
                    wait_for_count(RUNNING, 32)
                    profile_command("/start_profile", {"profile_prefix": mixed_prefix,
                                                      "delay_iterations": 0, "max_iterations": 16})
                    profiling = True
                if prefill_complete:
                    wait_for_count(FIRST_TOKEN, target_first_tokens, timeout=75 if mixed_prefix else 20)
                    if mixed_prefix:
                        profile_command("/stop_profile", {})
                        profiling = False
                    if metric_count(RUNNING) != concurrency:
                        raise RuntimeError("A request left the decode batch before profiling")
                else:
                    wait_for_count(RUNNING, 32)
                profile_command("/start_profile", options)
                profiling = True
            results = [job.result() for job in futures]
        finally:
            if profiling:
                profile_command("/stop_profile", {})
    after = BENCHMARK["cache_hits"]()
    valid = sum(exact(result, output_tokens) for result in results)
    summary = {
        "profile_prefix": prefix, "input_tokens": 8192, "output_tokens": output_tokens,
        "active_requests": concurrency, "exact_requests": valid, "cache_hits_delta": after - before,
        "profile_options": options,
        "prefill_complete_before_start": prefill_complete,
        "mixed_profile_prefix": mixed_prefix,
    }
    (folder / f"{prefix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if valid != concurrency or after != before:
        raise RuntimeError(f"Unexpected profiling workload at C{concurrency}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--decode-concurrency", type=int, choices=range(1, 129), metavar="1-128")
    parser.add_argument("--paired", action="store_true", help="capture Prefill and two Decode windows in one request wave")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=False)
    if args.decode_concurrency:
        concurrency = args.decode_concurrency
        if args.paired:
            capture(args.folder, 1, 8, "prefill-c8")
        capture(args.folder, 1024, concurrency, f"decode-c{concurrency}", prefill_complete=True,
                mixed_prefix=f"mixed-c{concurrency}" if args.paired else None)
    else:
        capture(args.folder, 1, 8, "prefill-c8")
        capture(args.folder, 1024, 47, "mixed-c47")


if __name__ == "__main__":
    main()
