"""Validate two fixed-length service sweeps and report paired and best tested points."""
import argparse
import json
import runpy
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


SCENARIOS = {1: ("input_tok_s", "mean_ttft_ms", 2000), 1024: ("output_tok_s", "mean_tpot_ms", 30)}


def read_json(path):
    return json.loads(path.read_text())


def validate_point(path, row, output_tokens, latency_key, limit):
    payload = read_json(path)
    if payload["metrics"] != row:
        raise ValueError(f"{path}: raw metrics differ from the sweep summary")
    requests = payload["requests"]
    count = 10 * row["concurrency"]
    if len(requests) != count or row["requested"] != count or row["completed_exact"] != count:
        raise ValueError(f"{path}: expected {count} requests")
    if not row["valid"] or row["cache_hits_delta"] != 0:
        raise ValueError(f"{path}: invalid run or nonzero prefix-cache hits")
    if any(r.get("error") or r.get("prompt_tokens") != 8192
           or r.get("output_tokens") != output_tokens for r in requests):
        raise ValueError(f"{path}: request error or mismatched token count")
    request_key = latency_key.removeprefix("mean_")
    times = [request[request_key] for request in requests]
    if any(not isfinite(t) or t < 0 for t in times):
        raise ValueError(f"{path}: invalid latency")
    observed_latency = mean(times)
    if not isclose(row[latency_key], observed_latency) or row["eligible"] != (observed_latency <= limit):
        raise ValueError(f"{path}: latency or threshold did not match the raw values")
    seconds = row["duration_s"]
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{path}: invalid measurement duration")
    for key, tokens in (("input_tok_s", 8192), ("output_tok_s", output_tokens)):
        if not isclose(row[key], tokens * count / seconds):
            raise ValueError(f"{path}: inconsistent {key}")


def select_scene(root, scene):
    length = scene["output_tokens"]
    throughput, latency, limit = SCENARIOS[length]
    rows = {}
    for row in scene["tested"]:
        concurrency = row["concurrency"]
        if concurrency < 1 or concurrency in rows:
            raise ValueError(f"{root}: duplicate or invalid concurrency")
        validate_point(root / "frontier" / f"o{length}-c{concurrency}.json",
                       row, length, latency, limit)
        rows[concurrency] = row
    best = max((r for r in rows.values() if r["eligible"]), key=lambda r: r[throughput], default=None)
    if scene["selected"] != best:
        raise ValueError(f"{root}: selected point is not the highest measured eligible throughput")
    return rows, best


def validate_pair(control, candidate, batch_budget=False):
    left, right = (
        read_json(root / "container.json")[0] for root in (control, candidate)
    )
    for container in (left, right):
        if container["HostConfig"]["DeviceRequests"][0]["DeviceIDs"] != ["0"]:
            raise ValueError("Expected physical GPU 0 for both runs")
    if left["Image"] != right["Image"] or left["Mounts"] != right["Mounts"]:
        raise ValueError("Service image or mounts differ")
    for field in ("Entrypoint", "Env"):
        if left["Config"][field] != right["Config"][field]:
            raise ValueError(f"Service {field} differs")
    snapshots = [(root / "runner.sha256").read_text().splitlines()[0].split()[0]
                 for root in (control, candidate)]
    if snapshots[0] != snapshots[1]:
        raise ValueError("Benchmark client changed")
    command = list(right["Config"]["Cmd"])
    reference = list(left["Config"]["Cmd"])
    if batch_budget:
        offset = command.index("--max-num-batched-tokens")
        if command[offset + 1] != "16384":
            raise ValueError("Expected the 16384-token budget")
        del command[offset:offset + 2]
        if command != reference:
            raise ValueError("A serving argument other than the batch token budget changed")
        return
    offset = command.index("--speculative-config") + 1
    spec = json.loads(command[offset])
    original = json.loads(reference[offset])
    if original["num_speculative_tokens"] != 3 or spec["num_speculative_tokens"] != 2:
        raise ValueError("Expected MTP3 control and MTP2 candidate")
    original.pop("num_speculative_tokens")
    spec.pop("num_speculative_tokens")
    command[offset] = spec
    reference[offset] = original
    if command != reference:
        raise ValueError("A serving argument other than MTP depth changed")


def matched_points(control_points, candidate_points, metric, latency):
    matched = []
    for concurrency in sorted(control_points.keys() & candidate_points.keys()):
        old, new = control_points[concurrency], candidate_points[concurrency]
        matched.append({
            "concurrency": concurrency, "control": old, "candidate": new,
            "throughput_change_pct": (new[metric] / old[metric] - 1) * 100,
            "latency_change_ms": new[latency] - old[latency],
        })
    return matched


def compare(control, candidate, batch_budget=False):
    validate_pair(control, candidate, batch_budget)
    if batch_budget and (candidate / "frontier/matched-points.json").is_file():
        return compare_batch_points(control, candidate)
    left = read_json(control / "frontier/summary.json")
    right = read_json(candidate / "frontier/summary.json")
    if any([s["output_tokens"] for s in summary] != list(SCENARIOS) for summary in (left, right)):
        raise ValueError("Expected both complete fixed-length sweeps")
    groups = []
    for a, b in zip(left, right):
        length = a["output_tokens"]
        metric, latency, limit = SCENARIOS[length]
        control_points, control_best = select_scene(control, a)
        candidate_points, candidate_best = select_scene(candidate, b)
        groups.append({
            "input_tokens": 8192, "output_tokens": length,
            "throughput_metric": metric, "latency_metric": latency, "latency_limit_ms": limit,
            "control_best": control_best, "candidate_best": candidate_best,
            "best_change_pct": (candidate_best[metric] / control_best[metric] - 1) * 100
            if control_best and candidate_best else None,
            "matched_concurrency": matched_points(control_points, candidate_points, metric, latency),
        })
    return {"status": "screening_observation", "control": control.name,
            "candidate": candidate.name, "scenarios": groups}


def compare_batch_points(control, candidate):
    points = runpy.run_path(str(Path(__file__).with_name("mean-sla-batch-points.py")))["POINTS"]
    expected = {str(length): set(concurrencies) for length, concurrencies in points.items()}
    control_summary = read_json(control / "frontier/summary.json")
    measured = read_json(candidate / "frontier/matched-points.json")
    if measured.keys() != expected.keys() or [s["output_tokens"] for s in control_summary] != list(SCENARIOS):
        raise ValueError("Expected both complete fixed-length scenarios")
    groups = []
    for a in control_summary:
        length = a["output_tokens"]
        metric, latency, limit = SCENARIOS[length]
        control_points, _ = select_scene(control, a)
        rows = measured[str(length)]
        candidate_points = {row["concurrency"]: row for row in rows}
        if len(rows) != 2 or candidate_points.keys() != expected[str(length)]:
            raise ValueError("Unexpected batch token screen points")
        for concurrency, row in candidate_points.items():
            validate_point(candidate / "frontier" / f"o{length}-c{concurrency}.json",
                           row, length, latency, limit)
        groups.append({"input_tokens": 8192, "output_tokens": length,
                       "throughput_metric": metric, "latency_metric": latency,
                       "latency_limit_ms": limit,
                       "matched_concurrency": matched_points(control_points, candidate_points, metric, latency)})
    return {"status": "screening_observation", "control": control.name,
            "candidate": candidate.name, "scenarios": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--batch-budget", action="store_true")
    args = parser.parse_args()
    try:
        result = compare(args.control, args.candidate, args.batch_budget)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
