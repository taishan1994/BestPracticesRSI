"""Summarize or compare finished Qwen4 vLLM matrices."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

COUNTS = {1: 50, 4: 100, 8: 100}
METRICS = (
    "output_throughput",
    "p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms",
    "p50_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
    "p50_itl_ms", "p95_itl_ms", "p99_itl_ms",
)
CONDITIONS = (
    "model_id", "tokenizer_id", "backend", "endpoint_type",
    "request_rate", "burstiness", "input_lens", "output_lens",
)


def number(data, field, minimum=0):
    value = data[field]
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def validate(data, concurrency, seed):
    count = COUNTS[concurrency]
    if (data["num_prompts"] != count or data["completed"] != count
            or data["failed"] != 0 or data["errors"] != [""] * count
            or data["output_lens"] != [256] * count
            or data["total_output_tokens"] != count * 256
            or data["max_concurrency"] != concurrency
            or str(data["workload_seed"]) != str(seed)):
        raise ValueError("request count, length, errors, concurrency, or seed failed")
    lengths = data["input_lens"]
    if len(lengths) != count or any(type(length) is not int or length <= 0 for length in lengths):
        raise ValueError("invalid input length vector")
    if not math.isclose(number(data, "output_throughput", 1e-12),
                        count * 256 / number(data, "duration", 1e-12), rel_tol=1e-6):
        raise ValueError("reported output throughput disagrees with tokens / wall time")
    return {name: number(data, name) for name in METRICS}


def load(root, concurrency, run, seed):
    path = root / f"c{concurrency}-run{run}" / "result.json"
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        metrics = validate(data, concurrency, seed)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return data, {
        "path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "metrics": metrics,
        "acceptance_length": data.get("spec_decode_acceptance_length"),
        "acceptance_by_position": data.get("spec_decode_per_position_acceptance_rates"),
    }


def compare(control, candidate):
    groups = []
    for concurrency in COUNTS:
        pairs = []
        for run in (1, 2, 3):
            seed = 20261206 + run
            control_data, control_row = load(control, concurrency, run, seed)
            candidate_data, candidate_row = load(candidate, concurrency, run, seed)
            mismatches = [key for key in CONDITIONS if control_data[key] != candidate_data[key]]
            if mismatches:
                raise ValueError(f"C{concurrency} seed {seed}: mismatch in {', '.join(mismatches)}")
            changes = {}
            for name in METRICS:
                before = control_row["metrics"][name]
                after = candidate_row["metrics"][name]
                changes[name] = 100 * (after / before - 1) if before else None
            pairs.append(dict(seed=seed, control=control_row, candidate=candidate_row,
                              relative_change_pct=changes))
        ranges = {}
        for name in METRICS:
            values = [pair["relative_change_pct"][name] for pair in pairs]
            ranges[name] = None if any(value is None for value in values) else {
                "min": min(values), "median": median(values), "max": max(values),
            }
        groups.append(dict(concurrency=concurrency, pairs=pairs, relative_change_pct=ranges))
    return {
        "status": "screening_observation",
        "control": str(control), "candidate": str(candidate),
        "scope": "Matched benchmark settings and input length vectors. Operational conditions "
                 "and quality evidence must be checked separately before independent confirmation.",
        "groups": groups,
    }


def summarize_control(root):
    groups = []
    for concurrency, count in COUNTS.items():
        cells = []
        for run in (1, 2, 3):
            seed = 20261206 + run
            data, row = load(root, concurrency, run, seed)
            cells.append(dict(row, seed=seed, requests=count, duration_s=data["duration"],
                              input_len_min=min(data["input_lens"]),
                              input_len_max=max(data["input_lens"])))
        ranges = {}
        for name in METRICS:
            values = [cell["metrics"][name] for cell in cells]
            ranges[name] = {"min": min(values), "median": median(values), "max": max(values)}
        groups.append(dict(concurrency=concurrency, cells=cells, summary=ranges))
    return {
        "status": "valid_synthetic_matrix",
        "run": str(root),
        "groups": groups,
        "requests": sum(3 * count for count in COUNTS.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    if args.candidate is not None and args.control.resolve() == args.candidate.resolve():
        parser.error("control and candidate must be different run directories")
    try:
        report = (summarize_control(args.control) if args.candidate is None
                  else compare(args.control, args.candidate))
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()