"""Summarize the SPEED-Bench result without conflating service and request rates."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median


def summarize(path, concurrency, expected_prompts=880):
    data = json.loads(path.read_text())
    lengths = data["output_lens"]
    latencies = data["latencies"]
    ttfts = data["ttfts"]
    errors = data["errors"]
    # vLLM preserves --num-prompts=-1 in metadata when using the complete split.
    requested = len(lengths)
    if not all(len(values) == requested for values in (latencies, ttfts, errors)):
        raise ValueError("Per-request arrays have inconsistent lengths")
    if (data["max_concurrency"] != concurrency or requested != expected_prompts
            or data["num_prompts"] not in (-1, expected_prompts)):
        raise ValueError("Unexpected concurrency or qualitative prompt count")
    if data["completed"] + data["failed"] != requested:
        raise ValueError("Completion counts do not cover all requests")
    output_cap = 4096
    end_to_end = []
    successful_lengths = []
    decode = []
    for length, latency, ttft, error in zip(lengths, latencies, ttfts, errors):
        if error or length <= 0 or latency <= 0:
            continue
        successful_lengths.append(length)
        end_to_end.append(length / latency)
        if length > 1 and latency > ttft > 0:
            decode.append((length - 1) / (latency - ttft))

    def rate(values):
        return {"samples": len(values), "mean_tok_s": mean(values) if values else None,
                "median_tok_s": median(values) if values else None}

    successful_lengths.sort()
    token_count = len(successful_lengths)
    output_lengths = {
        "total": sum(successful_lengths),
        "max": successful_lengths[-1] if token_count else None,
        "p50": median(successful_lengths) if token_count else None,
        "p95_nearest_rank": successful_lengths[ceil(0.95 * token_count) - 1] if token_count else None,
        "count_at_cap": successful_lengths.count(output_cap),
        "count_above_cap": sum(length > output_cap for length in successful_lengths),
    }
    return {
        "concurrency": concurrency,
        "requested": requested,
        "completed": data["completed"],
        "failed": data["failed"],
        "all_requests_valid": data["completed"] == requested and data["failed"] == 0
                              and not any(errors) and len(end_to_end) == requested,
        "service_output_tok_s": data["output_throughput"],
        "output_length_tokens": output_lengths,
        "per_request_end_to_end": rate(end_to_end),
        "per_request_decode_after_first_token": rate(decode),
        "ttft_p50_ms": data["p50_ttft_ms"],
        "tpot_p50_ms": data["p50_tpot_ms"],
        "acceptance_length": data.get("spec_decode_acceptance_length"),
        "acceptance_by_position": data.get("spec_decode_per_position_acceptance_rates"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("--expected-prompts", type=int, default=880, choices=(100, 880))
    args = parser.parse_args()
    result = [
        summarize(args.run_folder / f"c{concurrency}" / "result.json", concurrency,
                  args.expected_prompts)
        for concurrency in (1, 4)
    ]
    print(json.dumps(result, indent=2, allow_nan=False))
