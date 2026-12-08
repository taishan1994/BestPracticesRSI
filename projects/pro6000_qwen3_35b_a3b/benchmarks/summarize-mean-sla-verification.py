"""Validate and summarize the independent 8,192 vs 16,384 budget pairs."""
import argparse
import json
import runpy
from pathlib import Path
from statistics import geometric_mean


def summarize(root, allow_partial):
    comparison = runpy.run_path(str(Path(__file__).with_name("compare-mean-sla-frontiers.py")))
    validate_point = comparison["validate_point"]
    expected = json.loads((root / "initial-containers.json").read_text())
    pairs = {1: [], 1024: []}
    for seed in (1002, 1003, 1004):
        legs = [root / f"seed-{seed}" / role for role in ("control", "candidate")]
        inputs = [leg / "points/pair-points.json" for leg in legs]
        if not all(path.is_file() for path in inputs):
            if allow_partial:
                continue
            raise ValueError(f"Missing a verification leg for seed {seed}")
        for leg, identity in zip(legs, expected):
            actual = json.loads((leg / "container.json").read_text())[0]
            if any(actual[key] != identity[key] for key in ("Id", "Image", "Config")):
                raise ValueError(f"{leg}: service identity changed")
        summaries = [json.loads(path.read_text()) for path in inputs]
        if any(summary["seed"] != seed for summary in summaries):
            raise ValueError(f"Wrong seed in a verification leg for {seed}")
        for length, concurrency in ((1, 8), (1024, 47)):
            metric, latency, limit = comparison["SCENARIOS"][length]
            rows = [s["scenarios"][str(length)] for s in summaries]
            for leg, row in zip(legs, rows):
                if row["concurrency"] != concurrency:
                    raise ValueError(f"{leg}: wrong concurrency")
                validate_point(leg / "points" / f"o{length}-c{concurrency}.json",
                               row, length, latency, limit)
            old, new = rows
            pairs[length].append({"seed": seed, "control": old, "candidate": new,
                                  "throughput_ratio": new[metric] / old[metric]})
    if not pairs[1]:
        raise ValueError("No complete verification pairs")
    groups = []
    for length, rows in pairs.items():
        ratios = [row["throughput_ratio"] for row in rows]
        groups.append({
            "output_tokens": length,
            "concurrency": rows[0]["control"]["concurrency"],
            "eligible_control_pairs": sum(row["control"]["eligible"] for row in rows),
            "eligible_candidate_pairs": sum(row["candidate"]["eligible"] for row in rows),
            "geometric_mean_throughput_change_pct": 100 * (geometric_mean(ratios) - 1),
            "min_throughput_change_pct": 100 * (min(ratios) - 1),
            "max_throughput_change_pct": 100 * (max(ratios) - 1),
            "pairs": rows,
        })
    return {"completed_pairs": len(pairs[1]), "scenarios": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    try:
        result = summarize(args.root, args.allow_partial)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
