"""Measure and summarize independent FP32/BF16 GDN decode pairs."""

import argparse
import importlib.util
import json
import runpy
from pathlib import Path
from statistics import geometric_mean


SEEDS = (1014, 1015, 1016)
CONCURRENCIES = (64, 66)
OUTPUT_TOKENS = 1024
HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(folder, seed):
    spec = importlib.util.spec_from_file_location("mean_sla_frontier", HERE / "mean-sla-frontier.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    benchmark.SEED = seed
    folder.mkdir()
    points = CONCURRENCIES if seed != 1015 else tuple(reversed(CONCURRENCIES))
    for concurrency in points:
        row = benchmark.measure(folder, OUTPUT_TOKENS, concurrency)
        if not row["valid"]:
            raise ValueError(f"Invalid lengths, cache or errors at seed {seed}, C{concurrency}")
    (folder / "seed.json").write_text(json.dumps({"seed": seed}) + "\n", encoding="utf-8")


def summarize(root, allow_partial):
    validation = runpy.run_path(str(HERE / "compare-mean-sla-frontiers.py"))
    configs = read_json(root / "initial-containers.json")
    pairs = {concurrency: [] for concurrency in CONCURRENCIES}
    for seed in SEEDS:
        legs = [root / f"seed-{seed}" / role for role in ("control", "candidate")]
        if not all((leg / "points/seed.json").is_file() for leg in legs):
            if allow_partial:
                continue
            raise ValueError(f"Missing a complete pair for seed {seed}")
        for leg, expected in zip(legs, configs, strict=True):
            actual, = read_json(leg / "container.json")
            if any(actual[key] != expected[key] for key in ("Id", "Image", "Config", "Mounts")):
                raise ValueError(f"Service identity changed: {leg}")
            if read_json(leg / "points/seed.json")["seed"] != seed:
                raise ValueError(f"Wrong workload seed: {leg}")
        for concurrency in CONCURRENCIES:
            paths = [leg / "points" / f"o{OUTPUT_TOKENS}-c{concurrency}.json" for leg in legs]
            old, new = (read_json(path)["metrics"] for path in paths)
            for path, row in zip(paths, (old, new), strict=True):
                if row["concurrency"] != concurrency:
                    raise ValueError(f"Wrong measured concurrency: {path}")
                validation["validate_point"](path, row, OUTPUT_TOKENS, "mean_tpot_ms", 30)
            pairs[concurrency].append({"seed": seed, "control": old, "candidate": new,
                                       "throughput_ratio": new["output_tok_s"] / old["output_tok_s"]})
    if not pairs[CONCURRENCIES[0]]:
        raise ValueError("No complete service verification pairs")
    scenarios = []
    for concurrency, rows in pairs.items():
        ratios = [row["throughput_ratio"] for row in rows]
        scenarios.append({"output_tokens": OUTPUT_TOKENS, "concurrency": concurrency,
                          "eligible_control_pairs": sum(row["control"]["eligible"] for row in rows),
                          "eligible_candidate_pairs": sum(row["candidate"]["eligible"] for row in rows),
                          "geometric_mean_throughput_change_pct": 100 * (geometric_mean(ratios) - 1),
                          "min_throughput_change_pct": 100 * (min(ratios) - 1),
                          "max_throughput_change_pct": 100 * (max(ratios) - 1), "pairs": rows})
    return {"completed_pairs": len(pairs[CONCURRENCIES[0]]), "scenarios": scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("measure")
    run.add_argument("folder", type=Path)
    run.add_argument("seed", type=int, choices=SEEDS)
    summary = sub.add_parser("summarize")
    summary.add_argument("root", type=Path)
    summary.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.command == "measure":
        measure(args.folder, args.seed)
    else:
        print(json.dumps(summarize(args.root, args.allow_partial), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
