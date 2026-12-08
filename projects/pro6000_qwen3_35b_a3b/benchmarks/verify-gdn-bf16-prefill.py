"""Measure and summarize matching fixed-length Prefill pairs."""

import argparse
import importlib.util
import json
import runpy
from pathlib import Path
from statistics import geometric_mean


SEEDS = (1014, 1015, 1016)
HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(folder, seed):
    spec = importlib.util.spec_from_file_location("mean_sla_frontier", HERE / "mean-sla-frontier.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    benchmark.SEED = seed
    row = benchmark.measure(folder, 1, 8)
    if not row["valid"]:
        raise ValueError(f"Invalid Prefill length, cache or errors at seed {seed}")
    (folder / "seed.json").write_text(json.dumps({"seed": seed}) + "\n", encoding="utf-8")


def summarize(root, through_seed):
    validate = runpy.run_path(str(HERE / "compare-mean-sla-frontiers.py"))["validate_point"]
    designs = read_json(root / "initial-containers.json")
    pairs = []
    for seed in SEEDS[:SEEDS.index(through_seed) + 1]:
        rows = {}
        for role, expected in zip(("control", "candidate"), designs, strict=True):
            leg = root / f"seed-{seed}" / role
            live, = read_json(leg / "container.json")
            if any(live[key] != expected[key] for key in ("Id", "Image", "Config", "Mounts")):
                raise ValueError(f"Service identity changed in {leg}")
            if read_json(leg / "seed.json")["seed"] != seed:
                raise ValueError(f"Wrong Prefill seed in {leg}")
            path = leg / "o1-c8.json"
            row = read_json(path)["metrics"]
            if row["concurrency"] != 8:
                raise ValueError(f"Wrong Prefill concurrency in {leg}")
            validate(path, row, 1, "mean_ttft_ms", 2000)
            rows[role] = row
        ratio = rows["candidate"]["input_tok_s"] / rows["control"]["input_tok_s"]
        pairs.append({"seed": seed, **rows, "throughput_ratio": ratio})
    ratios = [pair["throughput_ratio"] for pair in pairs]
    return {
        "concurrency": 8,
        "output_tokens": 1,
        "completed_pairs": len(pairs),
        "eligible_control_pairs": sum(pair["control"]["eligible"] for pair in pairs),
        "eligible_candidate_pairs": sum(pair["candidate"]["eligible"] for pair in pairs),
        "geometric_mean_throughput_change_pct": 100 * (geometric_mean(ratios) - 1),
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure")
    run.add_argument("folder", type=Path)
    run.add_argument("seed", type=int, choices=SEEDS)
    report = commands.add_parser("summarize")
    report.add_argument("root", type=Path)
    report.add_argument("--through-seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    if args.command == "measure":
        measure(args.folder, args.seed)
    else:
        print(json.dumps(summarize(args.root, args.through_seed), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
