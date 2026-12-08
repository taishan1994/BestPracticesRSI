"""Measure the same eligible prefill and decode anchors at an independent seed."""
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int, choices=(1002, 1003, 1004))
    args = parser.parse_args()
    source = Path(__file__).with_name("mean-sla-frontier.py")
    spec = importlib.util.spec_from_file_location("mean_sla_frontier", source)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    benchmark.SEED = args.seed
    args.folder.mkdir(exist_ok=False)
    rows = {}
    for length, concurrency in ((1, 8), (1024, 47)):
        row = benchmark.measure(args.folder, length, concurrency)
        if not row["valid"]:
            raise RuntimeError(f"Invalid context, output length or cache hits for {length}/C{concurrency}")
        rows[length] = row
    result = {"seed": args.seed, "scenarios": rows}
    (args.folder / "pair-points.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
