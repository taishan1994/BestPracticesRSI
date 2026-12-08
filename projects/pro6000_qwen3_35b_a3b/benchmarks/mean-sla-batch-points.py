"""Screen a larger batch token budget at fixed points from the MTP3 baseline."""
import json
import runpy
import sys
from pathlib import Path


# Prefill peak and last eligible concurrency, plus two eligible decode anchors.
POINTS = {1: (2, 8), 1024: (32, 47)}


def main(folder):
    measure = runpy.run_path(str(Path(__file__).with_name("mean-sla-frontier.py")))["measure"]
    folder.mkdir(exist_ok=False)
    report = {}
    for output_tokens, concurrencies in POINTS.items():
        rows = []
        for concurrency in concurrencies:
            row = measure(folder, output_tokens, concurrency)
            if not row["valid"]:
                raise RuntimeError(f"Invalid length or cache hits at output={output_tokens} C{concurrency}")
            rows.append(row)
        report[output_tokens] = rows
        (folder / "matched-points.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
