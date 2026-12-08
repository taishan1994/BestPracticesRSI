"""Summarize the nine frozen vLLM runs and flag invalid workload samples."""
import argparse
import csv
import json
from pathlib import Path


def summarize(root):
    for concurrency, requested in ((1, 50), (4, 100), (8, 100)):
        for run in (1, 2, 3):
            path = root / f"c{concurrency}-run{run}" / "result.json"
            seed = 20261206 + run
            row = dict(concurrency=concurrency, run=run, requested=requested, seed=seed)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                completed = data["completed"]
                lengths = data["output_lens"]
                row.update(
                    completed=completed, failed=requested - completed,
                    duration_s=data["duration"], output_tok_s=data["output_throughput"],
                    input_len_min=min(data["input_lens"]), input_len_max=max(data["input_lens"]),
                )
                for metric in ("ttft", "tpot", "itl"):
                    for percentile in (50, 95, 99):
                        key = f"p{percentile}_{metric}_ms"
                        row[key] = data[key]
                if (completed != requested or lengths != [256] * requested
                        or data["max_concurrency"] != concurrency
                        or str(data["workload_seed"]) != str(seed)
                        or any(data["errors"])):
                    row["status"] = "invalid"
                else:
                    row["status"] = "valid"
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row.update(status="incomplete", diagnostic=str(exc))
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.run_dir))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    valid = sum(row["status"] == "valid" for row in rows)
    print(f"{valid}/{len(rows)} runs matched the frozen output and completion checks")
    raise SystemExit(0 if valid == len(rows) else 1)