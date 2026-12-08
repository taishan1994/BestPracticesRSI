"""Measure a fixed-length dynamic MTP pair and verify its draft-token schedule."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import runpy
from urllib.request import urlopen

SEED = 1012
POINTS = (64, 66)
SOURCE = Path(__file__).parent
VERIFY = runpy.run_path(str(SOURCE / "compare-mean-sla-frontiers.py"))
SPEC = re.compile(r'^vllm:(spec_decode_num_(?:verified|accepted)_tokens_per_pos)_total'
                  r'\{[^}\n]*\bposition="(\d+)"[^}\n]*\} ([0-9.eE+-]+)$', re.MULTILINE)


def counters():
    with urlopen("http://127.0.0.1:18000/metrics", timeout=5) as reply:
        text = reply.read().decode()
    values = {}
    for key, pos, count in SPEC.findall(text):
        slot = values.setdefault(pos, {})
        field = "verified" if "verified" in key else "accepted"
        slot[field] = slot.get(field, 0) + int(float(count))
    return values


def delta(before, after):
    out = {}
    for pos, counts in after.items():
        row = {key: value - before.get(pos, {}).get(key, 0) for key, value in counts.items()}
        if not 0 <= row.get("accepted", 0) <= row["verified"]:
            raise ValueError("Speculative counters are inconsistent")
        out[pos] = row
    if not out["0"]["verified"]:
        raise ValueError("Expected verified draft tokens in the measurement")
    return out


def measure(folder, role):
    spec = importlib.util.spec_from_file_location("mean_sla_frontier", SOURCE / "mean-sla-frontier.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    benchmark.SEED = SEED
    rows = []
    for c in POINTS:
        before = counters()
        row = benchmark.measure(folder, 1024, c)
        after = counters()
        VERIFY["validate_point"](folder / f"o1024-c{c}.json", row, 1024, "mean_tpot_ms", 30)
        spec_delta = delta(before, after)
        rows.append({"metrics": row, "spec_delta_including_warmup": spec_delta})
        print(json.dumps({"role": role, "concurrency": c, "draft_tokens_by_position": spec_delta}), flush=True)
    (folder / "checked.json").write_text(json.dumps({"seed": SEED, "rows": rows}, indent=2) + "\n")


def report(root):
    by_side = {}
    telemetry = {}
    for side in ("control", "candidate"):
        folder = root / side / "points"
        checked = json.loads((folder / "checked.json").read_text())
        if checked["seed"] != SEED:
            raise ValueError("Runtime pair seed mismatch")
        by_side[side] = {}
        telemetry[side] = {}
        for record in checked["rows"]:
            row = record["metrics"]
            c = row["concurrency"]
            VERIFY["validate_point"](folder / f"o1024-c{c}.json", row, 1024, "mean_tpot_ms", 30)
            by_side[side][c] = row
            counts = record["spec_delta_including_warmup"]
            telemetry[side][c] = counts.get("2", {}).get("verified", 0) / counts["0"]["verified"]
        if set(by_side[side]) != set(POINTS) or len(checked["rows"]) != len(POINTS):
            raise ValueError("Expected both concurrency points")
    if not all(telemetry["candidate"][c] < telemetry["control"][c] for c in POINTS):
        raise ValueError("The candidate did not reduce third-position verification")
    rows = VERIFY["matched_points"](by_side["control"], by_side["candidate"], "output_tok_s", "mean_tpot_ms")
    result = {"seed": SEED, "input_tokens": 8192, "output_tokens": 1024, "matched_concurrency": rows,
              "third_to_first_verification_ratio_including_warmup": telemetry}
    (root / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("control", "candidate", "report"))
    args = parser.parse_args()
    if args.mode == "report":
        report(args.folder)
    else:
        measure(args.folder, args.mode)


if __name__ == "__main__":
    main()
