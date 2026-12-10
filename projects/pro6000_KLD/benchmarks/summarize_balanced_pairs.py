"""Validate and summarize the two timing orders in each balanced replay."""
import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import median


def summarize(path, reference, candidate):
    report = json.loads(path.read_text(encoding="utf-8"))
    names = {reference, candidate}
    preparation = report["preparation_order"]
    if len(preparation) != 2 or set(preparation) != names:
        raise ValueError(f"Unexpected preparation order in {path}: {preparation}")
    windows = report["paired_absolute_latency"]
    if [(w["ctx"], w["steps"]) for w in windows] != [(2048, 32), (8192, 16), (16384, 16)]:
        raise ValueError(f"Unexpected timing windows in {path}")

    rows = []
    for window in windows:
        seed_orders = defaultdict(Counter)
        ratios = defaultdict(list)
        paired_by_seed = defaultdict(list)
        for sample in window["samples"]:
            order = sample["order"]
            if len(order) != 2 or set(order) != names:
                raise ValueError(f"Unexpected timing order in {path}: {order}")
            first = order[0]
            seed = sample["seed"]
            ref_ms, test_ms = (sample[name]["event_ms"] for name in (reference, candidate))
            if not all(isfinite(ms) and ms > 0 for ms in (ref_ms, test_ms)):
                raise ValueError(f"Invalid latency in {path}: {ref_ms}, {test_ms}")
            change_pct = 100 * (test_ms/ref_ms - 1)
            ratios[first].append(change_pct)
            paired_by_seed[seed].append(change_pct)
            seed_orders[seed][first] += 1
        if len(seed_orders) < 2 or any(counts != Counter(names) for counts in seed_orders.values()):
            raise ValueError(f"Unbalanced timing orders at {window['ctx']} in {path}")
        seed_means = [(values[0] + values[1])/2 for values in paired_by_seed.values()]
        rows.append(dict(context=window["ctx"], steps=window["steps"], seeds=len(seed_orders),
                         candidate_delta_pct=round(median(seed_means), 3),
                         reference_first_pct=round(median(ratios[reference]), 3),
                         candidate_first_pct=round(median(ratios[candidate]), 3),
                         seeds_faster=sum(delta < 0 for delta in seed_means)))
    return dict(run=path.parent.name, preparation_order=preparation, reference=reference,
                candidate=candidate, windows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path,args.reference,args.candidate) for path in args.reports], indent=2))


if __name__ == "__main__":
    main()
