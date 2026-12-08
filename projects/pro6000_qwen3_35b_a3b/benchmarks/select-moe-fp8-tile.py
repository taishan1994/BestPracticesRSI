"""Identify a numerically valid 256-row tile for a subsequent service screen."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

CONFIG_NAME = (
    "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,"
    "dtype=fp8_w8a8,block_shape=[128,128].json"
)
CONFIG_HASH = "2e50377b5472825ba41d4c3470e83f0970aae26ec41d90bbc315875c21869530"
ROUTING = ("uniform", "biased")
PROJECTIONS = ("up", "down")


def validated_cases(rows, source):
    points = {}
    for row in rows:
        tokens, routing, projection = row["tokens"], row["routing"], row["projection"]
        index = tokens, routing, projection
        if index in points:
            raise ValueError(f"Repeated point {index}")
        samples = {entry["variant"]: entry for entry in row["cases"]}
        if len(samples) != len(row["cases"]):
            raise ValueError(f"Repeated variant at {index}")
        if samples["reference"]["config"] != source[str(tokens)]:
            raise ValueError(f"Reference launch changed at {index}")
        if any(not math.isfinite(v["kernel_median_ms"]) or v["kernel_median_ms"] <= 0 for v in samples.values()):
            raise ValueError(f"Invalid timing at {index}")
        points[index] = samples
    if points.keys() != {(n, r, p) for n in (64, 256) for r in ROUTING for p in PROJECTIONS}:
        raise ValueError("Expected both projections and routing laws at 64 and 256 rows")
    return points


def rank(points, config):
    dominant = {(r, p): points[256, r, p] for r in ROUTING for p in PROJECTIONS}
    variants = set.intersection(*(set(s) for s in dominant.values())) - {"reference"}
    results = []
    for variant in sorted(variants):
        choices = [s[variant]["config"] for s in dominant.values()]
        chosen = choices[0]
        if any(c != chosen for c in choices) or chosen.keys() != config.keys():
            raise ValueError(f"Variant {variant} changed definition per shape")
        differences = [k for k in config if chosen[k] != config[k]]
        if len(differences) != 1:
            raise ValueError(f"Variant {variant} does not isolate one launch parameter")
        by_route = {}
        for routing in ROUTING:
            original, modified = [
                sum(dominant[routing, projection][name]["kernel_median_ms"] for projection in PROJECTIONS)
                for name in ("reference", variant)
            ]
            by_route[routing] = 100 * (1 - modified / original)
        results.append({"variant": variant, "parameter": differences[0], "config": chosen,
                        "kernel_time_reduction_pct": by_route})
    return sorted(results, key=lambda r: (
        -min(r["kernel_time_reduction_pct"].values()),
        -mean(r["kernel_time_reduction_pct"].values()),
        r["variant"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("microbench", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    original = args.reference.read_bytes()
    if sha256(original).hexdigest() != CONFIG_HASH:
        raise ValueError("Reference JSON does not match the fixed image")
    source = json.loads(original)
    raw = args.microbench.read_bytes()
    records = validated_cases(json.loads(raw)["results"], source)
    ranked = rank(records, source["256"])
    winner = ranked[0] if ranked and min(ranked[0]["kernel_time_reduction_pct"].values()) > 0 else None
    args.output_dir.mkdir(exist_ok=False)
    if winner:
        candidate = {**source, "256": winner["config"]}
        text = json.dumps(candidate, indent=2) + "\n"
        (args.output_dir / CONFIG_NAME).write_text(text)
        winner["config_sha256"] = sha256(text.encode()).hexdigest()
    record = {"source_sha256": CONFIG_HASH, "microbench_sha256": sha256(raw).hexdigest(),
              "selected_for_service_screen": winner, "ranked": ranked}
    (args.output_dir / "selection.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
