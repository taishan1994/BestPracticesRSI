"""Recompute public FlashStates aggregate rows; stdlib only, no network or GPU."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    raw = (root / "flashstates-k31-sweep.json").read_bytes()
    provenance = json.loads((root / "metrics-provenance.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != provenance["sha256"]:
        raise ValueError("Public metric dataset hash changed")
    rows = json.loads(raw)
    expected = {(engine, count) for engine in ("official", "flashstate") for count in range(24, 53, 4)}
    indexed = {(row["engine"], row["sessions"]): row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("Expected exactly one row for each engine/session point")
    result = []
    for count in range(24, 53, 4):
        base, candidate = indexed["official", count], indexed["flashstate", count]
        result.append({
            "sessions": count,
            "official_output_tps_per_gpu": base["output_tpm_per_gpu"] / 60,
            "flashstate_output_tps_per_gpu": candidate["output_tpm_per_gpu"] / 60,
            "output_ratio": candidate["output_tpm_per_gpu"] / base["output_tpm_per_gpu"],
            "official_ttft_p90_s": base["ttft_p90_s"],
            "flashstate_ttft_p90_s": candidate["ttft_p90_s"],
            "ttft_p90_ratio": candidate["ttft_p90_s"] / base["ttft_p90_s"],
        })
    print(json.dumps({"source_sha256": provenance["sha256"], "scope": "Author aggregate rows; not independent GPU reproduction", "points": result}, indent=2))


if __name__ == "__main__":
    main()
