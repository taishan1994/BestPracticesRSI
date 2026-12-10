"""Check the actual Nsight kernel trace against the decode replay windows."""
import argparse
import csv
import json
from pathlib import Path
import re


def audit(log, packed_last_window, frozen_windows=False, geometry=False):
    lines = log.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("Start (ns),Duration (ns),"))
    end = next((i for i in range(header+1, len(lines)) if not lines[i].strip()), len(lines))
    rows = list(csv.DictReader(lines[header:end]))
    windows = [{"context": context, "steps": steps,
                "kernel": "kld_decode_packed" if packed_last_window and context == 16384 else "kld_decode"}
               for context, steps in ((2048, 32 if frozen_windows else 16), (8192, 16), (16384, 16))]
    expected = [window["kernel"] for window in windows for _ in range(window["steps"])]
    names = []
    for row in rows:
        match = re.search(r"\b(kld_decode(?:_packed)?)\(", row["Name"])
        names.append(match[1] if match else row["Name"])
    if names != expected:
        raise ValueError(f"Expected {len(expected)} one-launch steps in replay order. Observed {names}")
    if geometry:
        start = 0
        for window in windows:
            end = start + window["steps"]
            dimensions = {tuple(int(row[f"{prefix}{axis}"]) for prefix in ("Grd", "Blk") for axis in "XYZ")
                          for row in rows[start:end]}
            if len(dimensions) != 1:
                raise ValueError(f"Launch dimensions changed within context {window['context']}: {dimensions}")
            (dimensions_for_window,) = dimensions
            window.update(grid=dimensions_for_window[:3], block=dimensions_for_window[3:])
            start = end
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--packed-last-window", action="store_true")
    parser.add_argument("--frozen-windows", action="store_true")
    parser.add_argument("--geometry", action="store_true",
                        help="Check and report the actual grid and block dimensions per window")
    args = parser.parse_args()
    print(json.dumps(audit(args.profile, args.packed_last_window, args.frozen_windows, args.geometry), indent=2))


if __name__ == "__main__":
    main()
