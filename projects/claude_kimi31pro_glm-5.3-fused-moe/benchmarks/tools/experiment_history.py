#!/usr/bin/env python3
"""Read launcher history without treating unfinished metadata as a live process.

Usage:
  python experiment_history.py run/pipeline.log [other.log ...]
  python experiment_history.py --output history.json run/pipeline.log

This reads logs and their optional <log>.launcher.json files only. It never
runs a child command, locks a GPU, or infers process liveness from null fields.
An output is created exclusively with 'x'; existing evidence is not replaced.
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


def _timestamp(value, field):
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO timestamp")
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return timestamp


def read_launcher(log: Path) -> dict:
    metadata_path = Path(str(log) + ".launcher.json")
    record = {
        "log": str(log),
        "metadata_path": str(metadata_path),
        "metadata_sha256": None,
        "command": None,
        "started_at": None,
        "finished_at": None,
        "exit_code": None,
        "launcher_wall_seconds": None,
        "status": "legacy_or_no_metadata",
        "liveness": "not_inferred",
    }
    if not metadata_path.is_file():
        return record
    raw = metadata_path.read_bytes()
    metadata = json.loads(raw)
    if not isinstance(metadata, dict):
        raise ValueError("launcher metadata must be a JSON object")
    declared_log = metadata.get("log")
    if not isinstance(declared_log, str) or Path(declared_log).resolve() != log.resolve():
        raise ValueError("launcher metadata does not refer to the requested log")
    record.update(
        metadata_sha256=hashlib.sha256(raw).hexdigest(),
        command=metadata.get("command"),
        started_at=metadata.get("started_at"),
        finished_at=metadata.get("finished_at"),
        exit_code=metadata.get("exit_code"),
    )
    started = _timestamp(metadata.get("started_at"), "started_at")
    finished_value = metadata.get("finished_at")
    exit_value = metadata.get("exit_code")
    if finished_value is None and exit_value is None:
        record["status"] = "unfinished_or_cancelled"
        return record
    if finished_value is None or exit_value is None:
        raise ValueError("finished_at and exit_code must either both be set or both be null")
    if isinstance(exit_value, bool) or not isinstance(exit_value, int):
        raise ValueError("exit_code must be an integer")
    finished = _timestamp(finished_value, "finished_at")
    record["launcher_wall_seconds"] = (finished - started).total_seconds()
    record["status"] = "completed"
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    for path in args.logs:
        if not path.is_file():
            parser.error(f"log is missing: {path}")
    result = {
        "schema_version": 1,
        "meaning": "Launcher wall time and child exit records, not CUDA-event timing or process liveness.",
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "records": [read_launcher(path) for path in args.logs],
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
