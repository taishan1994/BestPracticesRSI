#!/usr/bin/env python3
"""Resolve CUPTI StringIds, then apply the unchanged v1 timeline validation."""

import ast
import importlib.util
import json
import sqlite3
from pathlib import Path


RUN = Path(__file__).resolve().parent
V1_PATH = RUN / "extract-timeline-v1.py"
SQLITE_PATH = RUN / "profile-v1.sqlite"
NAME_FIELDS = ("demangledName", "shortName", "mangledName")


def main():
    source = V1_PATH.read_text(encoding="utf-8")
    ast.parse(source, filename=str(V1_PATH))
    spec = importlib.util.spec_from_file_location("r054_timeline_v1", V1_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the preserved v1 parser")
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)

    # Keep the original failure and output paths untouched.  All report,
    # object-hash, NVTX/runtime/correlation, cardinality and ordering checks
    # continue to be performed by the reviewed v1 implementation.
    v1.ROWS_PATH = RUN / "profile-kernel-rows-v2.json"
    v1.SUMMARY_PATH = RUN / "profile-summary-v2.json"
    original_extract_calls = v1.extract_calls

    def extract_calls_with_resolved_names():
        calls = original_extract_calls()
        kernels = [
            kernel
            for call in calls
            for runtime in call["runtime_calls"]
            for kernel in runtime["kernels"]
        ]
        requested_ids = set()
        for kernel in kernels:
            for field in NAME_FIELDS:
                raw_id = kernel[field]
                if not isinstance(raw_id, int) or isinstance(raw_id, bool):
                    raise RuntimeError(
                        f"unexpected unresolved {field} value: {raw_id!r}"
                    )
                requested_ids.add(raw_id)

        uri = SQLITE_PATH.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            placeholders = ",".join("?" for _ in requested_ids)
            rows = connection.execute(
                f"SELECT id, value FROM StringIds WHERE id IN ({placeholders}) "
                "ORDER BY id",
                tuple(sorted(requested_ids)),
            ).fetchall()
        finally:
            connection.close()
        names = {row["id"]: row["value"] for row in rows}
        if set(names) != requested_ids:
            raise RuntimeError(
                "unresolved StringIds: "
                + json.dumps(sorted(requested_ids - set(names)))
            )
        if any(not isinstance(value, str) or not value for value in names.values()):
            raise RuntimeError("empty or non-string resolved kernel name")

        for kernel in kernels:
            for field in NAME_FIELDS:
                raw_id = kernel[field]
                kernel[field + "StringId"] = raw_id
                kernel[field] = names[raw_id]
            kernel["custom_kind"] = v1.classify_kernel(kernel)
        return calls

    v1.extract_calls = extract_calls_with_resolved_names
    v1.main()


if __name__ == "__main__":
    main()
