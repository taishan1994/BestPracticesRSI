#!/usr/bin/env python3
"""Extract the existing r054 CUPTI/NVTX timeline without modifying its inputs."""

import hashlib
import json
import sqlite3
import statistics
from pathlib import Path


RUN = Path(__file__).resolve().parent
DRIVER_PATH = RUN / "profile-driver-v1.json"
PROBE_PATH = RUN / "probe-build-result-v1.json"
SQLITE_PATH = RUN / "profile-v1.sqlite"
ROWS_PATH = RUN / "profile-kernel-rows-v1.json"
SUMMARY_PATH = RUN / "profile-summary-v1.json"
IMPLEMENTATIONS = ("c010", "gemv")
CUSTOM_ORDER = ("w1", "finish", "w2", "combine")
KERNEL_FIELDS = (
    "start",
    "end",
    "correlationId",
    "demangledName",
    "shortName",
    "mangledName",
    "deviceId",
    "streamId",
    "contextId",
    "gridX",
    "gridY",
    "gridZ",
    "blockX",
    "blockY",
    "blockZ",
    "registersPerThread",
    "staticSharedMemory",
    "dynamicSharedMemory",
    "localMemoryPerThread",
)
PROFILE_LOGS_AND_LAUNCHERS = (
    "profile-v1.log",
    "profile-v1.log.launcher.json",
    "profile-inspect-v1.log",
    "profile-inspect-v1.log.launcher.json",
    "profile-tools-v1.log",
    "profile-tools-v1.log.launcher.json",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def file_info(path):
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            byte_count += len(block)
            digest.update(block)
    return {
        "path": path.relative_to(RUN).as_posix(),
        "bytes": byte_count,
        "sha256": digest.hexdigest(),
    }


def expected_labels():
    return [
        f"r054_profile/{implementation}/{iteration:02d}"
        for iteration in range(15)
        for implementation in IMPLEMENTATIONS
    ]


def classify_kernel(kernel):
    demangled = str(kernel.get("demangledName") or "")
    mangled = str(kernel.get("mangledName") or "")
    patterns = (
        ("w1", "mma_kernel<(bool)1>", "mma_kernelILb1EE"),
        ("w2", "mma_kernel<(bool)0>", "mma_kernelILb0EE"),
        ("finish", "w1_finish", "w1_finishE"),
        ("combine", "combine_one", "combine_oneE"),
    )
    matches = [
        kind
        for kind, demangled_pattern, mangled_pattern in patterns
        if demangled_pattern in demangled or mangled_pattern in mangled
    ]
    require(len(matches) <= 1, f"ambiguous custom kernel name: {kernel!r}")
    return matches[0] if matches else None


def duration_stats(values):
    require(values, "cannot summarize an empty duration list")
    return {
        "count": len(values),
        "min_ns": min(values),
        "max_ns": max(values),
        "median_ns": statistics.median(values),
        "mean_ns": statistics.fmean(values),
        "sum_ns": sum(values),
    }


def verify_reports_and_hash_artifacts():
    driver = read_json(DRIVER_PATH)
    probe = read_json(PROBE_PATH)

    require(driver["labels_in_execution_order"] == expected_labels(),
            "driver labels are not the expected alternating 15+15 sequence")
    require(driver["labelled_calls_per_implementation"] == 15,
            "driver labelled call count is not 15")
    require(driver["clock_before"] == [2295, 12481],
            "unexpected clock_before in actual profile report")
    require(driver["clock_after"] == [2272, 12481],
            "unexpected clock_after in actual profile report")
    require(driver["clock_before_after_equal"] is False,
            "profile report unexpectedly claims equal clocks")
    require(driver["clock_locking_claimed"] is False,
            "profile report unexpectedly claims clock locking")
    require(driver["formal_timing_samples"] == 0,
            "profile report contains formal timing samples")
    require(driver["official_peak_fraction"] is None,
            "profile report contains an official score")
    require(driver["official_trajectory_point_added"] is False,
            "profile report added an official trajectory point")
    require(driver["hardware_counters_measured"] is False,
            "profile report claims hardware counters")
    require(probe["candidate_created"] is False,
            "probe report unexpectedly contains a candidate")
    require(probe["production_candidate_ready_for_native_validation"] is False,
            "probe report unexpectedly has a production candidate")

    shared_relative = driver["shared_object"]
    require(shared_relative == probe["probe_shared_object"],
            "driver and probe reports name different timed shared objects")
    shared_path = RUN / shared_relative
    require(shared_path.resolve().is_relative_to(RUN),
            "timed shared object resolves outside this run directory")
    shared_info = file_info(shared_path)
    require(shared_info["sha256"] == driver["shared_object_sha256"],
            "timed shared object hash differs from driver report")
    require(shared_info["sha256"] == probe["probe_shared_object_sha256"],
            "timed shared object hash differs from probe build report")
    require(shared_info["bytes"] == probe["probe_shared_object_bytes"],
            "timed shared object byte count differs from probe build report")
    shared_info["matches_driver_and_probe_build"] = True

    scope = {
        "profile_report_scope": driver["scope"],
        "performance_claim": "profile_only_not_same_clock",
        "clock_before": driver["clock_before"],
        "clock_after": driver["clock_after"],
        "clock_before_after_equal": driver["clock_before_after_equal"],
        "clock_locking_claimed": driver["clock_locking_claimed"],
        "hardware_counters_measured": False,
        "official_score": None,
        "official_trajectory_point_added": False,
        "candidate_created": False,
        "production_candidate_ready_for_native_validation": False,
        "new_formal_timing_samples": 0,
        "durations_are_formal_timing_samples": False,
        "protocol_timing_comparison": None,
        "dashboard_point_registered": False,
    }
    artifacts = {
        "raw_profile": {
            "nsys_rep": file_info(RUN / "profile-v1.nsys-rep"),
            "sqlite": file_info(SQLITE_PATH),
        },
        "profile_logs_and_launchers": {
            name: file_info(RUN / name) for name in PROFILE_LOGS_AND_LAUNCHERS
        },
        "profile_driver_report": file_info(DRIVER_PATH),
        "profile_inspection_log": file_info(RUN / "profile-inspect-v1.log"),
        "probe_build_report": file_info(PROBE_PATH),
        "timed_shared_object": shared_info,
    }
    return driver, scope, artifacts


def extract_calls():
    labels = expected_labels()
    kernel_select = ",\n            ".join(
        f'k."{field}" AS "kernel_{field}"' for field in KERNEL_FIELDS
    )
    query = f"""
        SELECT
            n.rowid AS nvtx_rowid,
            n.start AS nvtx_start,
            n.end AS nvtx_end,
            n.globalTid AS nvtx_globalTid,
            n.text AS nvtx_text,
            r.start AS runtime_start,
            r.end AS runtime_end,
            r.globalTid AS runtime_globalTid,
            r.correlationId AS runtime_correlationId,
            {kernel_select}
        FROM NVTX_EVENTS AS n
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r
          ON r.globalTid = n.globalTid
         AND r.start >= n.start
         AND r.end <= n.end
        LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k
          ON k.correlationId = r.correlationId
        WHERE n.text IS NOT NULL
        ORDER BY n.start, n.rowid, r.start, r.end, r.correlationId,
                 k.start, k.end, k.correlationId
    """

    uri = SQLITE_PATH.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        nvtx_rows = connection.execute(
            "SELECT rowid, start, end, globalTid, text "
            "FROM NVTX_EVENTS WHERE text IS NOT NULL ORDER BY start, rowid"
        ).fetchall()
        joined_rows = connection.execute(query).fetchall()
    finally:
        connection.close()

    require(len(nvtx_rows) == 30,
            f"expected 30 complete profile NVTX ranges, found {len(nvtx_rows)}")
    require([row["text"] for row in nvtx_rows] == labels,
            "database NVTX labels are not the expected alternating sequence")
    for row in nvtx_rows:
        require(row["start"] is not None and row["end"] is not None,
                f"incomplete NVTX range: {row['text']}")
        require(row["end"] >= row["start"],
                f"negative NVTX range duration: {row['text']}")
        require(row["globalTid"] is not None,
                f"missing NVTX globalTid: {row['text']}")

    calls_by_rowid = {}
    runtime_by_call = {}
    for nvtx in nvtx_rows:
        label = nvtx["text"]
        implementation = label.split("/")[1]
        iteration = int(label.rsplit("/", 1)[1])
        nvtx_rowid = nvtx["rowid"]
        calls_by_rowid[nvtx_rowid] = {
            "nvtx": {
                "rowid": nvtx_rowid,
                "start": nvtx["start"],
                "end": nvtx["end"],
                "globalTid": nvtx["globalTid"],
                "text": label,
                "duration_ns": nvtx["end"] - nvtx["start"],
            },
            "label": label,
            "implementation": implementation,
            "iteration": iteration,
            "runtime_calls": [],
        }
        runtime_by_call[nvtx_rowid] = {}

    for row in joined_rows:
        nvtx_rowid = row["nvtx_rowid"]
        call = calls_by_rowid[nvtx_rowid]
        runtime_key = (
            row["runtime_start"],
            row["runtime_end"],
            row["runtime_globalTid"],
            row["runtime_correlationId"],
        )
        runtime_map = runtime_by_call[nvtx_rowid]
        if runtime_key not in runtime_map:
            runtime = {
                "start": row["runtime_start"],
                "end": row["runtime_end"],
                "globalTid": row["runtime_globalTid"],
                "correlationId": row["runtime_correlationId"],
            }
            require(runtime["start"] is not None and runtime["end"] is not None,
                    f"incomplete runtime row in {call['label']}")
            require(runtime["end"] >= runtime["start"],
                    f"negative runtime duration in {call['label']}")
            runtime["duration_ns"] = runtime["end"] - runtime["start"]
            runtime["kernels"] = []
            runtime_map[runtime_key] = runtime
            call["runtime_calls"].append(runtime)
        runtime = runtime_map[runtime_key]

        if row["kernel_correlationId"] is None:
            continue
        kernel = {field: row[f"kernel_{field}"] for field in KERNEL_FIELDS}
        require(kernel["start"] is not None and kernel["end"] is not None,
                f"incomplete kernel row in {call['label']}")
        require(kernel["end"] >= kernel["start"],
                f"negative kernel duration in {call['label']}")
        kernel["duration_ns"] = kernel["end"] - kernel["start"]
        kernel["custom_kind"] = classify_kernel(kernel)
        runtime["kernels"].append(kernel)

    calls = [calls_by_rowid[row["rowid"]] for row in nvtx_rows]
    for call in calls:
        kernel_count = sum(
            len(runtime["kernels"]) for runtime in call["runtime_calls"]
        )
        require(kernel_count >= 1,
                f"NVTX label has no associated kernel rows: {call['label']}")
    return calls


def validate_custom_kernels(calls):
    custom_per_call = {}
    all_custom = []
    for call in calls:
        if call["implementation"] != "gemv":
            continue
        custom = [
            kernel
            for runtime in call["runtime_calls"]
            for kernel in runtime["kernels"]
            if kernel["custom_kind"] is not None
        ]
        custom.sort(key=lambda item: (item["start"], item["end"],
                                      item["correlationId"]))
        require(len(custom) == 4,
                f"{call['label']} does not contain exactly four custom kernels")
        require(tuple(kernel["custom_kind"] for kernel in custom) == CUSTOM_ORDER,
                f"unexpected custom kernel order in {call['label']}")
        for kind in CUSTOM_ORDER:
            require(sum(kernel["custom_kind"] == kind for kernel in custom) == 1,
                    f"{call['label']} does not contain exactly one {kind}")
        custom_per_call[call["label"]] = custom
        all_custom.extend(custom)
    require(len(custom_per_call) == 15, "expected 15 gemv profile iterations")
    require(len(all_custom) == 60,
            f"expected 60 gemv custom kernels, found {len(all_custom)}")
    for kind in CUSTOM_ORDER:
        require(sum(kernel["custom_kind"] == kind for kernel in all_custom) == 15,
                f"expected 15 {kind} kernels across gemv iterations")
    return custom_per_call


def summarize(calls, custom_per_call):
    per_call = []
    grouped = {implementation: [] for implementation in IMPLEMENTATIONS}
    custom_observations = {kind: [] for kind in CUSTOM_ORDER}

    for call in calls:
        kernels = [
            kernel
            for runtime in call["runtime_calls"]
            for kernel in runtime["kernels"]
        ]
        per_call.append({
            "label": call["label"],
            "implementation": call["implementation"],
            "iteration": call["iteration"],
            "nvtx": dict(call["nvtx"]),
            "runtime_call_count": len(call["runtime_calls"]),
            "runtime_durations_ns": [
                runtime["duration_ns"] for runtime in call["runtime_calls"]
            ],
            "kernel_count": len(kernels),
            "kernel_durations_ns": [kernel["duration_ns"] for kernel in kernels],
            "custom_kernel_order": [
                kernel["custom_kind"]
                for kernel in kernels
                if kernel["custom_kind"] is not None
            ],
        })
        for runtime in call["runtime_calls"]:
            runtime_source = {
                key: runtime[key]
                for key in ("start", "end", "globalTid", "correlationId",
                            "duration_ns")
            }
            for kernel in runtime["kernels"]:
                grouped[call["implementation"]].append({
                    "label": call["label"],
                    "implementation": call["implementation"],
                    "iteration": call["iteration"],
                    "nvtx_rowid": call["nvtx"]["rowid"],
                    "runtime": runtime_source,
                    "kernel": dict(kernel),
                })

    for label in expected_labels():
        if not label.startswith("r054_profile/gemv/"):
            continue
        for kernel in custom_per_call[label]:
            kind = kernel["custom_kind"]
            custom_observations[kind].append({
                "label": label,
                "iteration": int(label.rsplit("/", 1)[1]),
                "start": kernel["start"],
                "end": kernel["end"],
                "duration_ns": kernel["duration_ns"],
                "correlationId": kernel["correlationId"],
                "demangledName": kernel["demangledName"],
                "shortName": kernel["shortName"],
                "mangledName": kernel["mangledName"],
            })

    custom_statistics = {}
    for kind in CUSTOM_ORDER:
        observations = custom_observations[kind]
        custom_statistics[kind] = {
            "count": len(observations),
            "duration_statistics": duration_stats([
                observation["duration_ns"] for observation in observations
            ]),
            "per_call": observations,
        }

    return {
        "nvtx_range_count": len(calls),
        "ranges_per_implementation": {
            implementation: sum(
                call["implementation"] == implementation for call in calls
            )
            for implementation in IMPLEMENTATIONS
        },
        "per_call": per_call,
        "grouped_kernels_by_implementation": grouped,
        "custom_kernel_statistics": custom_statistics,
        "custom_kernel_total": sum(
            len(observations) for observations in custom_observations.values()
        ),
        "required_custom_order": list(CUSTOM_ORDER),
    }


def main():
    for output_path in (ROWS_PATH, SUMMARY_PATH):
        if output_path.exists():
            raise FileExistsError(f"refusing to overwrite {output_path}")

    _driver, scope, artifacts = verify_reports_and_hash_artifacts()
    calls = extract_calls()
    custom_per_call = validate_custom_kernels(calls)
    summary_body = summarize(calls, custom_per_call)
    labels = [call["label"] for call in calls]

    rows_document = {
        "schema_version": 1,
        "scope_and_limitations": scope,
        "artifacts": artifacts,
        "all_nvtx_labels": labels,
        "join": {
            "runtime": "wholly within NVTX range with identical globalTid",
            "kernels": "CUPTI_ACTIVITY_KIND_KERNEL.correlationId = runtime.correlationId",
            "kernel_row_count": sum(
                len(runtime["kernels"])
                for call in calls
                for runtime in call["runtime_calls"]
            ),
        },
        "calls": calls,
    }
    summary_document = {
        "schema_version": 1,
        "scope_and_limitations": scope,
        "artifacts": artifacts,
        "all_nvtx_labels": labels,
        **summary_body,
    }

    rows_text = json.dumps(rows_document, indent=2, ensure_ascii=False) + "\n"
    summary_text = json.dumps(summary_document, indent=2, ensure_ascii=False) + "\n"
    with ROWS_PATH.open("x", encoding="utf-8") as handle:
        handle.write(rows_text)
    with SUMMARY_PATH.open("x", encoding="utf-8") as handle:
        handle.write(summary_text)


if __name__ == "__main__":
    main()
