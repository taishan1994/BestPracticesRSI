#!/usr/bin/env python3
"""Diagnostic NSYS/NCU phase driver for the exact R048 source, not a candidate score.

Only repeated profile-phase calls carry NVTX ranges. The source and packed
weights are identical to probe-v1, route/input generation follows reference.
Ten warmup calls and ten profile calls each flush 128MiB L2 first. Counter/tool
settings may perturb time; no result here supersedes the frozen five-pair H20b.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import t1_packed_mma_w1_split_probe as probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--baseline-build", type=Path, required=True)
    parser.add_argument("--probe-build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assertion_paths = [args.baseline_build / "glm52_moe_c010_device_groups_lda.so",
                       args.probe_build / "t1_bf16_mma_w1_split_v1.so"]
    assert all(path.exists() for path in assertion_paths), "Use the frozen built R048 main probe pair"
    assert not args.output.exists(), "Refusing to overwrite diagnostic raw data"
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one UUID-masked GPU")
    if str(torch.cuda.get_device_properties(0).uuid) != probe.helpers.REQUIRED_GPU_UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    probe.helpers.require_frozen()
    ext = probe.extension(args.probe_build, "mma8w1ksplit2")
    sys.path.insert(0, str(TOOLS.parent))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    base = probe.base
    reference = base.load_module("r048_profile_reference", args.problem / "reference.py")
    reference.T = 1
    baseline_module = base.load_module("r048_profile_c010", args.problem / "solution.py")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    with torch.device("cuda:0"):
        baseline = baseline_module.Model(*reference.get_init_inputs()).eval()
        original_packed = baseline._get_packed_weights()
        packed = probe.prepare_probe_packed_weights(ext, original_packed, "mma8w1ksplit2")
        workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)
        flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    inputs = [value.cuda() for value in reference.get_inputs()]
    assert "KERNELBENCH_BUILD_DIR" in __import__("os").environ
    report = {
        "scope": "diagnostic phase profiling only, not H20b timing or an official score",
        "mode": "nsys/ncu; settings may perturb duration, never combine with the five formal pairs",
        "probe_source_sha256": probe.helpers.file_sha(TOOLS / "t1_packed_mma_w1_split_probe.cu"),
        "probe_driver_sha256": probe.helpers.file_sha(TOOLS / "t1_packed_mma_w1_split_probe.py"),
        "profile_driver_sha256": probe.helpers.file_sha(Path(__file__)),
        "device_uuid": probe.helpers.REQUIRED_GPU_UUID,
        "input_seed": 2026,
        "warmup_calls": 10,
        "profile_calls": 10,
        "l2_flush_bytes": 128 * 1024 * 1024,
        "weight_preprocessing_outside_forward": True,
        "status": "initialized",
        "phase_samples": [],
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    assert report["probe_source_sha256"] == "823d117555f7d0b041426ffdfa957f8bb029538f66d86a3564322061eef2a67e"
    assert report["probe_driver_sha256"] == "9812010f0669071a8acfd7d69b110f2988ac73bafb340f43354610cda3f2e567"
    with torch.no_grad():
        flush.zero_()
        expected = baseline(*inputs)
        actual = ext.forward(*inputs, *packed, workspace)
    metadata = base.yaml.safe_load((args.problem / "problem.yaml").read_text())
    report["guard"] = probe.error_metrics(actual, expected, check_correctness,
                                         metadata["tolerance"],
                                         tolerance_for_dtype(torch.bfloat16, metadata["tolerance"]))
    report["bitwise_equal_c010"] = bool(torch.equal(actual, expected))
    report["bitwise_equality_informational_only"] = True
    assert report["guard"]["passed"] and report["guard"]["finite"]
    for _ in range(10):
        flush.zero_()
        with torch.no_grad():
            actual = ext.forward(*inputs, *packed, workspace)
    torch.cuda.synchronize()
    report["status"] = "profile_calls"
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    torch.cuda.profiler.start()
    try:
        with torch.no_grad():
            for index in range(10):
                flush.zero_()
                before = probe.helpers.clocks()
                with torch.cuda.nvtx.range("r048-forward"):
                    actual = ext.forward(*inputs, *packed, workspace)
                torch.cuda.synchronize()
                after = probe.helpers.clocks()
                report["phase_samples"].append({"index": index, "before": before, "after": after})
                del actual
    finally:
        torch.cuda.profiler.stop()
    report["status"] = "completed"
    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
