#!/usr/bin/env python3
"""R057 full-coverage W2 K halves across 1128 cooperative CTAs.

The H20 timing/reference/tolerance protocol is inherited unchanged: only the
candidate source, variant metadata and the new workspace's declared layout differ.
This shape-isolated probe never creates an official score or production candidate.
"""
"""R056 cooperative four phases with original W1 virtual-tile parallelism.

1128 resident CTAs cover all 1152 original W1 virtual tiles; only 24
CTAs execute two, followed by grid-wide finish, the original 576 W2 tiles and
fixed-order combine. The H20 timing routine and all actual weight/routing work
are retained. This remains a shape-isolated probe, not an official score.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import sys

import torch

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
import int8_rb3_packed_stream_probe as helpers  # noqa:E402

base = helpers.int8_int4.base
_EXTENSION = None
_EXTENSION_VARIANT = None
VARIANTS = {
    "mma8coopbalancedw2": (
        "t1_packed_mma_cooperative_balanced_w2_probe.cu", "t1_bf16_mma_cooperative_balanced_w2_v1",
        {"warps_per_group_matrix": 8, "threads": 256,
         "raw_outputs_per_warp": 8, "raw_outputs_per_block": 64,
         "mma_shape": [16, 8, 16], "live_a_rows": 1,
         "zero_padded_a_rows": 15, "accumulators_per_lane": 4,
         "w1_independent_fp32_accumulator_groups_per_virtual_tile": 1,
         "w1_unroll_factor": 2, "w1_half_k_virtual_splits": 2,
         "w1_partial_offset": "block_y * 9 * 4096 + global_m + 2 * lane",
         "w1_virtual_grid": [576, 2, 1], "w2_virtual_grid": [576, 2, 1],
         "cooperative_physical_grid": [1128, 1, 1],
         "grid_wide_dependency_boundaries": 3,
         "separate_finish_and_combine_kernel_launches": False,
         "w1_order": "Flattened original virtual tiles; 24 CTAs execute a second tile; original pair128 b.xy then b.zw and one FP32 chain",
         "w2_order": "Two full-coverage K1024 halves; low+high FP32 then BF16 down round-trip; original route order",
         "w1_layout": "[E/1,K/32,N/8,32,2,4] BF16-K16 fragments, 16 bytes per lane",
         "w2_layout": "[E/1,N/8,K/16,32,4] BF16 fragments unchanged",
         "fp32_partial_layout": [2, 9, 4096],
         "fp32_partial_bytes": 294912,
         "w2_fp32_partial_layout": [2, 9, 4096],
         "w2_fp32_partial_bytes": 294912, "workspace_bytes": 626688}),
}


def prepare_probe_packed_weights(probe, packed, variant):
    if variant == "mma8coopbalancedw2":
        return probe.pack_weights(*packed)
    return packed


def extension(build_dir, variant="mma8coopbalancedw2"):
    global _EXTENSION, _EXTENSION_VARIANT
    filename, name, _ = VARIANTS[variant]
    if _EXTENSION is not None and _EXTENSION_VARIANT != variant:
        raise ValueError("Run different GEMV variants in separate processes")
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        root = PROJECT.parents[1]
        Path(build_dir).mkdir(parents=True, exist_ok=True)
        _EXTENSION = load(
            name=name,
            sources=[str(TOOLS / filename)],
            build_directory=str(build_dir),
            extra_include_paths=[str(root / "third_party/cutlass-4.3.5/include")],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo"],
            verbose=True,
        )
        _EXTENSION_VARIANT = variant
    return _EXTENSION


def timed(function, flush):
    for _ in range(10):
        function()
    values = []
    for _ in range(15):
        flush.zero_()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        function()
        end.record()
        end.synchronize()
        values.append(begin.elapsed_time(end))
    return values


def stats(values):
    return {"median_ms": statistics.median(values), "min_ms": min(values),
            "max_ms": max(values), "samples": values}


def error_metrics(actual, expected, check, tolerance, effective_tolerance):
    passed, message = check(expected.float(), actual.float(), dtype=torch.bfloat16,
                            override=tolerance)
    diff = (actual.float() - expected.float()).abs()
    excess = (diff - effective_tolerance["atol"]
              - effective_tolerance["rtol"] * expected.float().abs())
    return {"passed": bool(passed), "message": message,
            "tolerance": dict(effective_tolerance),
            "max_abs_diff": float(diff.max().item()),
            "max_excess": float(excess.max().item()),
            "bad_elements": int((excess > 0).sum().item()),
            "elements": expected.numel(),
            "finite": bool(torch.isfinite(actual).all().item())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="mma8coopbalancedw2")
    args = parser.parse_args(argv)
    if args.rounds != 5:
        parser.error("Shape-isolated GEMV requires five paired rounds")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.build_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one UUID-masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != helpers.REQUIRED_GPU_UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    helpers.require_frozen()
    torch.set_float32_matmul_precision("highest")
    sys.path.insert(0, str(args.project / "benchmarks"))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    from src.eval.numeric_stress import tolerance_for_case
    metadata = base.yaml.safe_load((args.problem / "problem.yaml").read_text())
    stress_cases = base.required_stress_cases(metadata.get("name", args.problem.name))
    probe = extension(args.build_dir, args.variant)
    variant_source, _, variant_tile = VARIANTS[args.variant]
    report = {
        "variant": args.variant,
        "kind": "t1_bf16_mma_cooperative_full_w1_probe",
        "comparison_labels": {"gemv": args.variant, "c010": "unmodified C010"},
        "gate": {"numeric": "H20a",
                 "speed": "H20b",
                 "legacy_json_keys": "timing.H16_* retain shared runner key names; this record is H20, not an R047/R044 result"},
        "weight_preprocessing": {
            "performed_before_all_correctness_and_timed_calls": args.variant == "mma8coopbalancedw2",
            "scope": "deterministic weight-only BF16 fragment permutation" if args.variant == "mma8coopbalancedw2" else "C010 packed tensors",
            "source": "baseline._get_packed_weights(); separate contiguous tensors, original C010 storage retained",
            "among_timed_calls": False,
        },
        "scope": "T=1 only. All 8 selected routed experts + shared W1/W2 are computed. No native grouped candidate, full54, audit, or official score.",
        "device_uuid": helpers.REQUIRED_GPU_UUID,
        "bf16_selected_weight_bytes": 452984832,
        "streaming_reference_gib_s": 1493.6111120664903,
        "clock_locking_claimed": False,
        "source_sha256": helpers.file_sha(Path(__file__)),
        "cuda_sha256": helpers.file_sha(TOOLS / variant_source),
        "reference_sha256": helpers.REFERENCE_SHA256,
        "baseline": "C010 _ext.forward with identical packed BF16 tensors",
        "tile": variant_tile,
        "cooperative_phase_execution": {
            "w1_virtual_grid": [576, 2, 1], "w2_virtual_grid": [576, 2, 1],
            "physical_grid": [1128, 1, 1], "threads": 256,
            "one_fp32_chain_per_virtual_w1_tile": True,
            "all_w1_half_tiles_before_finish": True,
            "grid_wide_dependency_boundaries": 3,
            "partial_dtype": "float32", "partial_layout": [2, 9, 4096],
            "partial_bytes": 294912, "w2_partial_dtype": "float32",
            "w2_partial_layout": [2, 9, 4096], "w2_partial_bytes": 294912,
            "workspace_bytes": 626688,
            "finish_kernel_launch_in_timed_forward": False,
            "combine_kernel_launch_in_timed_forward": False,
            "merge_order": "W1 low plus high then BF16 gate/up; W2 low plus high then BF16 down; fixed route combine",
            "bitwise_equal_r054_or_c010_claimed": False,
        },
        "correctness_records": [],
        "timing": {},
        "status": "running",
        "passed": False,
    }
    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)
    save()
    try:
        reference_module = base.load_module("r044_reference", args.problem / "reference.py")
        reference_module.T = 1
        baseline_build = os.environ.get("KERNELBENCH_BUILD_DIR")
        if baseline_build:
            Path(baseline_build).mkdir(parents=True, exist_ok=True)
        baseline_module = base.load_module("r044_c010", args.problem / "solution.py")
        for seed in (42, 123, 456):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.device("cuda:0"):
                reference = reference_module.Model(*reference_module.get_init_inputs()).eval()
                baseline = baseline_module.Model(*reference_module.get_init_inputs()).eval()
            baseline.load_state_dict(reference.state_dict(), strict=True)
            with torch.device("cuda:0"):
                workspace = torch.empty(probe.workspace_bytes(), dtype=torch.uint8)
                packed = prepare_probe_packed_weights(probe, baseline._get_packed_weights(), args.variant)
            for case in stress_cases:
                reference_module.T = 1
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                inputs = [value.cuda() for value in reference_module.get_inputs()]
                scale = case.input_scales.get(0, 1.0)
                if scale != 1.0:
                    inputs[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                tolerance = tolerance_for_case(metadata.get("tolerance"), case)
                with torch.no_grad():
                    expected = reference(*inputs)
                    actual_baseline = baseline(*inputs)
                    actual_probe = probe.forward(*inputs, *packed, workspace)
                for name, actual in (("c010", actual_baseline), ("gemv", actual_probe)):
                    item = {"seed": seed, "case": case.name, "implementation": name}
                    item.update(error_metrics(
                        actual, expected, check_correctness, tolerance,
                        tolerance_for_dtype(torch.bfloat16, tolerance)))
                    report["correctness_records"].append(item)
                    print(json.dumps(item), flush=True)
                save()
                if not all(item["passed"] and item["finite"]
                           for item in report["correctness_records"]):
                    report["status"] = "failed_correctness"
                    save()
                    return 1
                del inputs, expected, actual_baseline, actual_probe
            del reference, baseline, packed, workspace
            gc.collect()
            torch.cuda.empty_cache()

        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        with torch.device("cuda:0"):
            baseline = baseline_module.Model(*reference_module.get_init_inputs()).eval()
            packed = prepare_probe_packed_weights(probe, baseline._get_packed_weights(), args.variant)
            workspace = torch.empty(probe.workspace_bytes(), dtype=torch.uint8)
            flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8)
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        inputs = [value.cuda() for value in reference_module.get_inputs()]
        with torch.no_grad():
            functions = {
                "c010": lambda: baseline(*inputs),
                "gemv": lambda: probe.forward(*inputs, *packed, workspace),
            }
            for name, function in functions.items():
                output = function()
                if not bool(torch.isfinite(output).all().item()):
                    raise RuntimeError(f"Non-finite timed {name} output")
            for _ in range(200):
                functions["c010"]()
                functions["gemv"]()
            torch.cuda.synchronize()
        rounds = []
        for round_index in range(args.rounds):
            before = helpers.clocks()
            measurements = {}
            for name in (("c010", "gemv") if round_index % 2 == 0 else ("gemv", "c010")):
                measurements[name] = stats(timed(functions[name], flush))
            after = helpers.clocks()
            rounds.append({"round": round_index, "before": before, "after": after,
                           "valid": before is not None and before == after,
                           "measurements": measurements})
            report["rounds"] = rounds
            save()
        valid = [item for item in rounds if item["valid"]]
        if valid:
            c010_ms = statistics.median(r["measurements"]["c010"]["median_ms"] for r in valid)
            gemv_ms = statistics.median(r["measurements"]["gemv"]["median_ms"] for r in valid)
            report["timing"] = {
                "valid_rounds": len(valid), "paired_rounds": len(rounds),
                "c010_median_ms": c010_ms, "gemv_median_ms": gemv_ms,
                "baseline_over_gemv_speedup": c010_ms / gemv_ms,
                "gemv_over_baseline_time_ratio": gemv_ms / c010_ms,
                "logical_weight_bytes_per_second": 452984832 / (gemv_ms * 1e-3),
            }
        report["timing"]["H16_numeric_passed"] = len(report["correctness_records"]) == 18 and all(
            item["passed"] and item["finite"] for item in report["correctness_records"])
        report["timing"]["H16_speed_passed"] = (
            len(valid) >= 3 and report["timing"]["gemv_over_baseline_time_ratio"] <= 0.90
            and report["timing"]["gemv_median_ms"] <= 0.35)
        report["status"] = "completed" if valid else "failed_clocks"
        report["passed"] = bool(report["timing"]["H16_numeric_passed"]
                                and report["timing"]["H16_speed_passed"])
        save()
        return 0 if report["passed"] else 1
    except BaseException as error:
        report["status"] = "error"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
