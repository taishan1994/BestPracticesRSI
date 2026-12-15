#!/usr/bin/env python3
"""R051: isolate W1 launch bound by timing compact no-cap, frozen compact cap6 and C010.

The primary pair preserves five two-implementation AB/BA rounds, ten warmups,
15 flushed CUDA-event samples and joint speed thresholds. A distinct C010/cap6
pair follows inside each outer clock boundary. All 300 samples and failed clock
pairs are retained. This is a T=1 shape-isolated diagnostic, not an official score.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
import t1_packed_mma_w1_compact_partial_probe as capped_driver  # noqa:E402

base = helpers.int8_int4.base
_EXTENSION = None
VARIANT = "mma8w1kcompactnocap"
CUDA_FILENAME = "t1_packed_mma_w1_ablation_probe.cu"
EXTENSION_NAME = "t1_bf16_mma_w1_nocap_v1"
CAP_MANIFEST_SHA256 = "c10455564924b3b915a1ed4de9590816a5a7e08175e6731b314953392825874e"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def extension(build_dir, variant=VARIANT):
    global _EXTENSION
    if variant != VARIANT:
        raise ValueError("This standalone build exposes only compact no-cap")
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        root = PROJECT.parents[1]
        Path(build_dir).mkdir(parents=True, exist_ok=True)
        _EXTENSION = load(name=EXTENSION_NAME, sources=[str(TOOLS / CUDA_FILENAME)],
                          build_directory=str(build_dir),
                          extra_include_paths=[str(root / "third_party/cutlass-4.3.5/include")],
                          extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=True)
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
    passed, message = check(expected.float(), actual.float(), dtype=torch.bfloat16, override=tolerance)
    diff = (actual.float() - expected.float()).abs()
    excess = diff - effective_tolerance["atol"] - effective_tolerance["rtol"] * expected.float().abs()
    return {"passed": bool(passed), "message": message, "tolerance": dict(effective_tolerance),
            "max_abs_diff": float(diff.max().item()), "max_excess": float(excess.max().item()),
            "bad_elements": int((excess > 0).sum().item()), "elements": expected.numel(),
            "finite": bool(torch.isfinite(actual).all().item())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--capped-build-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--variant", choices=(VARIANT,), default=VARIANT)
    args = parser.parse_args(argv)
    if args.rounds != 5:
        parser.error("Primary and secondary pairs each require five AB/BA rounds")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.build_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one UUID-masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != helpers.REQUIRED_GPU_UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    parent_run = PROJECT / "runs/r050-t1-mma-w1-compact-partial"
    cap_manifest = json.loads((parent_run / "evidence-manifest-v1.json").read_text())
    assert sha(parent_run / "evidence-manifest-v1.json") == CAP_MANIFEST_SHA256
    cap_source_sha = cap_manifest["source"]["hashes"]["cuda_sha256"]
    assert sha(TOOLS / capped_driver.VARIANTS["mma8w1kcompact"][0]) == cap_source_sha
    assert cap_manifest["numeric_gate"]["record_count"] == 18 and cap_manifest["numeric_gate"]["passed"]
    assert not cap_manifest["speed_gate"]["H16_speed_passed"]
    helpers.require_frozen()
    torch.set_float32_matmul_precision("highest")
    sys.path.insert(0, str(args.project / "benchmarks"))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    from src.eval.numeric_stress import tolerance_for_case
    metadata = base.yaml.safe_load((args.problem / "problem.yaml").read_text())
    stress_cases = base.required_stress_cases(metadata.get("name", args.problem.name))
    probe = extension(args.build_dir, args.variant)
    capped = capped_driver.extension(args.capped_build_dir, "mma8w1kcompact")
    nocap_resource = probe.resource_probe()
    cap_resource = capped.resource_probe()
    if len(nocap_resource) != 10 or nocap_resource[0] > 44 or nocap_resource[1] > 5:
        raise RuntimeError(f"Unexpected no-cap W1 resources: {nocap_resource}")
    if nocap_resource[2:4] != [0, 0] or nocap_resource[7:9] != [0, 0]:
        raise RuntimeError(f"No-cap local/shared admission failed: {nocap_resource}")
    if cap_resource[0:5] != [40, 6, 0, 0, 256]:
        raise RuntimeError(f"Frozen cap6 resource identity changed: {cap_resource}")
    report = {
        "variant": args.variant,
        "kind": "t1_bf16_mma_w1_launch_bound_single_variable_ablation",
        "comparison_labels": {"gemv_nocap": args.variant, "cap6": "R050 mma8w1kcompact frozen object",
                              "c010": "unmodified C010"},
        "gate": {"numeric": "H20a", "speed": "H20b",
                 "main_record_members": ["c010", "gemv_nocap"],
                 "cap6_records_and_pair": "additional same-window diagnostic, not a substitute primary candidate",
                 "legacy_json_keys": "timing.H16_* retain shared runner key names; this record is H20/H23"},
        "weight_preprocessing": {"performed_before_all_correctness_and_timed_calls": True,
                                 "scope": "one deterministic weight-only BF16 fragment permutation shared by both variants",
                                 "source": "baseline._get_packed_weights(); original C010 storage retained",
                                 "among_timed_calls": False},
        "scope": "T=1 only. Every selected routed/shared W1/W2 enters MMA. No native54/audit/official score.",
        "device_uuid": helpers.REQUIRED_GPU_UUID,
        "bf16_selected_weight_bytes": 452984832,
        "streaming_reference_gib_s": 1493.6111120664903,
        "clock_locking_claimed": False,
        "source_sha256": helpers.file_sha(Path(__file__)),
        "cuda_sha256": helpers.file_sha(TOOLS / CUDA_FILENAME),
        "cap6_source_sha256": cap_source_sha,
        "cap6_parent_manifest_sha256": CAP_MANIFEST_SHA256,
        "reference_sha256": helpers.REFERENCE_SHA256,
        "baseline": "C010 _ext.forward with identical packed BF16 tensors",
        "tile": {"warps_per_group_matrix": 8, "threads": 256, "raw_outputs_per_warp": 8,
                 "raw_outputs_per_block": 64, "mma_shape": [16, 8, 16], "live_a_rows": 1,
                 "zero_padded_a_rows": 15, "accumulators_per_lane": 4,
                 "w1_independent_fp32_accumulator_groups_per_cta": 1,
                 "w1_cross_cta_k_splits": 2, "w1_min_blocks_per_sm_compile_target": None,
                 "w1_partial_offset": "blockIdx.y * 9 * 4096 + global_m + 2 * lane",
                 "w2_min_blocks_per_sm_compile_target": None, "w1_grid": [576, 2, 1],
                 "w2_grid": [576, 1, 1], "finish_grid": [9, 1, 1],
                 "layout": "[E/1,M/8,K/16,32,4] weight-only BF16 fragments",
                 "fp32_partial_layout": [2, 9, 4096], "workspace_bytes": 405504},
        "resources": {"nocap": nocap_resource, "cap6": cap_resource},
        "correctness_records": [], "timing": {}, "status": "running", "passed": False,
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
                cap_workspace = torch.empty(probe.workspace_bytes(), dtype=torch.uint8)
                # Identical packed inputs remove pack/layout as an implementation difference.
                packed = capped.pack_weights(*baseline._get_packed_weights())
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
                    outputs = {"c010": baseline(*inputs),
                               "gemv_nocap": probe.forward(*inputs, *packed, workspace),
                               "cap6": capped.forward(*inputs, *packed, cap_workspace)}
                for name, actual in outputs.items():
                    item = {"seed": seed, "case": case.name, "implementation": name}
                    item.update(error_metrics(actual, expected, check_correctness, tolerance,
                                              tolerance_for_dtype(torch.bfloat16, tolerance)))
                    report["correctness_records"].append(item)
                    print(json.dumps(item), flush=True)
                save()
                if not all(item["passed"] and item["finite"] and item["bad_elements"] == 0
                           for item in report["correctness_records"]):
                    report["status"] = "failed_correctness"
                    save()
                    return 1
                del inputs, expected, outputs
            del reference, baseline, packed, workspace, cap_workspace
            gc.collect()
            torch.cuda.empty_cache()

        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        with torch.device("cuda:0"):
            baseline = baseline_module.Model(*reference_module.get_init_inputs()).eval()
            packed = capped.pack_weights(*baseline._get_packed_weights())
            workspace = torch.empty(probe.workspace_bytes(), dtype=torch.uint8)
            cap_workspace = torch.empty(probe.workspace_bytes(), dtype=torch.uint8)
            flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8)
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        inputs = [value.cuda() for value in reference_module.get_inputs()]
        with torch.no_grad():
            functions = {"c010": lambda: baseline(*inputs),
                         "gemv_nocap": lambda: probe.forward(*inputs, *packed, workspace),
                         "cap6": lambda: capped.forward(*inputs, *packed, cap_workspace)}
            for name, function in functions.items():
                output = function()
                if not bool(torch.isfinite(output).all().item()):
                    raise RuntimeError(f"Non-finite timed {name} output")
            for _ in range(200):
                for function in functions.values():
                    function()
            torch.cuda.synchronize()
        rounds = []
        for round_index in range(args.rounds):
            outer_before = helpers.clocks()
            main_order = [("c010", "gemv_nocap") if round_index % 2 == 0
                          else ("gemv_nocap", "c010")]
            diagnostics_order = [("c010", "cap6") if round_index % 2 == 0
                                 else ("cap6", "c010")]
            pair_records = {}
            for pair_name, order in (("main", main_order), ("cap6_diagnostic", diagnostics_order)):
                before = helpers.clocks()
                measurements = {name: stats(timed(functions[name], flush)) for name in order}
                after = helpers.clocks()
                pair_records[pair_name] = {"order": order, "before": before, "after": after,
                                           "valid": before is not None and before == after,
                                           "measurements": measurements}
            outer_after = helpers.clocks()
            joint_valid = (outer_before is not None and outer_before == outer_after
                           and all(pair["valid"] and pair["before"] == outer_before
                                   for pair in pair_records.values()))
            rounds.append({"round": round_index, "outer_before": outer_before, "outer_after": outer_after,
                           "joint_valid": joint_valid, "pairs": pair_records})
            report["rounds"] = rounds
            save()
        valid = [item for item in rounds if item["pairs"]["main"]["valid"]]
        joint_valid = [item for item in rounds if item["joint_valid"]]
        report["timing"]["retained_samples"] = 300
        report["timing"]["primary_paired_samples"] = 150
        report["timing"]["cap6_paired_samples"] = 150
        report["timing"]["joint_valid_rounds"] = len(joint_valid)
        report["timing"]["joint_causal_inference_allowed"] = len(joint_valid) >= 3
        if valid:
            main_ms = {name: statistics.median(r["pairs"]["main"]["measurements"][name]["median_ms"]
                                               for r in valid) for name in ("c010", "gemv_nocap")}
            report["timing"].update({
                "valid_rounds": len(valid), "paired_rounds": len(rounds),
                "c010_median_ms": main_ms["c010"], "gemv_median_ms": main_ms["gemv_nocap"],
                "nocap_median_ms": main_ms["gemv_nocap"],
                "baseline_over_gemv_speedup": main_ms["c010"] / main_ms["gemv_nocap"],
                "gemv_over_baseline_time_ratio": main_ms["gemv_nocap"] / main_ms["c010"],
                "logical_weight_bytes_per_second": 452984832 / (main_ms["gemv_nocap"] * 1e-3),
                "logical_bytes_per_second_not_measured_dram_bandwidth": True,
            })
        if joint_valid:
            joint_stats = {}
            for pair_name, names, candidate in (("main", ("c010", "gemv_nocap"), "gemv_nocap"),
                                                 ("cap6_diagnostic", ("c010", "cap6"), "cap6")):
                medians = {name: statistics.median(r["pairs"][pair_name]["measurements"][name]["median_ms"]
                                                   for r in joint_valid) for name in names}
                joint_stats[pair_name] = {"medians": medians,
                                          "candidate_over_c010": medians[candidate] / medians["c010"],
                                          "clock_groups": [[r["outer_before"], r["outer_after"]] for r in joint_valid]}
            joint_stats["nocap_over_cap6_ratio_of_C010_normalized_ratios"] = (
                joint_stats["main"]["candidate_over_c010"]
                / joint_stats["cap6_diagnostic"]["candidate_over_c010"])
            joint_stats["scope"] = "Only joint-same-boundary rounds; not single-clock proof if the listed clock groups differ across rounds"
            report["timing"]["joint_same_window_comparison"] = joint_stats
        main_records = [item for item in report["correctness_records"]
                        if item["implementation"] in ("c010", "gemv_nocap")]
        report["timing"]["H16_numeric_passed"] = (
            len(main_records) == 18 and len(report["correctness_records"]) == 27
            and all(item["passed"] and item["finite"] and item["bad_elements"] == 0
                    for item in report["correctness_records"]))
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
