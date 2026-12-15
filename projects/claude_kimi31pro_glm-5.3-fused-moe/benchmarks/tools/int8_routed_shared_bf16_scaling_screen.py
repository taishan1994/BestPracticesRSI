#!/usr/bin/env python3
"""Large-hidden scaling screen for routed INT8-only + shared BF16.

The nine-case T=17 addendum passed with a tight large_hidden margin. This probe
repeats the large_hidden stress case at official token counts to check whether
the 8-bit routed representation accumulates a bad element as the element count
grows from ~70K to ~33M.

Diagnostic only; no packing, native kernel, performance, official score, or
full-gate claim.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

import fp8_numerics as base  # noqa: E402
import int8_int4_weight_only_numerics as r030  # noqa: E402

ADDENDUM_PATH = TOOLS / "int8_routed_high_shared_bf16_numeric.py"
SPEC = importlib.util.spec_from_file_location(
    "routed_high_shared_bf16_addendum", ADDENDUM_PATH)
addendum = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(addendum)
torch = addendum.torch

R030_SHA256 = "a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4"
ADDENDUM_SHA256 = "b6b049eb4d5c7e07f7b7f96804237758673a676528f9fa9f45a4fc574a8b64b2"
REFERENCE_SHA256 = "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9"
REQUIRED_SEEDS = (42, 123, 456)
REQUIRED_TOKENS = (512, 1000, 4096, 8192)
CASE_NAME = "large_hidden"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_frozen() -> None:
    if file_sha(TOOLS / "int8_int4_weight_only_numerics.py") != R030_SHA256:
        raise RuntimeError("Frozen R030 driver changed")
    if file_sha(ADDENDUM_PATH) != ADDENDUM_SHA256:
        raise RuntimeError("Frozen routed/shared-BF16 addendum changed")
    reference = PROJECT / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/reference.py"
    if file_sha(reference) != REFERENCE_SHA256:
        raise RuntimeError("Reference model changed")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=list(REQUIRED_TOKENS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(REQUIRED_SEEDS))
    args = parser.parse_args(argv)
    require_frozen()
    if tuple(args.tokens) != REQUIRED_TOKENS:
        parser.error(f"Require exactly {REQUIRED_TOKENS}")
    if tuple(args.seeds) != REQUIRED_SEEDS:
        parser.error(f"Require exactly {REQUIRED_SEEDS}")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != base.UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    torch.set_float32_matmul_precision("highest")
    project, problem = args.project.resolve(), args.problem.resolve()
    sys.path.insert(0, str(project / "benchmarks"))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    from src.eval.numeric_stress import tolerance_for_case
    metadata = base.yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = base.required_stress_cases(stress_problem_name)
    case = next((item for item in stress_cases if item.name == CASE_NAME), None)
    if case is None:
        raise RuntimeError("large_hidden stress case missing")
    base_tolerance = metadata.get("tolerance")
    tolerance = tolerance_for_case(base_tolerance, case)
    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
    reference = base.load_module("scaling_screen_reference", problem / "reference.py")
    report = {
        "kind": "int8_routed_shared_bf16_scaling_screen",
        "scope": "Routed W1/W2 signed INT8 + per-128 FP32 scale, shared exact BF16, large_hidden at official token counts. Numeric diagnostic only; no packing, native kernel, performance, official score, or full-gate claim.",
        "device_uuid": base.UUID,
        "seeds": args.seeds,
        "tokens": args.tokens,
        "case": CASE_NAME,
        "input_scale": case.input_scales.get(0, 1.0),
        "tolerance": actual_tolerance,
        "routed_bytes_per_weight": addendum.ROUTED_BPW,
        "shared_bytes_per_weight": addendum.SHARED_BPW,
        "total_bytes": addendum.TOTAL_BYTES,
        "total_bytes_per_weight": addendum.TOTAL_BYTES / 6467616768,
        "status": "running",
        "passed": False,
        "script_sha256": file_sha(Path(__file__)),
        "r030_script_sha256": R030_SHA256,
        "addendum_script_sha256": ADDENDUM_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "cases": [],
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    all_passed = True
    try:
        for seed in args.seeds:
            reference.T = 17
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.device("cuda:0"):
                ref = reference.Model(*reference.get_init_inputs()).eval()
            with torch.no_grad():
                w1h_r, w1l_r, w1s_r, _ = r030.quantize_int8_int4_blocks(ref.w1_routed)
                w2h_r, w2l_r, w2s_r, _ = r030.quantize_int8_int4_blocks(ref.w2_routed)
            weights_q = (w1h_r, w1l_r, w1s_r, w2h_r, w2l_r, w2s_r)
            for tokens in args.tokens:
                reference.T = tokens
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                inputs = [value.cuda() for value in reference.get_inputs()]
                scaled = list(inputs)
                scale = case.input_scales.get(0, 1.0)
                if scale != 1.0:
                    scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                with torch.no_grad():
                    expected = ref(*scaled)
                    actual = addendum.simulate_routed_high_shared_bf16(
                        ref, weights_q, *scaled)
                passed, message = check_correctness(
                    expected.float(), actual.float(), dtype=torch.bfloat16,
                    override=tolerance)
                difference = actual.float() - expected.float()
                excess = (difference.abs() - actual_tolerance["atol"]
                          - actual_tolerance["rtol"] * expected.float().abs())
                record = {
                    "seed": seed,
                    "tokens": tokens,
                    "passed": bool(passed),
                    "message": message,
                    "max_abs": float(difference.abs().max().item()),
                    "max_excess": float(excess.max().item()),
                    "bad_elements": int((excess > 0).sum().item()),
                    "elements": int(expected.numel()),
                    "finite": bool(torch.isfinite(actual).all().item()),
                }
                report["cases"].append(record)
                all_passed = all_passed and passed
                print(json.dumps(record), flush=True)
                save()
                del inputs, scaled, expected, actual, difference, excess
                torch.cuda.empty_cache()
            del ref, weights_q
            for value in (w1h_r, w1l_r, w1s_r, w2h_r, w2l_r, w2s_r):
                del value
            torch.cuda.empty_cache()
        if len(report["cases"]) != len(args.seeds) * len(args.tokens):
            raise RuntimeError(
                f"Scaling screen requires {len(args.seeds) * len(args.tokens)} cases, "
                f"got {len(report['cases'])}")
        report["status"] = "completed"
        report["passed"] = all_passed
        save()
        return 0 if all_passed else 1
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    raise SystemExit(main())
