#!/usr/bin/env python3
"""INT8 numeric diagnostic for 128-block scaling, not an INT8 kernel benchmark.

Algorithm parent: fp8_numerics.py at FP8_PARENT_SHA256 below.
Only the numeric encoding, rounding, dtype checks and fail-closed seeds differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import fp8_numerics as base

torch = base.torch
F = base.F
PARENT_HASH_MISMATCH_MESSAGE = "The frozen E4M3 parent script no longer matches its recorded hash; review and record a new explicit parent before using this diagnostic"
FP8_PARENT_SHA256 = "0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914"
REQUIRED_SEEDS = (42, 123, 456)
REQUIRED_STRESS_NAMES = ("nominal", "small_hidden", "large_hidden")


def require_frozen_parent() -> None:
    actual = hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    if actual != FP8_PARENT_SHA256:
        raise RuntimeError(PARENT_HASH_MISMATCH_MESSAGE)


def quantize_int8_blocks(tensor: torch.Tensor, block: int = 128):
    """Symmetrically encode each last-dimension block as signed INT8."""
    if tensor.shape[-1] % block:
        raise ValueError(f"Last dimension {tensor.shape[-1]} is not divisible by {block}")
    blocks = tensor.float().reshape(*tensor.shape[:-1], -1, block)
    if not torch.isfinite(blocks).all():
        raise ValueError("INT8 quantization requires finite inputs")
    amax = blocks.abs().amax(dim=-1)
    zero = amax == 0
    scales = torch.where(zero, torch.ones_like(amax), amax / 127.0)
    expanded = scales.unsqueeze(-1)
    encoded = (blocks / expanded).round().clamp(-127, 127).to(torch.int8)
    decoded = encoded.float()
    decoded.mul_(expanded)
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Non-finite dequantized INT8 values")
    decoded.sub_(blocks).abs_()
    diagnostics = {
        "elements": tensor.numel(),
        "blocks": scales.numel(),
        "zero_blocks": int(zero.sum().item()),
        "max_abs_roundtrip_error": float(decoded.max().item()),
        "encoded_dtype": str(encoded.dtype),
        "scale_dtype": str(scales.dtype),
    }
    return encoded, scales, diagnostics


def integer_block_scaled_matmul(x_q, x_scales, weight_q, weight_scales):
    """Use FP32 simulation of exact integer codes, not a native INT8 GEMM."""
    if x_q.dtype != torch.int8 or weight_q.dtype != torch.int8:
        raise TypeError("Both block-scaled operands must already be signed INT8")
    if x_scales.dtype != torch.float32 or weight_scales.dtype != torch.float32:
        raise TypeError("Block scales must be FP32")
    return base.block_scaled_matmul(x_q, x_scales, weight_q, weight_scales)


def simulate_int8(ref, weights_q, x, ids, route_weights):
    """Match the R026 routing and epilogue; differ only in quantized codes."""
    t, e_count, top_k = x.shape[0], ref.E, ref.top_k
    token = torch.arange(t * top_k, device=x.device) // top_k
    route_x = torch.cat([x[token], x], dim=0)
    route_experts = torch.cat([
        ids.flatten(),
        torch.full((t,), e_count, dtype=ids.dtype, device=x.device),
    ])
    w1q, w1s, w2q, w2s = weights_q
    hidden = torch.empty(
        (t * (top_k + 1), ref.I), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = route_x.index_select(0, routes)
        xq, xs, _ = quantize_int8_blocks(selected)
        accumulator = integer_block_scaled_matmul(xq, xs, w1q[expert], w1s[expert])
        gate = accumulator[:, :ref.I].bfloat16().float()
        up = accumulator[:, ref.I:].bfloat16().float()
        hidden[routes] = (F.silu(gate) * up).bfloat16().float()
    down = torch.empty(
        (t * (top_k + 1), ref.H), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = hidden.index_select(0, routes)
        xq, xs, _ = quantize_int8_blocks(selected)
        down[routes] = integer_block_scaled_matmul(xq, xs, w2q[expert], w2s[expert])
    out = torch.zeros((t, ref.H), dtype=torch.float32, device=x.device)
    for expert in range(e_count):
        token_idx, k_idx = (ids == expert).nonzero(as_tuple=True)
        if token_idx.numel() == 0:
            continue
        routes = token_idx * top_k + k_idx
        weights = route_weights[token_idx, k_idx].float().unsqueeze(1)
        out.index_add_(0, token_idx, down[routes] * weights)
    out.add_(down[t * top_k:])
    return out.bfloat16()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=17)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(REQUIRED_SEEDS))
    args = parser.parse_args(argv)
    require_frozen_parent()
    if args.tokens <= 0:
        parser.error("--tokens must be positive")
    if tuple(args.seeds) != REQUIRED_SEEDS:
        parser.error(f"Refusing partial or permuted seeds; require exactly {REQUIRED_SEEDS}")
    project, problem = args.project.resolve(), args.problem.resolve()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != base.UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    torch.set_float32_matmul_precision("highest")
    sys.path.insert(0, str(project / "benchmarks"))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    from src.eval.numeric_stress import tolerance_for_case
    stress_module = project / "benchmarks/src/eval/numeric_stress.py"
    reference = base.load_module("int8_numerics_reference", problem / "reference.py")
    metadata = base.yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = base.required_stress_cases(stress_problem_name)
    if tuple(case.name for case in stress_cases) != REQUIRED_STRESS_NAMES:
        raise RuntimeError("INT8 precheck requires the original three stress cases")
    base_tolerance = metadata.get("tolerance")
    report = {
        "device_uuid": base.UUID,
        "tokens": args.tokens,
        "seeds": args.seeds,
        "status": "running",
        "passed": False,
        "kind": "int8_numeric_simulation_only",
        "scope": "Both operands quantized to signed INT8 per 128 K elements with FP32 scales. FP32 block products simulate integer codes; no native INT8 GEMM, performance, official score, or full-gate claim.",
        "native_status": "not_run",
        "quantization_block_size": 128,
        "signed_int8_range": [-127, 127],
        "integer_block_dot_bound": 127 * 127 * 128,
        "simulation_accumulation": "FP32 products of exactly represented INT8-valued codes and FP32 scale combination with highest matmul precision; mathematical INT32 per-block dot bound checked, not hardware-executed here",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parent_script": "fp8_numerics.py",
        "parent_script_sha256": FP8_PARENT_SHA256,
        "stress_module_sha256": hashlib.sha256(stress_module.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256((problem / "reference.py").read_bytes()).hexdigest(),
        "stress_problem_name": stress_problem_name,
        "stress_case_names": [case.name for case in stress_cases],
        "cases": [],
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    all_passed = True
    try:
        for seed in args.seeds:
            reference.T = args.tokens
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.device("cuda:0"):
                ref = reference.Model(*reference.get_init_inputs()).eval()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            inputs = [value.cuda() for value in reference.get_inputs()]
            w1 = torch.cat([ref.w1_routed, ref.w1_shared]).detach()
            with torch.no_grad():
                w1q, w1s, w1_diagnostics = quantize_int8_blocks(w1)
            del w1
            w2 = torch.cat([ref.w2_routed, ref.w2_shared]).detach()
            with torch.no_grad():
                w2q, w2s, w2_diagnostics = quantize_int8_blocks(w2)
            del w2
            with torch.no_grad():
                for case in stress_cases:
                    scaled = list(inputs)
                    scale = case.input_scales.get(0, 1.0)
                    if scale != 1.0:
                        scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                    tolerance = tolerance_for_case(base_tolerance, case)
                    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
                    expected = ref(*scaled)
                    actual = simulate_int8(ref, (w1q, w1s, w2q, w2s), *scaled)
                    passed, message = check_correctness(
                        expected.float(), actual.float(), dtype=torch.bfloat16, override=tolerance)
                    difference = actual.float() - expected.float()
                    excess = (difference.abs() - actual_tolerance["atol"]
                              - actual_tolerance["rtol"] * expected.float().abs())
                    record = {
                        "seed": seed,
                        "case": case.name,
                        "input_scale": scale,
                        "passed": bool(passed),
                        "message": message,
                        "tolerance": actual_tolerance,
                        "max_abs": float(difference.abs().max().item()),
                        "max_excess": float(excess.max().item()),
                        "bad_elements": int((excess > 0).sum().item()),
                        "finite": bool(torch.isfinite(actual).all().item()),
                        "weight_quantization": {
                            "w1": w1_diagnostics, "w2": w2_diagnostics,
                        },
                    }
                    report["cases"].append(record)
                    all_passed = all_passed and passed
                    print(json.dumps(record | {"weight_quantization": "saved_in_json"}), flush=True)
                    save()
            del ref, w1q, w1s, w2q, w2s
            torch.cuda.empty_cache()
        if len(report["cases"]) != 9:
            raise RuntimeError(f"INT8 precheck requires nine completed cases, got {len(report['cases'])}")
        report["status"] = "completed"
        report["passed"] = all_passed
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        save()
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
