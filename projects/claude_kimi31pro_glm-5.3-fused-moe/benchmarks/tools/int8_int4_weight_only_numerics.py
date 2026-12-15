#!/usr/bin/env python3
"""Weight-only INT8+INT4-residual preflight: BF16 activations, BF16 dequant.

Weights are stored as a signed INT8 high part plus a packed signed INT4
residual, with one FP32 scale per 128 K elements. The residual step is
scale/(2*7), so the reconstruction step is scale/14 (about 14x finer than the
8-bit-only scheme). Activations remain the original BF16 and the dequantized
weights are rounded to BF16 before simulated BF16 tensor-core accumulation.

This is a numeric diagnostic, not a kernel or performance benchmark. The
INT4-residual packing itself is not exercised here; only its numeric effect.
Parents are frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import fp8_numerics as base
import int8_numerics as int8_parent
import int8_weight_only_numerics as weight_only

torch = int8_parent.torch
F = base.F

FP8_PARENT_SHA256 = "0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914"
INT8_PARENT_SHA256 = "019d35e788869021feaa413fcee49623be9a8beba362623817976305865323b4"
WEIGHT_ONLY_PARENT_SHA256 = "9368b206653bcc2ddaa170182ed39239f4badc6a0a0df49a54a0ebfc9003be20"
REQUIRED_SEEDS = (42, 123, 456)
REQUIRED_STRESS_NAMES = ("nominal", "small_hidden", "large_hidden")
RESIDUAL_BITS = 4
RESIDUAL_LEVELS = (1 << (RESIDUAL_BITS - 1)) - 1


def require_frozen_parents() -> None:
    checks = (
        (Path(base.__file__), FP8_PARENT_SHA256, "E4M3"),
        (Path(int8_parent.__file__), INT8_PARENT_SHA256, "both-operand INT8"),
        (Path(weight_only.__file__), WEIGHT_ONLY_PARENT_SHA256, "weight-only INT8"),
    )
    for path, expected, label in checks:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Frozen {label} parent changed; record a new explicit parent")


def quantize_int8_int4_blocks(tensor: torch.Tensor, block: int = 128,
                              residual_bits: int = RESIDUAL_BITS,
                              chunk_blocks: int = 8192):
    """Encode each last-dimension block as INT8 high + signed INT4 residual.

    Blocks are processed in chunks into preallocated outputs so the full
    FP32 copy of a multi-billion-element expert tensor is never materialized.
    """
    levels = (1 << (residual_bits - 1)) - 1
    if tensor.shape[-1] % block:
        raise ValueError(f"Last dimension {tensor.shape[-1]} is not divisible by {block}")
    flat = tensor.reshape(-1, block)
    block_count = flat.shape[0]
    block_shape = tensor.shape[:-1] + (tensor.shape[-1] // block, block)
    high = torch.empty(block_shape, dtype=torch.int8, device=tensor.device)
    low = torch.empty(block_shape, dtype=torch.int8, device=tensor.device)
    high_flat, low_flat = high.reshape(-1, block), low.reshape(-1, block)
    scales = torch.empty(
        tensor.shape[:-1] + (tensor.shape[-1] // block,),
        dtype=torch.float32, device=tensor.device)
    scales_flat = scales.reshape(-1)
    worst_error, zero_blocks = 0.0, 0
    for start in range(0, block_count, chunk_blocks):
        end = min(start + chunk_blocks, block_count)
        values = flat[start:end].float()
        if not torch.isfinite(values).all():
            raise ValueError("Quantization requires finite inputs")
        amax = values.abs().amax(dim=-1)
        zero = amax == 0
        scales_chunk = torch.where(zero, torch.ones_like(amax), amax / 127.0)
        expanded = scales_chunk.unsqueeze(-1)
        codes = (values / expanded).round().clamp(-127, 127)
        residual = values - codes * expanded
        residual_scale = scales_chunk / (2.0 * levels)
        residual_codes = (residual / residual_scale.unsqueeze(-1)).round().clamp(
            -levels, levels)
        reconstructed = codes * expanded + residual_codes * residual_scale.unsqueeze(-1)
        error = (reconstructed - values).abs().max().item()
        worst_error = max(worst_error, float(error))
        high_flat[start:end] = codes.to(torch.int8)
        low_flat[start:end] = residual_codes.to(torch.int8)
        scales_flat[start:end] = scales_chunk
        zero_blocks += int(zero.sum().item())
    if not torch.isfinite(scales).all():
        raise RuntimeError("Non-finite INT8+INT4 scales")
    diagnostics = {
        "elements": tensor.numel(),
        "blocks": block_count,
        "zero_blocks": zero_blocks,
        "max_abs_roundtrip_error": worst_error,
        "high_dtype": str(high.dtype),
        "residual_dtype": str(low.dtype),
        "scale_dtype": str(scales.dtype),
        "residual_levels": levels,
        "residual_step_ratio": 1.0 / (2.0 * levels),
        "packed_weight_bits_per_element": 8 + residual_bits,
        "scale_bytes_per_block": 4,
        "logical_bytes_per_weight": (8 + residual_bits) / 8.0 + 4.0 / block,
    }
    return high, low, scales, diagnostics


def dequantize_int8_int4_blocks_to_bf16(high: torch.Tensor, low: torch.Tensor,
                                        scales: torch.Tensor, block: int = 128,
                                        residual_bits: int = RESIDUAL_BITS) -> torch.Tensor:
    """Reconstruct BF16 weights from INT8 high, INT4 residual and FP32 scales."""
    levels = (1 << (residual_bits - 1)) - 1
    if high.dtype != torch.int8 or low.dtype != torch.int8:
        raise TypeError("High and residual codes must be signed INT8 containers")
    if scales.dtype != torch.float32:
        raise TypeError("Weight scales must be FP32")
    if high.shape[-1] != block or low.shape != high.shape:
        raise ValueError("High and residual codes must share the 128-element block shape")
    if tuple(scales.shape) != high.shape[:-1]:
        raise ValueError(f"Scale shape {tuple(scales.shape)} does not match {high.shape[:-1]}")
    if int(low.abs().max().item()) > levels:
        raise ValueError("Residual code exceeds the declared INT4 range")
    residual_scale = scales / (2.0 * levels)
    blocks = high.float() * scales.unsqueeze(-1) + low.float() * residual_scale.unsqueeze(-1)
    decoded = blocks.reshape(
        *high.shape[:-2], high.shape[-2] * block).to(torch.bfloat16)
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Non-finite BF16 dequantized weights")
    return decoded


def bf16_dequant_max_error(high, low, scales, original):
    worst = 0.0
    for index in range(high.shape[0]):
        decoded = dequantize_int8_int4_blocks_to_bf16(
            high[index], low[index], scales[index])
        error = (decoded.float() - original[index].float()).abs().max().item()
        worst = max(worst, float(error))
    return worst


def weight_for_expert(q_routed, s_routed, q_shared, s_shared, expert, e_count):
    if expert < e_count:
        return q_routed[expert], s_routed[expert]
    return q_shared[0], s_shared[0]


def simulate_weight_only_int8_int4(ref, weights_q, x, ids, route_weights):
    """BF16 activations, INT8+INT4 weights dequantized to BF16, FP32 accumulation."""
    t, e_count, top_k = x.shape[0], ref.E, ref.top_k
    token = torch.arange(t * top_k, device=x.device) // top_k
    route_x = torch.cat([x[token], x], dim=0)
    route_experts = torch.cat([
        ids.flatten(),
        torch.full((t,), e_count, dtype=ids.dtype, device=x.device),
    ])
    (w1h_r, w1l_r, w1s_r, w1h_s, w1l_s, w1s_s,
     w2h_r, w2l_r, w2s_r, w2h_s, w2l_s, w2s_s) = weights_q
    hidden = torch.empty(
        (t * (top_k + 1), ref.I), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = route_x.index_select(0, routes)
        high, low, scale = (
            (w1h_r[expert], w1l_r[expert], w1s_r[expert]) if expert < e_count
            else (w1h_s[0], w1l_s[0], w1s_s[0]))
        weight = dequantize_int8_int4_blocks_to_bf16(high, low, scale)
        accumulator = selected.float() @ weight.float().t()
        gate = accumulator[:, :ref.I].bfloat16().float()
        up = accumulator[:, ref.I:].bfloat16().float()
        hidden[routes] = (F.silu(gate) * up).bfloat16().float()
    down = torch.empty(
        (t * (top_k + 1), ref.H), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = hidden.index_select(0, routes).bfloat16()
        high, low, scale = (
            (w2h_r[expert], w2l_r[expert], w2s_r[expert]) if expert < e_count
            else (w2h_s[0], w2l_s[0], w2s_s[0]))
        weight = dequantize_int8_int4_blocks_to_bf16(high, low, scale)
        down[routes] = selected.float() @ weight.float().t()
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
    require_frozen_parents()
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
    reference = base.load_module("int8_int4_weight_only_reference", problem / "reference.py")
    metadata = base.yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = base.required_stress_cases(stress_problem_name)
    if tuple(case.name for case in stress_cases) != REQUIRED_STRESS_NAMES:
        raise RuntimeError("INT8+INT4 precheck requires the original three stress cases")
    base_tolerance = metadata.get("tolerance")
    report = {
        "device_uuid": base.UUID,
        "tokens": args.tokens,
        "seeds": args.seeds,
        "status": "running",
        "passed": False,
        "kind": "int8_int4_weight_only_numeric_simulation_only",
        "scope": "Weights stored as signed INT8 high plus signed INT4 residual with one FP32 scale per 128 K elements and dequantized to BF16; activations remain the original BF16; FP32 accumulation simulates BF16 tensor-core math. INT4 packing is not exercised; no native kernel, performance, official score, or full-gate claim.",
        "native_status": "not_run",
        "activation_quantized": False,
        "residual_bits": RESIDUAL_BITS,
        "residual_levels": RESIDUAL_LEVELS,
        "packed_weight_bits_per_element": 8 + RESIDUAL_BITS,
        "scale_bytes_per_block": 4,
        "logical_bytes_per_weight": (8 + RESIDUAL_BITS) / 8.0 + 4.0 / 128,
        "dequant_dtype": "torch.bfloat16",
        "quantization_block_size": 128,
        "simulation_accumulation": "FP32 matmul of exactly represented BF16 operands (weights dequantized INT8+INT4->BF16, activations original BF16); reduction order not hardware-executed",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parent_script": "int8_weight_only_numerics.py",
        "parent_script_sha256": WEIGHT_ONLY_PARENT_SHA256,
        "int8_parent_script_sha256": INT8_PARENT_SHA256,
        "fp8_parent_script_sha256": FP8_PARENT_SHA256,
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
            with torch.no_grad():
                w1h_r, w1l_r, w1s_r, w1_diag_r = quantize_int8_int4_blocks(ref.w1_routed)
                w1h_s, w1l_s, w1s_s, w1_diag_s = quantize_int8_int4_blocks(ref.w1_shared)
                w1_diag_r["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w1h_r, w1l_r, w1s_r, ref.w1_routed)
                w1_diag_s["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w1h_s, w1l_s, w1s_s, ref.w1_shared)
                w2h_r, w2l_r, w2s_r, w2_diag_r = quantize_int8_int4_blocks(ref.w2_routed)
                w2h_s, w2l_s, w2s_s, w2_diag_s = quantize_int8_int4_blocks(ref.w2_shared)
                w2_diag_r["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w2h_r, w2l_r, w2s_r, ref.w2_routed)
                w2_diag_s["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w2h_s, w2l_s, w2s_s, ref.w2_shared)
            with torch.no_grad():
                for case in stress_cases:
                    scaled = list(inputs)
                    scale = case.input_scales.get(0, 1.0)
                    if scale != 1.0:
                        scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                    tolerance = tolerance_for_case(base_tolerance, case)
                    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
                    expected = ref(*scaled)
                    actual = simulate_weight_only_int8_int4(
                        ref,
                        (w1h_r, w1l_r, w1s_r, w1h_s, w1l_s, w1s_s,
                         w2h_r, w2l_r, w2s_r, w2h_s, w2l_s, w2s_s),
                        *scaled)
                    passed, message = check_correctness(
                        expected.float(), actual.float(), dtype=torch.bfloat16,
                        override=tolerance)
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
                            "w1_routed": w1_diag_r,
                            "w1_shared": w1_diag_s,
                            "w2_routed": w2_diag_r,
                            "w2_shared": w2_diag_s,
                        },
                    }
                    report["cases"].append(record)
                    all_passed = all_passed and passed
                    print(json.dumps(record | {"weight_quantization": "saved_in_json"}),
                          flush=True)
                    save()
            del ref
            for value in (w1h_r, w1l_r, w1s_r, w1h_s, w1l_s, w1s_s,
                          w2h_r, w2l_r, w2s_r, w2h_s, w2l_s, w2s_s):
                del value
            torch.cuda.empty_cache()
        if len(report["cases"]) != 9:
            raise RuntimeError(
                f"INT8+INT4 precheck requires nine completed cases, got {len(report['cases'])}")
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
