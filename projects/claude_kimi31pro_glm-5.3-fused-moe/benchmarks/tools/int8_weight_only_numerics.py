#!/usr/bin/env python3
"""Weight-only INT8 preflight: BF16 activations, INT8 weights dequantized to BF16.

This is a numeric diagnostic, not a kernel or performance benchmark. The
native semantics being simulated are: weights stored as signed INT8 with one
FP32 scale per 128 K elements, each weight element dequantized to BF16, the
original BF16 activations kept unquantized, and FP32 accumulation of BF16
products. Reduction order is not hardware-executed here.

Parents are frozen: the E4M3 helper and the both-operand INT8 helper must both
retain their recorded SHA256 values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import fp8_numerics as base
import int8_numerics as int8_parent

torch = int8_parent.torch
F = base.F

FP8_PARENT_SHA256 = "0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914"
INT8_PARENT_SHA256 = "019d35e788869021feaa413fcee49623be9a8beba362623817976305865323b4"
REQUIRED_SEEDS = (42, 123, 456)
REQUIRED_STRESS_NAMES = ("nominal", "small_hidden", "large_hidden")


def require_frozen_parents() -> None:
    fp8_actual = hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
    int8_actual = hashlib.sha256(Path(int8_parent.__file__).read_bytes()).hexdigest()
    if fp8_actual != FP8_PARENT_SHA256:
        raise RuntimeError("Frozen E4M3 parent changed; record a new explicit parent")
    if int8_actual != INT8_PARENT_SHA256:
        raise RuntimeError("Frozen both-operand INT8 parent changed; record a new explicit parent")


def dequantize_int8_blocks_to_bf16(encoded: torch.Tensor, scales: torch.Tensor,
                                   block: int = 128) -> torch.Tensor:
    """Reconstruct BF16 weights from signed INT8 codes and FP32 block scales."""
    if encoded.dtype != torch.int8:
        raise TypeError("Weight codes must be signed INT8")
    if scales.dtype != torch.float32:
        raise TypeError("Weight scales must be FP32")
    if encoded.shape[-1] != block:
        raise ValueError(f"Encoded last dimension {encoded.shape[-1]} is not the {block}-element block")
    expected = encoded.shape[:-1]
    if tuple(scales.shape) != expected:
        raise ValueError(f"Scale shape {tuple(scales.shape)} does not match {expected}")
    blocks = encoded.float()
    blocks.mul_(scales.unsqueeze(-1))
    decoded = blocks.reshape(
        *encoded.shape[:-2], encoded.shape[-2] * block).to(torch.bfloat16)
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Non-finite BF16 dequantized weights")
    return decoded


def bf16_dequant_max_error(encoded: torch.Tensor, scales: torch.Tensor,
                           original: torch.Tensor) -> float:
    """Max |BF16(dequant(INT8)) - original| over the leading dimension."""
    worst = 0.0
    for index in range(encoded.shape[0]):
        decoded = dequantize_int8_blocks_to_bf16(encoded[index], scales[index])
        error = (decoded.float() - original[index].float()).abs().max().item()
        worst = max(worst, float(error))
    return worst


def weight_for_expert(q_routed, s_routed, q_shared, s_shared, expert, e_count):
    if expert < e_count:
        return q_routed[expert], s_routed[expert]
    return q_shared[0], s_shared[0]


def simulate_weight_only(ref, weights_q, x, ids, route_weights):
    """BF16 activations, INT8 weights dequantized to BF16, FP32 accumulation."""
    t, e_count, top_k = x.shape[0], ref.E, ref.top_k
    token = torch.arange(t * top_k, device=x.device) // top_k
    route_x = torch.cat([x[token], x], dim=0)
    route_experts = torch.cat([
        ids.flatten(),
        torch.full((t,), e_count, dtype=ids.dtype, device=x.device),
    ])
    w1q_r, w1s_r, w1q_s, w1s_s, w2q_r, w2s_r, w2q_s, w2s_s = weights_q
    hidden = torch.empty(
        (t * (top_k + 1), ref.I), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = route_x.index_select(0, routes)
        q, s = weight_for_expert(
            w1q_r, w1s_r, w1q_s, w1s_s, expert, e_count)
        weight = dequantize_int8_blocks_to_bf16(q, s)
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
        q, s = weight_for_expert(
            w2q_r, w2s_r, w2q_s, w2s_s, expert, e_count)
        weight = dequantize_int8_blocks_to_bf16(q, s)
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
    reference = base.load_module("int8_weight_only_reference", problem / "reference.py")
    metadata = base.yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = base.required_stress_cases(stress_problem_name)
    if tuple(case.name for case in stress_cases) != REQUIRED_STRESS_NAMES:
        raise RuntimeError("Weight-only INT8 precheck requires the original three stress cases")
    base_tolerance = metadata.get("tolerance")
    report = {
        "device_uuid": base.UUID,
        "tokens": args.tokens,
        "seeds": args.seeds,
        "status": "running",
        "passed": False,
        "kind": "int8_weight_only_numeric_simulation_only",
        "scope": "Weights stored as signed INT8 per 128 K elements with FP32 scales and dequantized to BF16; activations remain the original BF16; FP32 accumulation simulates BF16 tensor-core math. No native kernel, performance, official score, or full-gate claim.",
        "native_status": "not_run",
        "activation_quantized": False,
        "weight_storage": "signed int8 codes plus FP32 scale per 128-element K block",
        "dequant_dtype": "torch.bfloat16",
        "quantization_block_size": 128,
        "signed_int8_range": [-127, 127],
        "simulation_accumulation": "FP32 matmul of exactly represented BF16 operands (weights dequantized INT8->BF16, activations original BF16); reduction order not hardware-executed",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parent_script": "int8_numerics.py",
        "parent_script_sha256": INT8_PARENT_SHA256,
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
                w1q_r, w1s_r, w1_diag_r = int8_parent.quantize_int8_blocks(ref.w1_routed)
                w1q_s, w1s_s, w1_diag_s = int8_parent.quantize_int8_blocks(ref.w1_shared)
                w1_diag_r["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w1q_r, w1s_r, ref.w1_routed)
                w1_diag_s["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w1q_s, w1s_s, ref.w1_shared)
                w2q_r, w2s_r, w2_diag_r = int8_parent.quantize_int8_blocks(ref.w2_routed)
                w2q_s, w2s_s, w2_diag_s = int8_parent.quantize_int8_blocks(ref.w2_shared)
                w2_diag_r["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w2q_r, w2s_r, ref.w2_routed)
                w2_diag_s["max_abs_bf16_dequant_error"] = bf16_dequant_max_error(
                    w2q_s, w2s_s, ref.w2_shared)
            with torch.no_grad():
                for case in stress_cases:
                    scaled = list(inputs)
                    scale = case.input_scales.get(0, 1.0)
                    if scale != 1.0:
                        scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                    tolerance = tolerance_for_case(base_tolerance, case)
                    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
                    expected = ref(*scaled)
                    actual = simulate_weight_only(
                        ref,
                        (w1q_r, w1s_r, w1q_s, w1s_s, w2q_r, w2s_r, w2q_s, w2s_s),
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
            del ref, w1q_r, w1s_r, w1q_s, w1s_s, w2q_r, w2s_r, w2q_s, w2s_s
            torch.cuda.empty_cache()
        if len(report["cases"]) != 9:
            raise RuntimeError(
                f"Weight-only INT8 precheck requires nine completed cases, got {len(report['cases'])}")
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
