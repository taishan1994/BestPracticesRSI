#!/usr/bin/env python3
"""Per-matrix precision isolation for weight-only INT8(+INT4) MoE numerics.

Diagnostic only. W1 and W2 routed matrices are independently kept at the R030
INT8+INT4 encoding or reduced to INT8-only by zeroing the residual codes under
the same FP32 per-128 block scale. Shared experts stay INT8+INT4. All nine
original T=17 stress cases are evaluated under the original tolerances.

This does not pack nibbles, run a native kernel, measure performance, or make
an official or full-gate claim. The R030 driver and its parents are frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

import int8_int4_weight_only_numerics as int8_int4  # noqa: E402
import fp8_numerics as base  # noqa: E402

torch = int8_int4.torch
F = base.F

R030_SHA256 = "a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4"
REFERENCE_SHA256 = "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9"
REQUIRED_SEEDS = (42, 123, 456)
REQUIRED_STRESS_NAMES = ("nominal", "small_hidden", "large_hidden")
BLOCK = 128
RESIDUAL_BITS = 4
FULL_BYTES_PER_WEIGHT = 1.53125
HIGH_BYTES_PER_WEIGHT = 1.03125

E_COUNT, HIDDEN, INTER = 256, 4096, 2048
W1_ROUTED_ELEMENTS = E_COUNT * 2 * INTER * HIDDEN
W2_ROUTED_ELEMENTS = E_COUNT * HIDDEN * INTER
W1_SHARED_ELEMENTS = 2 * INTER * HIDDEN
W2_SHARED_ELEMENTS = HIDDEN * INTER
T1_EXPERTS = 8
FLOPS_PER_TOKEN = 9 * (4 * HIDDEN * INTER + 2 * INTER * HIDDEN)
OFFICIAL_DENOMINATOR = 500e12
R031_MEASURED_BW_GB_S = 1493.6111120664903

MODES = {
    "A_control_full_full": ("full", "full"),
    "B_w1_full_w2_high": ("full", "high"),
    "C_w1_high_w2_full": ("high", "full"),
    "D_all_high": ("high", "high"),
}
PRIMARY_MODES = ("B_w1_full_w2_high", "C_w1_high_w2_full")


def require_frozen() -> None:
    int8_int4.require_frozen_parents()
    if hashlib.sha256((TOOLS / "int8_int4_weight_only_numerics.py").read_bytes()).hexdigest() != R030_SHA256:
        raise RuntimeError("Frozen R030 numeric driver changed")
    reference = PROJECT / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/reference.py"
    if hashlib.sha256(reference.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise RuntimeError("Reference model changed")


def dequantize_mode(high: torch.Tensor, low: torch.Tensor, scales: torch.Tensor,
                    mode: str, block: int = BLOCK,
                    residual_bits: int = RESIDUAL_BITS) -> torch.Tensor:
    """Reconstruct BF16 weights, optionally dropping the residual for a matrix
    or for one half (gate/up) of a W1 expert."""
    if mode == "full":
        return int8_int4.dequantize_int8_int4_blocks_to_bf16(
            high, low, scales, block, residual_bits)
    if mode not in ("high", "gate_high", "up_high"):
        raise ValueError(f"Unknown precision mode {mode}")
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
    blocks = high.float() * scales.unsqueeze(-1)
    if mode != "high":
        if blocks.dim() != 3:
            raise ValueError("gate_high/up_high require a per-expert 3D code tensor")
        residual_scale = scales / (2.0 * levels)
        term = low.float() * residual_scale.unsqueeze(-1)
        half = blocks.shape[1] // 2
        if mode == "gate_high":
            term[:, :half, :] = 0
        else:
            term[:, half:, :] = 0
        blocks = blocks + term
    decoded = blocks.reshape(
        *high.shape[:-2], high.shape[-2] * block).to(torch.bfloat16)
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Non-finite BF16 dequantized weights")
    return decoded


def mode_bytes_per_weight(mode: str) -> float:
    if mode == "full":
        return FULL_BYTES_PER_WEIGHT
    if mode in ("high", "gate_high", "up_high"):
        return HIGH_BYTES_PER_WEIGHT
    raise ValueError(mode)


def assignment_bytes(w1_mode: str, w2_mode: str) -> int:
    """Logical routed+shared bytes; shared always keeps the residual."""
    w1_routed = W1_ROUTED_ELEMENTS * mode_bytes_per_weight(w1_mode)
    w2_routed = W2_ROUTED_ELEMENTS * mode_bytes_per_weight(w2_mode)
    shared = (W1_SHARED_ELEMENTS + W2_SHARED_ELEMENTS) * FULL_BYTES_PER_WEIGHT
    return int(round(w1_routed + w2_routed + shared))


def t1_bytes(w1_mode: str, w2_mode: str) -> int:
    routed = T1_EXPERTS * (
        (2 * INTER * HIDDEN) * mode_bytes_per_weight(w1_mode)
        + (HIDDEN * INTER) * mode_bytes_per_weight(w2_mode))
    shared = (W1_SHARED_ELEMENTS + W2_SHARED_ELEMENTS) * FULL_BYTES_PER_WEIGHT
    return int(round(routed + shared))


def projected_six_shape_gm(total_bytes: int, t1_shape_bytes: int,
                           t8192_fraction: float,
                           bandwidth_gb_s: float = R031_MEASURED_BW_GB_S) -> float:
    """Estimate the six-shape geometric mean assuming memory-bound shapes hit
    the R031 streaming bandwidth and T=8192 reaches the supplied fraction."""
    bandwidth = bandwidth_gb_s * 1e9
    fractions = []
    for tokens in (4096, 4127, 512, 1000):
        compute_ms = tokens * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
        memory_ms = total_bytes / bandwidth * 1e3
        fractions.append(compute_ms / max(compute_ms, memory_ms))
    compute_ms = 8192 * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
    memory_ms = total_bytes / bandwidth * 1e3
    fractions.append(compute_ms / max(compute_ms, memory_ms))
    fractions[-1] = t8192_fraction
    compute_ms = 1 * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
    memory_ms = t1_shape_bytes / bandwidth * 1e3
    fractions.append(compute_ms / max(compute_ms, memory_ms))
    product = 1.0
    for value in fractions:
        product *= value
    return product ** (1.0 / 6.0)


def simulate_mixed(ref, weights_q, w1_mode, w2_mode, x, ids, route_weights):
    """R030's simulation with independent W1/W2 routed precision modes."""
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
        mode = w1_mode if expert < e_count else "full"
        weight = dequantize_mode(high, low, scale, mode)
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
        mode = w2_mode if expert < e_count else "full"
        weight = dequantize_mode(high, low, scale, mode)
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
    require_frozen()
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
    reference = base.load_module("per_matrix_precision_reference", problem / "reference.py")
    metadata = base.yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = base.required_stress_cases(stress_problem_name)
    if tuple(case.name for case in stress_cases) != REQUIRED_STRESS_NAMES:
        raise RuntimeError("Per-matrix precheck requires the original three stress cases")
    base_tolerance = metadata.get("tolerance")

    mode_table = {}
    for name, (w1_mode, w2_mode) in MODES.items():
        total = assignment_bytes(w1_mode, w2_mode)
        mode_table[name] = {
            "w1_mode": w1_mode,
            "w2_mode": w2_mode,
            "bytes": total,
            "bytes_per_weight": total / (W1_ROUTED_ELEMENTS + W2_ROUTED_ELEMENTS
                                         + W1_SHARED_ELEMENTS + W2_SHARED_ELEMENTS),
            "t1_bytes": t1_bytes(w1_mode, w2_mode),
            "roofline_estimate": {
                f"t8192_{fraction:.4f}": projected_six_shape_gm(
                    total, t1_bytes(w1_mode, w2_mode), fraction)
                for fraction in (0.5416, 0.60, 0.65, 0.75, 0.826)
            },
        }

    report = {
        "device_uuid": base.UUID,
        "tokens": args.tokens,
        "seeds": args.seeds,
        "status": "running",
        "passed": False,
        "kind": "per_matrix_int8_int4_precision_isolation_simulation_only",
        "scope": "Routed W1/W2 independently INT8+INT4 or INT8-only under the same R030 FP32 per-128 block scales; shared experts remain INT8+INT4. Activations BF16, dequant BF16, FP32 accumulation simulates BF16 tensor-core math. No nibble packing, native kernel, performance, official score, or full-gate claim.",
        "native_status": "not_run",
        "activation_quantized": False,
        "quantization_block_size": BLOCK,
        "full_bytes_per_weight": FULL_BYTES_PER_WEIGHT,
        "high_bytes_per_weight": HIGH_BYTES_PER_WEIGHT,
        "modes": mode_table,
        "primary_modes": list(PRIMARY_MODES),
        "measured_stream_bandwidth_gb_s": R031_MEASURED_BW_GB_S,
        "measured_stream_bandwidth_source": "R031 stream-probe-v5 packed read/dequant, 5/5 matched-clock rounds",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "r030_script_sha256": R030_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "stress_module_sha256": hashlib.sha256(stress_module.read_bytes()).hexdigest(),
        "stress_problem_name": stress_problem_name,
        "stress_case_names": [case.name for case in stress_cases],
        "quantization": {},
        "cases": [],
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    control_passed = True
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
                w1h_r, w1l_r, w1s_r, w1_diag_r = int8_int4.quantize_int8_int4_blocks(ref.w1_routed)
                w1h_s, w1l_s, w1s_s, w1_diag_s = int8_int4.quantize_int8_int4_blocks(ref.w1_shared)
                w2h_r, w2l_r, w2s_r, w2_diag_r = int8_int4.quantize_int8_int4_blocks(ref.w2_routed)
                w2h_s, w2l_s, w2s_s, w2_diag_s = int8_int4.quantize_int8_int4_blocks(ref.w2_shared)
                w1_diag_r["max_abs_bf16_dequant_error"] = int8_int4.bf16_dequant_max_error(
                    w1h_r, w1l_r, w1s_r, ref.w1_routed)
                w1_diag_s["max_abs_bf16_dequant_error"] = int8_int4.bf16_dequant_max_error(
                    w1h_s, w1l_s, w1s_s, ref.w1_shared)
                w2_diag_r["max_abs_bf16_dequant_error"] = int8_int4.bf16_dequant_max_error(
                    w2h_r, w2l_r, w2s_r, ref.w2_routed)
                w2_diag_s["max_abs_bf16_dequant_error"] = int8_int4.bf16_dequant_max_error(
                    w2h_s, w2l_s, w2s_s, ref.w2_shared)
            report["quantization"][str(seed)] = {
                "w1_routed": w1_diag_r,
                "w1_shared": w1_diag_s,
                "w2_routed": w2_diag_r,
                "w2_shared": w2_diag_s,
            }
            weights_q = (w1h_r, w1l_r, w1s_r, w1h_s, w1l_s, w1s_s,
                         w2h_r, w2l_r, w2s_r, w2h_s, w2l_s, w2s_s)
            with torch.no_grad():
                for case in stress_cases:
                    scaled = list(inputs)
                    scale = case.input_scales.get(0, 1.0)
                    if scale != 1.0:
                        scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                    tolerance = tolerance_for_case(base_tolerance, case)
                    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
                    expected = ref(*scaled)
                    for mode_name, (w1_mode, w2_mode) in MODES.items():
                        actual = simulate_mixed(
                            ref, weights_q, w1_mode, w2_mode, *scaled)
                        passed, message = check_correctness(
                            expected.float(), actual.float(), dtype=torch.bfloat16,
                            override=tolerance)
                        difference = actual.float() - expected.float()
                        excess = (difference.abs() - actual_tolerance["atol"]
                                  - actual_tolerance["rtol"] * expected.float().abs())
                        record = {
                            "seed": seed,
                            "case": case.name,
                            "mode": mode_name,
                            "input_scale": scale,
                            "passed": bool(passed),
                            "message": message,
                            "tolerance": actual_tolerance,
                            "max_abs": float(difference.abs().max().item()),
                            "max_excess": float(excess.max().item()),
                            "bad_elements": int((excess > 0).sum().item()),
                            "finite": bool(torch.isfinite(actual).all().item()),
                        }
                        report["cases"].append(record)
                        if mode_name == "A_control_full_full" and not passed:
                            control_passed = False
                        print(json.dumps(record), flush=True)
                        save()
                    del expected
            del ref, weights_q
            for value in (w1h_r, w1l_r, w1s_r, w1h_s, w1l_s, w1s_s,
                          w2h_r, w2l_r, w2s_r, w2h_s, w2l_s, w2s_s):
                del value
            torch.cuda.empty_cache()

        expected_records = len(MODES) * len(REQUIRED_SEEDS) * len(REQUIRED_STRESS_NAMES)
        if len(report["cases"]) != expected_records:
            raise RuntimeError(
                f"Per-matrix precheck requires {expected_records} cases, got {len(report['cases'])}")
        mode_results = {}
        for mode_name in MODES:
            records = [record for record in report["cases"] if record["mode"] == mode_name]
            mode_results[mode_name] = {
                "records": len(records),
                "passed": bool(records) and all(record["passed"] for record in records),
                "max_excess": max(record["max_excess"] for record in records),
                "max_abs": max(record["max_abs"] for record in records),
                "bad_elements": sum(record["bad_elements"] for record in records),
                "failed_cases": [
                    {"seed": record["seed"], "case": record["case"]}
                    for record in records if not record["passed"]
                ],
            }
        report["mode_results"] = mode_results
        passing_primary = [name for name in PRIMARY_MODES
                           if mode_results[name]["passed"]]
        report["control_passed"] = control_passed
        report["passing_primary_modes"] = passing_primary
        if not control_passed:
            report["status"] = "failed"
            report["passed"] = False
            report["failure"] = "Control mode A failed; harness or semantic assumption invalid"
            return 1
        report["selected_mode"] = (
            min(passing_primary, key=lambda name: mode_table[name]["bytes"])
            if passing_primary else None)
        report["status"] = "completed"
        report["passed"] = bool(passing_primary)
        save()
        return 0 if report["passed"] else 1
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    raise SystemExit(main())
