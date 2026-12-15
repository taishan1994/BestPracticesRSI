#!/usr/bin/env python3
"""Numeric preflight: routed W1/W2 INT8-only, shared W1/W2 exact BF16.

R032/audit-v2 isolated R029's failure to the shared expert. This addendum
tests the candidate's likely representation: routed weights keep the R030
INT8 high part and per-128 FP32 scale with the residual dropped; shared
weights stay in their original BF16 form.

Diagnostic only. No packing, native kernel, performance, official score, or
full-gate claim.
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

import fp8_numerics as base  # noqa: E402
import int8_int4_weight_only_numerics as r030  # noqa: E402
import int8_int4_mixed_weight_only_numerics as mixed  # noqa: E402

torch = mixed.torch
F = base.F
R030_SHA256 = "a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4"
R032_SHA256 = "a8d5ee1c4af2c62769426f71d8c4f62390a6ca697c3df7776b35a146644bd835"
REFERENCE_SHA256 = "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9"
REQUIRED_SEEDS = (42, 123, 456)
REQUIRED_STRESS_NAMES = ("nominal", "small_hidden", "large_hidden")
ROUTED_BPW = 1.03125
SHARED_BPW = 2.0
E_COUNT, HIDDEN, INTER = 256, 4096, 2048
W1_ROUTED_ELEMENTS = E_COUNT * 2 * INTER * HIDDEN
W2_ROUTED_ELEMENTS = E_COUNT * HIDDEN * INTER
W1_SHARED_ELEMENTS = 2 * INTER * HIDDEN
W2_SHARED_ELEMENTS = HIDDEN * INTER
T1_EXPERTS = 8
FLOPS_PER_TOKEN = 9 * (4 * HIDDEN * INTER + 2 * INTER * HIDDEN)
OFFICIAL_DENOMINATOR = 500e12
R031_MEASURED_BW_GB_S = 1493.6111120664903
TOTAL_BYTES = int(round(
    (W1_ROUTED_ELEMENTS + W2_ROUTED_ELEMENTS) * ROUTED_BPW
    + (W1_SHARED_ELEMENTS + W2_SHARED_ELEMENTS) * SHARED_BPW))
T1_SHAPE_BYTES = int(round(
    T1_EXPERTS * (2 * INTER * HIDDEN + HIDDEN * INTER) * ROUTED_BPW
    + (W1_SHARED_ELEMENTS + W2_SHARED_ELEMENTS) * SHARED_BPW))


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_frozen() -> None:
    checks = (
        (TOOLS / "int8_int4_weight_only_numerics.py", R030_SHA256, "R030"),
        (TOOLS / "int8_int4_mixed_weight_only_numerics.py", R032_SHA256, "R032"),
    )
    for path, expected, label in checks:
        if file_sha(path) != expected:
            raise RuntimeError(f"Frozen {label} driver changed")
    reference = PROJECT / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/reference.py"
    if file_sha(reference) != REFERENCE_SHA256:
        raise RuntimeError("Reference model changed")


def projected_gm(t8192_fraction: float,
                 bandwidth_gb_s: float = R031_MEASURED_BW_GB_S) -> float:
    bandwidth = bandwidth_gb_s * 1e9
    fractions = []
    for tokens in (4096, 4127, 512, 1000):
        compute_ms = tokens * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
        memory_ms = TOTAL_BYTES / bandwidth * 1e3
        fractions.append(compute_ms / max(compute_ms, memory_ms))
    compute_ms = 8192 * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
    memory_ms = TOTAL_BYTES / bandwidth * 1e3
    fractions.append(t8192_fraction)
    compute_ms = 1 * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
    memory_ms = T1_SHAPE_BYTES / bandwidth * 1e3
    fractions.append(compute_ms / max(compute_ms, memory_ms))
    product = 1.0
    for value in fractions:
        product *= value
    return product ** (1.0 / 6.0)


def simulate_routed_high_shared_bf16(ref, weights_q, x, ids, route_weights):
    t, e_count, top_k = x.shape[0], ref.E, ref.top_k
    token = torch.arange(t * top_k, device=x.device) // top_k
    route_x = torch.cat([x[token], x], dim=0)
    route_experts = torch.cat([
        ids.flatten(),
        torch.full((t,), e_count, dtype=ids.dtype, device=x.device),
    ])
    w1h_r, w1l_r, w1s_r, w2h_r, w2l_r, w2s_r = weights_q
    hidden = torch.empty(
        (t * (top_k + 1), ref.I), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = route_x.index_select(0, routes)
        if expert < e_count:
            weight = mixed.dequantize_mode(
                w1h_r[expert], w1l_r[expert], w1s_r[expert], "high")
        else:
            weight = ref.w1_shared[0].bfloat16()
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
        if expert < e_count:
            weight = mixed.dequantize_mode(
                w2h_r[expert], w2l_r[expert], w2s_r[expert], "high")
        else:
            weight = ref.w2_shared[0].bfloat16()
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
    reference = base.load_module("routed_high_shared_bf16_reference", problem / "reference.py")
    metadata = base.yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = base.required_stress_cases(stress_problem_name)
    if tuple(case.name for case in stress_cases) != REQUIRED_STRESS_NAMES:
        raise RuntimeError("Addendum requires the original three stress cases")
    base_tolerance = metadata.get("tolerance")
    report = {
        "kind": "int8_routed_shared_bf16_numeric_simulation_only",
        "scope": "Routed W1/W2 signed INT8 with one FP32 scale per 128 K elements, residual dropped; shared W1/W2 exact BF16. Activations BF16, FP32 accumulation simulates BF16 tensor-core math. No packing, native kernel, performance, official score, or full-gate claim.",
        "device_uuid": base.UUID,
        "tokens": args.tokens,
        "seeds": args.seeds,
        "status": "running",
        "passed": False,
        "activation_quantized": False,
        "routed_bytes_per_weight": ROUTED_BPW,
        "shared_bytes_per_weight": SHARED_BPW,
        "total_bytes": TOTAL_BYTES,
        "total_bytes_per_weight": TOTAL_BYTES / (
            W1_ROUTED_ELEMENTS + W2_ROUTED_ELEMENTS
            + W1_SHARED_ELEMENTS + W2_SHARED_ELEMENTS),
        "t1_shape_bytes": T1_SHAPE_BYTES,
        "roofline_estimate": {
            f"t8192_{fraction:.4f}": projected_gm(fraction)
            for fraction in (0.5416, 0.60, 0.65, 0.75)
        },
        "script_sha256": file_sha(Path(__file__)),
        "r030_script_sha256": R030_SHA256,
        "r032_script_sha256": R032_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "stress_module_sha256": file_sha(stress_module),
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
                w1h_r, w1l_r, w1s_r, _ = r030.quantize_int8_int4_blocks(ref.w1_routed)
                w2h_r, w2l_r, w2s_r, _ = r030.quantize_int8_int4_blocks(ref.w2_routed)
            weights_q = (w1h_r, w1l_r, w1s_r, w2h_r, w2l_r, w2s_r)
            with torch.no_grad():
                for case in stress_cases:
                    scaled = list(inputs)
                    scale = case.input_scales.get(0, 1.0)
                    if scale != 1.0:
                        scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                    tolerance = tolerance_for_case(base_tolerance, case)
                    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
                    expected = ref(*scaled)
                    actual = simulate_routed_high_shared_bf16(
                        ref, weights_q, *scaled)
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
                    }
                    report["cases"].append(record)
                    all_passed = all_passed and passed
                    print(json.dumps(record), flush=True)
                    save()
                    del expected
            del ref, weights_q
            for value in (w1h_r, w1l_r, w1s_r, w2h_r, w2l_r, w2s_r):
                del value
            torch.cuda.empty_cache()
        if len(report["cases"]) != 9:
            raise RuntimeError(
                f"Addendum requires nine completed cases, got {len(report['cases'])}")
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
