#!/usr/bin/env python3
"""Full official 54-combination numeric gate for 3-bit W1 residual schemes.

Six official shapes x three seeds x three stress cases, with exact BF16 shared
weights. Compares W1 3-bit residual + W2 high (1.284 B/weight) against W1
3-bit + W2 2-bit residual (1.367 B/weight). Reports both the reference- and
solution-magnitude tolerance margins.

Diagnostic only; no packing, native kernel, performance, official score, or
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
OFFICIAL_SHAPES = (4096, 4127, 1, 8192, 512, 1000)
MODES = {
    "w1_rb3_w2_high": (3, 0),
    "w1_rb3_w2_rb2": (3, 2),
}
E_COUNT, HIDDEN, INTER = 256, 4096, 2048
W1_ROUTED_ELEMENTS = E_COUNT * 2 * INTER * HIDDEN
W2_ROUTED_ELEMENTS = E_COUNT * HIDDEN * INTER
SHARED_ELEMENTS = 3 * INTER * HIDDEN
T1_EXPERTS = 8
FLOPS_PER_TOKEN = 9 * (4 * HIDDEN * INTER + 2 * INTER * HIDDEN)
OFFICIAL_DENOMINATOR = 500e12
R031_MEASURED_BW_GB_S = 1493.6111120664903


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_frozen() -> None:
    if file_sha(TOOLS / "int8_int4_weight_only_numerics.py") != R030_SHA256:
        raise RuntimeError("Frozen R030 driver changed")
    if file_sha(TOOLS / "int8_int4_mixed_weight_only_numerics.py") != R032_SHA256:
        raise RuntimeError("Frozen R032 driver changed")
    reference = PROJECT / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/reference.py"
    if file_sha(reference) != REFERENCE_SHA256:
        raise RuntimeError("Reference model changed")


def bytes_per_weight(residual_bits: int) -> float:
    if residual_bits == 0:
        return 1.03125
    return 1.0 + residual_bits / 8.0 + 4.0 / 128.0


def assignment_bytes(w1_rb: int, w2_rb: int) -> int:
    return int(round(
        W1_ROUTED_ELEMENTS * bytes_per_weight(w1_rb)
        + W2_ROUTED_ELEMENTS * bytes_per_weight(w2_rb)
        + SHARED_ELEMENTS * 2.0))


def t1_bytes(w1_rb: int, w2_rb: int) -> int:
    return int(round(
        T1_EXPERTS * ((2 * INTER * HIDDEN) * bytes_per_weight(w1_rb)
                      + (HIDDEN * INTER) * bytes_per_weight(w2_rb))
        + SHARED_ELEMENTS * 2.0))


def projected_gm(total_bytes: int, t1_shape_bytes: int, t8192_fraction: float,
                 bandwidth_gb_s: float = R031_MEASURED_BW_GB_S) -> float:
    bandwidth = bandwidth_gb_s * 1e9
    fractions = []
    for tokens in (4096, 4127, 512, 1000):
        compute_ms = tokens * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
        memory_ms = total_bytes / bandwidth * 1e3
        fractions.append(compute_ms / max(compute_ms, memory_ms))
    fractions.append(t8192_fraction)
    compute_ms = 1 * FLOPS_PER_TOKEN / OFFICIAL_DENOMINATOR * 1e3
    memory_ms = t1_shape_bytes / bandwidth * 1e3
    fractions.append(compute_ms / max(compute_ms, memory_ms))
    product = 1.0
    for value in fractions:
        product *= value
    return product ** (1.0 / 6.0)


def simulate_modes(ref, weights_q, w1_rb, w2_rb, x, ids, route_weights):
    t, e_count, top_k = x.shape[0], ref.E, ref.top_k
    token = torch.arange(t * top_k, device=x.device) // top_k
    route_x = torch.cat([x[token], x], dim=0)
    route_experts = torch.cat([
        ids.flatten(),
        torch.full((t,), e_count, dtype=ids.dtype, device=x.device),
    ])
    w1h_r, w1l_r, w1s_r, w2h_r, w2l_r, w2s_r = weights_q
    w1_mode = "high" if w1_rb == 0 else "full"
    w2_mode = "high" if w2_rb == 0 else "full"
    hidden = torch.empty(
        (t * (top_k + 1), ref.I), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = route_x.index_select(0, routes)
        if expert < e_count:
            weight = mixed.dequantize_mode(
                w1h_r[expert], w1l_r[expert], w1s_r[expert], w1_mode,
                residual_bits=max(w1_rb, 2))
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
                w2h_r[expert], w2l_r[expert], w2s_r[expert], w2_mode,
                residual_bits=max(w2_rb, 2))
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
    parser.add_argument("--seeds", type=int, nargs="+", default=list(REQUIRED_SEEDS))
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    args = parser.parse_args(argv)
    require_frozen()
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
    if tuple(case.name for case in stress_cases) != REQUIRED_STRESS_NAMES:
        raise RuntimeError("Suite requires the original three stress cases")
    base_tolerance = metadata.get("tolerance")
    reference = base.load_module("residual_bits_official_suite_reference",
                                 problem / "reference.py")

    mode_table = {}
    for name in args.modes:
        w1_rb, w2_rb = MODES[name]
        total = assignment_bytes(w1_rb, w2_rb)
        mode_table[name] = {
            "w1_residual_bits": w1_rb,
            "w2_residual_bits": w2_rb,
            "w1_mode": "high" if w1_rb == 0 else "full",
            "w2_mode": "high" if w2_rb == 0 else "full",
            "shared_mode": "bf16_exact",
            "w1_bytes_per_weight": bytes_per_weight(w1_rb),
            "w2_bytes_per_weight": bytes_per_weight(w2_rb),
            "bytes": total,
            "bytes_per_weight": total / (
                W1_ROUTED_ELEMENTS + W2_ROUTED_ELEMENTS + SHARED_ELEMENTS),
            "t1_bytes": t1_bytes(w1_rb, w2_rb),
            "roofline_estimate": {
                f"t8192_{fraction:.4f}": projected_gm(
                    total, t1_bytes(w1_rb, w2_rb), fraction)
                for fraction in (0.5416, 0.60, 0.65, 0.75, 0.826)
            },
        }
    report = {
        "kind": "int8_int4_residual_bits_official_54_numeric_suite",
        "scope": "Full official 6-shape x 3-seed x 3-stress-case numeric suite for W1 3-bit residual schemes with exact BF16 shared weights. Diagnostic only; no packing, native kernel, performance, official score, or full-gate claim.",
        "device_uuid": base.UUID,
        "seeds": args.seeds,
        "shapes": list(OFFICIAL_SHAPES),
        "stress_cases": [case.name for case in stress_cases],
        "modes": mode_table,
        "status": "running",
        "passed": False,
        "script_sha256": file_sha(Path(__file__)),
        "r030_script_sha256": R030_SHA256,
        "r032_script_sha256": R032_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "cases": [],
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    try:
        for seed in args.seeds:
            reference.T = 17
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.device("cuda:0"):
                ref = reference.Model(*reference.get_init_inputs()).eval()
            with torch.no_grad():
                w1h, w1l, w1s, _ = r030.quantize_int8_int4_blocks(
                    ref.w1_routed, residual_bits=3)
                w2h, w2l, w2s, _ = r030.quantize_int8_int4_blocks(
                    ref.w2_routed, residual_bits=2)
            weights_q = (w1h, w1l, w1s, w2h, w2l, w2s)
            for tokens in OFFICIAL_SHAPES:
                reference.T = tokens
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                inputs = [value.cuda() for value in reference.get_inputs()]
                for case in stress_cases:
                    scaled = list(inputs)
                    scale = case.input_scales.get(0, 1.0)
                    if scale != 1.0:
                        scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                    tolerance = tolerance_for_case(base_tolerance, case)
                    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
                    with torch.no_grad():
                        expected = ref(*scaled)
                        for mode_name in args.modes:
                            w1_rb, w2_rb = MODES[mode_name]
                            actual = simulate_modes(
                                ref, weights_q, w1_rb, w2_rb, *scaled)
                            passed, message = check_correctness(
                                expected.float(), actual.float(),
                                dtype=torch.bfloat16, override=tolerance)
                            difference = actual.float() - expected.float()
                            ref_excess = (difference.abs()
                                          - actual_tolerance["atol"]
                                          - actual_tolerance["rtol"]
                                          * expected.float().abs())
                            official_excess = (difference.abs()
                                               - actual_tolerance["atol"]
                                               - actual_tolerance["rtol"]
                                               * actual.float().abs())
                            record = {
                                "seed": seed,
                                "tokens": tokens,
                                "case": case.name,
                                "input_scale": scale,
                                "mode": mode_name,
                                "passed": bool(passed),
                                "message": message,
                                "max_abs": float(difference.abs().max().item()),
                                "max_excess_ref": float(ref_excess.max().item()),
                                "bad_ref": int((ref_excess > 0).sum().item()),
                                "max_excess_official": float(
                                    official_excess.max().item()),
                                "bad_official": int((official_excess > 0).sum().item()),
                                "elements": int(expected.numel()),
                                "finite": bool(torch.isfinite(actual).all().item()),
                            }
                            report["cases"].append(record)
                            print(json.dumps(record), flush=True)
                            save()
                            del actual, difference, ref_excess, official_excess
                        del expected
                    torch.cuda.empty_cache()
                del inputs, scaled
                torch.cuda.empty_cache()
            del ref, weights_q
            for value in (w1h, w1l, w1s, w2h, w2l, w2s):
                del value
            torch.cuda.empty_cache()
        expected_records = (len(args.modes) * len(args.seeds)
                            * len(OFFICIAL_SHAPES) * len(stress_cases))
        if len(report["cases"]) != expected_records:
            raise RuntimeError(
                f"Suite requires {expected_records} cases, got {len(report['cases'])}")
        mode_results = {}
        for mode_name in args.modes:
            records = [item for item in report["cases"] if item["mode"] == mode_name]
            mode_results[mode_name] = {
                "records": len(records),
                "passed": bool(records) and all(item["passed"] for item in records),
                "total_bad_official": sum(item["bad_official"] for item in records),
                "min_max_excess_official": min(
                    item["max_excess_official"] for item in records),
                "max_max_excess_official": max(
                    item["max_excess_official"] for item in records),
                "total_bad_ref": sum(item["bad_ref"] for item in records),
                "max_max_excess_ref": max(item["max_excess_ref"] for item in records),
                "max_abs": max(item["max_abs"] for item in records),
                "failed_cases": [
                    {"seed": item["seed"], "tokens": item["tokens"],
                     "case": item["case"], "message": item["message"]}
                    for item in records if not item["passed"]
                ],
            }
        report["mode_results"] = mode_results
        report["passing_modes"] = [
            name for name in args.modes if mode_results[name]["passed"]]
        report["status"] = "completed"
        report["passed"] = bool(report["passing_modes"])
        save()
        return 0 if report["passed"] else 1
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    raise SystemExit(main())
