#!/usr/bin/env python3
"""R043 H13 activation-only W8A8 screen on the frozen rb3/high weights.

No native kernel, performance or official score. The integer activations are
scaled back to BF16 before FP32 matrix multiplication, isolating their numeric
error from native S8 MMA and block-rescaling differences. R030/R032/R035 stay
frozen. Both GEMMs must pass all 12 official-token large_hidden cases.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

import fp8_numerics as base  # noqa: E402
import int8_int4_weight_only_numerics as r030  # noqa: E402
import int8_int4_mixed_weight_only_numerics as mixed  # noqa: E402
import int8_int4_residual_bits_scaling_screen as r035  # noqa: E402

torch = base.torch
F = base.F
REQUIRED_SEEDS = (42, 123, 456)
REQUIRED_TOKENS = (512, 1000, 4096, 8192)
MODES = ("w8a8_both", "w8a8_w1_only", "w8a8_w2_only")


def file_sha(path: Path) -> str:
    return r035.file_sha(path)


def require_frozen() -> None:
    r035.require_frozen()
    if file_sha(TOOLS / "int8_int4_residual_bits_scaling_screen.py") != (
            "0d2439320e06232cdcd80adb74e187ada39f70206139e6df53eea871e9124be5"):
        raise RuntimeError("Frozen R035 driver changed")


def quantize_int8_blocks(x: torch.Tensor, block: int = 128):
    """Per-row, per-K-block symmetric INT8; zero block uses scale one."""
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] % block:
        raise ValueError("x must be BF16 [rows,K] with K divisible by the block")
    blocks = x.float().reshape(x.shape[0], x.shape[1] // block, block)
    scales = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(0.0) / 127.0
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    high = torch.round(blocks / scales).clamp(-127, 127).to(torch.int8)
    decoded = (high.float() * scales).to(torch.bfloat16)
    return high, scales.squeeze(-1), decoded.reshape_as(x)


def simulate_w8a8(ref, weights_q, mode, x, ids, route_weights):
    """Match R035's BF16 tensor-core-math simulation, adding decoded A8 inputs."""
    t, e_count, top_k = x.shape[0], ref.E, ref.top_k
    token = torch.arange(t * top_k, device=x.device) // top_k
    route_x = torch.cat([x[token], x], dim=0)
    if mode in ("w8a8_both", "w8a8_w1_only"):
        route_x = quantize_int8_blocks(route_x)[2]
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
            weight = r030.dequantize_int8_int4_blocks_to_bf16(
                w1h_r[expert], w1l_r[expert], w1s_r[expert], residual_bits=3)
        else:
            weight = ref.w1_shared[0].bfloat16()
        accumulator = selected.float() @ weight.float().t()
        gate = accumulator[:, :ref.I].bfloat16().float()
        up = accumulator[:, ref.I:].bfloat16().float()
        hidden[routes] = (F.silu(gate) * up).bfloat16().float()
    if mode in ("w8a8_both", "w8a8_w2_only"):
        hidden = quantize_int8_blocks(hidden.to(torch.bfloat16))[2].float()
    down = torch.empty(
        (t * (top_k + 1), ref.H), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = hidden.index_select(0, routes).bfloat16()
        if expert < e_count:
            weight = mixed.dequantize_mode(
                w2h_r[expert], w2l_r[expert], w2s_r[expert], "high",
                residual_bits=3)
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
    parser.add_argument("--tokens", type=int, nargs="+", default=list(REQUIRED_TOKENS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(REQUIRED_SEEDS))
    args = parser.parse_args(argv)
    if tuple(args.tokens) != REQUIRED_TOKENS:
        parser.error(f"Require exactly {REQUIRED_TOKENS}")
    if tuple(args.seeds) != REQUIRED_SEEDS:
        parser.error(f"Require exactly {REQUIRED_SEEDS}")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    require_frozen()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != base.UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    torch.set_float32_matmul_precision("highest")
    sys.path.insert(0, str(args.project / "benchmarks"))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    from src.eval.numeric_stress import tolerance_for_case
    metadata = base.yaml.safe_load((args.problem / "problem.yaml").read_text())
    stress_cases = base.required_stress_cases(metadata.get("name", args.problem.name))
    case = next((item for item in stress_cases if item.name == "large_hidden"), None)
    if case is None:
        raise RuntimeError("large_hidden stress case missing")
    tolerance = tolerance_for_case(metadata.get("tolerance"), case)
    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
    reference = base.load_module("w8a8_activation_reference", args.problem / "reference.py")

    report = {
        "kind": "int8_rb3_w8a8_activation_numeric_screen",
        "scope": "A8 decoded to BF16, FP32 matrix math, frozen rb3/high weights. Isolation only; no native S8 MMA or block rescaling, performance, candidate, official score or full-gate claim.",
        "device_uuid": base.UUID,
        "seeds": args.seeds,
        "tokens": args.tokens,
        "case": "large_hidden",
        "input_scale": case.input_scales.get(0, 1.0),
        "tolerance": actual_tolerance,
        "weight_assignment": "W1 INT8+3-bit residual, W2 INT8 high, shared exact BF16",
        "activation_quantization": "Symmetric signed INT8 per token per128-K block; maxabs/127 with scale=1 for zero blocks; decode to BF16 for this FP32-only isolation screen",
        "script_sha256": file_sha(Path(__file__)),
        "r035_script_sha256": file_sha(TOOLS / "int8_int4_residual_bits_scaling_screen.py"),
        "r030_script_sha256": file_sha(TOOLS / "int8_int4_weight_only_numerics.py"),
        "reference_sha256": file_sha(args.problem / "reference.py"),
        "cases": [],
        "status": "running",
        "passed": False,
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    save()
    try:
        for seed in args.seeds:
            reference.T = 17
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.device("cuda:0"):
                ref = reference.Model(*reference.get_init_inputs()).eval()
            with torch.no_grad():
                w1 = r030.quantize_int8_int4_blocks(ref.w1_routed, residual_bits=3)
                w2 = r030.quantize_int8_int4_blocks(ref.w2_routed, residual_bits=3)
            weights_q = (w1[0], w1[1], w1[2], w2[0], w2[1], w2[2])
            del w1, w2
            torch.cuda.empty_cache()
            for tokens in args.tokens:
                reference.T = tokens
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                inputs = [value.cuda() for value in reference.get_inputs()]
                scale = case.input_scales.get(0, 1.0)
                if scale != 1.0:
                    inputs[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                with torch.no_grad():
                    expected = ref(*inputs)
                    for mode in MODES:
                        actual = simulate_w8a8(ref, weights_q, mode, *inputs)
                        passed, message = check_correctness(
                            expected.float(), actual.float(), dtype=torch.bfloat16,
                            override=tolerance)
                        difference = actual.float() - expected.float()
                        excess = (difference.abs() - actual_tolerance["atol"]
                                  - actual_tolerance["rtol"] * expected.float().abs())
                        record = {
                            "seed": seed,
                            "tokens": tokens,
                            "mode": mode,
                            "passed": bool(passed),
                            "message": message,
                            "max_abs": float(difference.abs().max().item()),
                            "max_excess": float(excess.max().item()),
                            "bad_elements": int((excess > 0).sum().item()),
                            "elements": int(expected.numel()),
                            "finite": bool(torch.isfinite(actual).all().item()),
                        }
                        report["cases"].append(record)
                        print(json.dumps(record), flush=True)
                        save()
                        del actual, difference, excess
                del inputs, expected
                torch.cuda.empty_cache()
            del ref, weights_q
            torch.cuda.empty_cache()
        if len(report["cases"]) != len(MODES) * len(args.seeds) * len(args.tokens):
            raise RuntimeError("Incomplete W8A8 case matrix")
        report["mode_results"] = {
            mode: {
                "records": sum(item["mode"] == mode for item in report["cases"]),
                "passed": all(item["passed"] for item in report["cases"]
                              if item["mode"] == mode),
                "total_bad_elements": sum(item["bad_elements"] for item in report["cases"]
                                          if item["mode"] == mode),
                "max_excess": max(item["max_excess"] for item in report["cases"]
                                  if item["mode"] == mode),
                "max_abs": max(item["max_abs"] for item in report["cases"]
                               if item["mode"] == mode),
            }
            for mode in MODES
        }
        report["status"] = "completed"
        report["passed"] = bool(report["mode_results"]["w8a8_both"]["passed"])
        report["H13_passed"] = report["passed"]
        save()
        return 0 if report["passed"] else 1
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
