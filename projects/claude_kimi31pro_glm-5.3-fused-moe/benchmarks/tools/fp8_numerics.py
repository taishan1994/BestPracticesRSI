#!/usr/bin/env python3
"""Numeric diagnostic for 128-block E4M3 MoE simulation; this is not a kernel benchmark."""
from __future__ import annotations

import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys

UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402


def load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def quantize_blocks(tensor: torch.Tensor, block: int = 128):
    """Scale each last-dimension block, round to E4M3, and retain scales in FP32."""
    if tensor.shape[-1] % block:
        raise ValueError(f"Last dimension {tensor.shape[-1]} is not divisible by {block}")
    blocks = tensor.float().reshape(*tensor.shape[:-1], -1, block)
    amax = blocks.abs().amax(dim=-1)
    zero = amax == 0
    scales = torch.where(zero, torch.ones_like(amax), amax / 448.0)
    expanded = scales.unsqueeze(-1)
    encoded = (blocks / expanded).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # This operation intentionally returns dequantized FP32, not BF16 values.
    decoded = encoded.float()
    decoded.mul_(expanded)
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Non-finite dequantized values")
    # Diagnostic temporaries must not require another full weight-sized FP32 copy.
    decoded.sub_(blocks).abs_()
    diagnostics = {
        "elements": tensor.numel(), "blocks": scales.numel(),
        "zero_blocks": int(zero.sum().item()),
        "max_abs_roundtrip_error": float(decoded.max().item()),
    }
    return encoded, scales, diagnostics


REQUIRED_STRESS_NAMES = ("nominal", "small_hidden", "large_hidden")


def required_stress_cases(problem_name: str):
    """Resolve the real helper even when this module is only imported by a probe."""
    stress = load_module(
        "fp8_required_numeric_stress",
        Path(__file__).resolve().parents[1] / "src/eval/numeric_stress.py")
    cases = stress.numeric_stress_cases(problem_name)
    names = tuple(case.name for case in cases)
    if names != REQUIRED_STRESS_NAMES:
        raise RuntimeError(
            f"FP8 precheck requires {REQUIRED_STRESS_NAMES} for "
            f"{problem_name}, got {names}; refusing a nominal-only check")
    return cases


def block_scaled_matmul(x_q: torch.Tensor, x_scales: torch.Tensor,
                        weight_q: torch.Tensor, weight_scales: torch.Tensor):
    """FP32 block products; the FP8 data are quantized before this call."""
    if x_q.ndim != 3 or x_q.shape[-1] != 128:
        raise ValueError("Expected per-token [K/128,128] E4M3 blocks")
    m, k_blocks, block = x_q.shape
    n = weight_q.shape[0]
    if weight_q.shape != (n, k_blocks, block):
        raise ValueError("Incompatible block-scaled matmul shapes")
    result = torch.zeros((m, n), dtype=torch.float32, device=x_q.device)
    for k in range(k_blocks):
        product = torch.mm(x_q[:, k, :].float(), weight_q[:, k, :].float().t())
        result.add_(product * x_scales[:, k, None] * weight_scales[:, k][None, :])
    return result


def simulate(ref, weights_q, x: torch.Tensor, ids: torch.Tensor,
             route_weights: torch.Tensor):
    """Preserve reference routing, FP32 SiLU, and the stated BF16 round-trips."""
    t, e_count, top_k = x.shape[0], ref.E, ref.top_k
    token = torch.arange(t * top_k, device=x.device) // top_k
    route_x = torch.cat([x[token], x], dim=0)
    route_experts = torch.cat([ids.flatten(),
                               torch.full((t,), e_count, dtype=ids.dtype, device=x.device)])
    w1q, w1s, w2q, w2s = weights_q
    hidden = torch.empty((t * (top_k + 1), ref.I), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = route_x.index_select(0, routes)
        xq, xs, _ = quantize_blocks(selected)
        accumulator = block_scaled_matmul(xq, xs, w1q[expert], w1s[expert])
        # C008's pair epilogue rounds gate and up separately, then uses FP32 SiLU*up.
        gate = accumulator[:, :ref.I].bfloat16().float()
        up = accumulator[:, ref.I:].bfloat16().float()
        hidden[routes] = (F.silu(gate) * up).bfloat16().float()
    down = torch.empty((t * (top_k + 1), ref.H), dtype=torch.float32, device=x.device)
    for expert in range(e_count + 1):
        routes = (route_experts == expert).nonzero(as_tuple=True)[0]
        if routes.numel() == 0:
            continue
        selected = hidden.index_select(0, routes)
        xq, xs, _ = quantize_blocks(selected)
        down[routes] = block_scaled_matmul(xq, xs, w2q[expert], w2s[expert])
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args(argv)
    project, problem = args.project.resolve(), args.problem.resolve()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    torch.set_float32_matmul_precision("highest")
    sys.path.insert(0, str(project / "benchmarks"))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    from src.eval.numeric_stress import numeric_stress_cases, tolerance_for_case
    reference = load_module("fp8_numerics_reference", problem / "reference.py")
    metadata = yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = required_stress_cases(stress_problem_name)
    base_tolerance = metadata.get("tolerance")
    report = {
        "device_uuid": UUID, "tokens": args.tokens, "seeds": args.seeds,
        "status": "running", "passed": False, "kind": "numeric_simulation_only",
        "scope": "128-element last-dimension E4M3 quantization and FP32 simulation. No native FP8 kernel, performance, official score, or full-gate claim.",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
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
                w1q, w1s, w1_diagnostics = quantize_blocks(w1)
            del w1
            w2 = torch.cat([ref.w2_routed, ref.w2_shared]).detach()
            with torch.no_grad():
                w2q, w2s, w2_diagnostics = quantize_blocks(w2)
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
                    actual = simulate(ref, (w1q, w1s, w2q, w2s), *scaled)
                    passed, message = check_correctness(
                        expected.float(), actual.float(), dtype=torch.bfloat16, override=tolerance)
                    difference = actual.float() - expected.float()
                    excess = difference.abs() - actual_tolerance["atol"] - actual_tolerance["rtol"] * expected.float().abs()
                    record = {
                        "seed": seed, "case": case.name, "input_scale": scale,
                        "passed": bool(passed), "message": message,
                        "tolerance": actual_tolerance,
                        "max_abs": float(difference.abs().max().item()),
                        "max_excess": float(excess.max().item()),
                        "bad_elements": int((excess > 0).sum().item()),
                        "finite": bool(torch.isfinite(actual).all().item()),
                        "weight_quantization": {"w1": w1_diagnostics, "w2": w2_diagnostics},
                    }
                    report["cases"].append(record)
                    all_passed = all_passed and passed
                    print(json.dumps(record | {"weight_quantization": "saved_in_json"}), flush=True)
                    save()
            del ref, w1q, w1s, w2q, w2s
            torch.cuda.empty_cache()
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
