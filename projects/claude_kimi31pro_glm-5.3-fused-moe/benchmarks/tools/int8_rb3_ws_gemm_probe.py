#!/usr/bin/env python3
"""Warp-specialized fused rb3 probe: G experts stacked along M (diagnostic only).

R042 moves the rb3 decode into four producer warps and the BF16 tensor-core MMA
into four consumer warps, decoupling them through a four-stage shared-memory
circular buffer guarded by named barriers. Fused and plain instantiations share
the same consumer, barrier and epilogue code and differ only in the A operand
global iterator, so the fused/plain time ratio isolates whether decode can be
hidden under the weight stream.

Each expert's packed W1 is operand A [4096, K] and the shared token block is N.
With one N-tile (tokens <= 128) every weight element is decoded exactly once per
expert, matching the C010 dataflow at T <= 1000. No routing, W2, SiLU, candidate
or official score.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys

import torch

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
REPO = PROJECT.parents[1]
CUTLASS_INCLUDE = REPO / "third_party/cutlass-4.3.5/include"
sys.path.insert(0, str(TOOLS))

import int8_rb3_packed_stream_probe as r037  # noqa: E402

REQUIRED_GPU_UUID = r037.REQUIRED_GPU_UUID
PHYSICAL_INDEX = r037.PHYSICAL_INDEX
K = 4096
ROWS = 4096
_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
        _EXTENSION = load(
            name="int8_rb3_ws_gemm_probe_ext",
            sources=[str(TOOLS / "int8_rb3_ws_gemm_probe.cu")],
            build_directory=os.environ.get("KERNELBENCH_BUILD_DIR"),
            extra_include_paths=[str(CUTLASS_INCLUDE)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"],
            verbose=os.environ.get("GLM_MOE_VERBOSE") == "1",
        )
    return _EXTENSION


def make_header(high: torch.Tensor, packed: torch.Tensor,
                scales_t: torch.Tensor, total_rows: int) -> torch.Tensor:
    values = [high.data_ptr(), packed.data_ptr(), scales_t.data_ptr(),
              K, total_rows, 1]
    return torch.tensor(values, dtype=torch.int64, device="cuda:0")


def timed(function, samples: int, warmup: int, flush: torch.Tensor) -> list[float]:
    for _ in range(warmup):
        function()
    values = []
    for _ in range(samples):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return values


def tensor_error(out: torch.Tensor, ref: torch.Tensor) -> dict:
    difference = (out.float() - ref.float()).abs()
    scale = ref.float().abs().max().clamp_min(1e-30)
    return {
        "max_abs_diff": float(difference.max().item()),
        "max_diff_over_max_ref": float((difference.max() / scale).item()),
        "finite": bool(torch.isfinite(out).all().item()),
    }


def build_stack(reference, experts: int):
    high_parts, res_parts, scale_parts, ref_parts = [], [], [], []
    max_roundtrip = 0.0
    pack_exact = True
    for e in range(experts):
        expert = reference.w1_routed[e].detach()
        high, low, scales, diag = r037.int8_int4.quantize_int8_int4_blocks(
            expert, residual_bits=3)
        expected = r037.int8_int4.dequantize_int8_int4_blocks_to_bf16(
            high, low, scales, residual_bits=3)
        high_t, packed, scales_t = r037.pack_expert(
            high.reshape(expert.shape), low.reshape(expert.shape), scales)
        reconstructed = r037.dequant_from_packed(high_t, packed, scales_t)
        pack_exact &= bool(torch.equal(
            reconstructed.t().contiguous().cpu(), expected.cpu()))
        max_roundtrip = max(max_roundtrip,
                            float(diag["max_abs_roundtrip_error"]))
        high_parts.append(high.reshape(expert.shape).contiguous())
        res_parts.append(packed)
        scale_parts.append(scales_t)
        ref_parts.append(expected.contiguous())
        del expert, high, low, scales, expected, reconstructed
        torch.cuda.empty_cache()
    high_stack = torch.cat(high_parts, dim=0).contiguous()
    res_stack = torch.cat(res_parts, dim=1).contiguous()
    scale_stack = torch.cat(scale_parts, dim=1).contiguous()
    ref_stack = torch.cat(ref_parts, dim=0).contiguous()
    del high_parts, res_parts, scale_parts, ref_parts
    torch.cuda.empty_cache()
    return high_stack, res_stack, scale_stack, ref_stack, pack_exact, max_roundtrip


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    args = parser.parse_args(argv)

    r037.require_frozen()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(0)
    if str(properties.uuid) != REQUIRED_GPU_UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    sys.path.insert(0, str(args.project / "benchmarks"))
    reference_module = r037.int8_int4.base.load_module(
        "rb3_gemm_probe_reference", args.problem / "reference.py")
    reference_module.T = 17
    with torch.device("cuda:0"):
        reference = reference_module.Model(*reference_module.get_init_inputs()).eval()

    high_stack, res_stack, scale_stack, ref_stack, pack_exact, roundtrip = (
        build_stack(reference, args.experts))
    total_rows = args.experts * ROWS
    weights_nk = ref_stack
    del reference, ref_stack
    torch.cuda.empty_cache()

    high_stack = high_stack.to(device)
    res_stack = res_stack.to(device)
    scale_stack = scale_stack.to(device)
    weights_nk = weights_nk.to(device)
    header = make_header(high_stack, res_stack, scale_stack, total_rows)

    report = {
        "kind": "int8_rb3_ws_fused_dequant_gemm_probe",
        "variant": ("warp-specialized producer/consumer, 4-stage smem, "
                    "4 producer + 4 consumer warps, G experts stacked along M"),
        "orientation": ("A = [G*4096, K] stacked packed rb3 weights; B = x "
                        "[tokens, K] ColumnMajor(K); C/D [G*4096, tokens]. "
                        "Per-expert work equals C010's first grouped GEMM at "
                        "route_count <= 128, with G experts concurrent."),
        "predecessor": (
            "r041/int8_rb3_fused_a_gemm_probe.cu@" +
            r037.file_sha(TOOLS / "int8_rb3_fused_a_gemm_probe.cu") + " " +
            "r041/int8_rb3_fused_a_stack_probe.py@" +
            r037.file_sha(TOOLS / "int8_rb3_fused_a_stack_probe.py")),
        "scope": ("Aggregate single-layer W1 prototype only. No routing, W2, "
                  "SiLU, grouped schedule, memcheck, correctness gate, "
                  "candidate, official score or speedup claim."),
        "candidate": False,
        "native_status": "probe_only",
        "device_uuid": REQUIRED_GPU_UUID,
        "physical_index": PHYSICAL_INDEX,
        "experts": args.experts,
        "tokens": args.tokens,
        "shape": {"M_total": total_rows, "N_tokens": args.tokens, "K": K},
        "script_sha256": r037.file_sha(Path(__file__)),
        "cuda_source_sha256": r037.file_sha(
            TOOLS / "int8_rb3_ws_gemm_probe.cu"),
        "r037_source_sha256": r037.file_sha(TOOLS / "int8_rb3_packed_stream_probe.py"),
        "r030_script_sha256": r037.R030_SHA256,
        "reference_sha256": r037.REFERENCE_SHA256,
        "packed_reference_equal_r030": pack_exact,
        "max_abs_roundtrip_error": roundtrip,
        "hypotheses": {
            "H11_fused_equal_plain_bitwise": True,
            "H12_fused_over_plain_time_ratio": 0.80,
        },
        "correctness": [],
        "timing": [],
        "shared_storage_bytes": None,
        "threads_per_block": None,
        "stages": None,
        "status": "running",
        "passed": False,
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    save()
    try:
        ext = extension()
        report["shared_storage_bytes"] = int(ext.shared_storage_bytes())
        report["threads_per_block"] = int(ext.threads_per_block())
        report["stages"] = int(ext.stages())
        save()

        generator = torch.Generator(device="cuda").manual_seed(23)
        x = (torch.randn(args.tokens, K, generator=generator,
                         dtype=torch.bfloat16, device=device) * 0.02)
        fused = ext.fused_w1_gemm(x, header)
        plain = ext.plain_w1_gemm(x, weights_nk)
        torch_ref = torch.matmul(x, weights_nk.t())
        fp32_ref = torch.matmul(x.float(), weights_nk.t().float())
        torch_ref_t = torch_ref.t().contiguous()
        fp32_ref_t = fp32_ref.t().contiguous()
        item = {
            "m_total": total_rows,
            "tokens": args.tokens,
            "exact_fused_plain": bool(torch.equal(fused, plain)),
            "fused_vs_plain": tensor_error(fused, plain),
            "fused_vs_torch_bf16": tensor_error(fused, torch_ref_t),
            "fused_vs_fp32": tensor_error(fused, fp32_ref_t),
            "plain_vs_torch_bf16": tensor_error(plain, torch_ref_t),
            "reference_abs_max": float(torch_ref.float().abs().max().item()),
        }
        report["correctness"].append(item)
        save()
        del fused, plain, torch_ref, fp32_ref, torch_ref_t, fp32_ref_t
        torch.cuda.empty_cache()

        if not item["exact_fused_plain"] or not pack_exact:
            report["status"] = "failed_correctness"
            report["passed"] = False
            save()
            return 1

        fused_out = torch.empty((total_rows, args.tokens), dtype=torch.bfloat16,
                                device=device)
        plain_out = torch.empty((total_rows, args.tokens), dtype=torch.bfloat16,
                                device=device)
        functions = {
            "fused": lambda: ext.fused_w1_gemm_into(x, header, fused_out),
            "plain": lambda: ext.plain_w1_gemm_into(x, weights_nk, plain_out),
        }

        for _ in range(200):
            functions["plain"]()
        torch.cuda.synchronize()
        report["clocks_after_stabilize"] = r037.clocks()
        flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)

        rounds = []
        for round_index in range(args.rounds):
            before = r037.clocks()
            measurements = {}
            order = ["fused", "plain"]
            if round_index % 2:
                order = list(reversed(order))
            for kind in order:
                values = timed(functions[kind], args.samples, args.warmup, flush)
                measurements[kind] = {
                    "median_ms": statistics.median(values),
                    "min_ms": min(values),
                    "max_ms": max(values),
                }
            after = r037.clocks()
            rounds.append({
                "before": before,
                "after": after,
                "valid": before is not None and before == after,
                "measurements": measurements,
            })
            save()

        valid_rounds = [item for item in rounds if item["valid"]]
        if not valid_rounds:
            report["status"] = "failed_clocks"
            report["passed"] = False
            report["rounds"] = rounds
            save()
            return 1

        fused_ms = statistics.median(
            item["measurements"]["fused"]["median_ms"] for item in valid_rounds)
        plain_ms = statistics.median(
            item["measurements"]["plain"]["median_ms"] for item in valid_rounds)
        flops = 2.0 * args.tokens * total_rows * K
        report["timing"] = [{
            "experts": args.experts,
            "tokens": args.tokens,
            "fused_ms": fused_ms,
            "plain_ms": plain_ms,
            "fused_over_plain_time_ratio": fused_ms / plain_ms,
            "fused_tf_s": flops / (fused_ms * 1e-3) / 1e12,
            "plain_tf_s": flops / (plain_ms * 1e-3) / 1e12,
            "valid_rounds": len(valid_rounds),
        }]
        report["rounds"] = rounds
        entry = report["timing"][0]
        report["summary"] = {
            "fused_over_plain_time_ratio": entry["fused_over_plain_time_ratio"],
            "fused_tf_s": entry["fused_tf_s"],
            "plain_tf_s": entry["plain_tf_s"],
            "valid_rounds": len(valid_rounds),
            "H11_passed": bool(item["exact_fused_plain"]),
            "H12_ratio_passed": entry["fused_over_plain_time_ratio"] <= 0.80,
        }
        report["status"] = "completed"
        report["passed"] = bool(report["summary"]["H11_passed"]
                                and report["summary"]["H12_ratio_passed"])
        save()
        return 0
    except Exception as error:
        report["status"] = "error"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
