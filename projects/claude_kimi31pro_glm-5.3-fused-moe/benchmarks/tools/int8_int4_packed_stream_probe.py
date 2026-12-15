#!/usr/bin/env python3
"""Native probe for packed INT8+INT4 weight reading and dequantization.

This is a diagnostic, not a candidate kernel or performance claim. It packs one
real expert and synthetic expert tables into [K,M] int8 high, [K/2,M] nibble
residual and [K/128,M] fp32 scale, then checks bitwise dequantization against
the frozen R030 numeric encoder and measures packed streaming bandwidth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

import int8_int4_weight_only_numerics as int8_int4  # noqa: E402

R030_SHA256 = "a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4"
REFERENCE_SHA256 = "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9"
REQUIRED_GPU_UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
PHYSICAL_INDEX = 6
PACKED_BYTES_PER_WEIGHT = 1.0 + 0.5 + 4.0 / 128.0
TILE = 128

_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _EXTENSION = load(
            name="int8_int4_packed_probe_ext",
            sources=[str(TOOLS / "int8_int4_packed_probe.cu")],
            build_directory=os.environ.get("KERNELBENCH_BUILD_DIR"),
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"],
            verbose=os.environ.get("GLM_MOE_VERBOSE") == "1",
        )
    return _EXTENSION


def _require_int8(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype != torch.int8:
        raise TypeError(f"{name} must be torch.int8")


def pack_residual(low: torch.Tensor) -> torch.Tensor:
    """Pack signed 4-bit codes along K: [K,M] int8 -> [K/2,M] uint8."""
    _require_int8("residual", low)
    if low.dim() != 2 or low.shape[0] % 2:
        raise ValueError("residual must be [even K, M]")
    if int(low.abs().max().item()) > 7:
        raise ValueError("residual code exceeds signed INT4 range")
    nibbles = (low.to(torch.int16) & 0xF).to(torch.uint8)
    return (nibbles[0::2] | (nibbles[1::2] << 4)).to(torch.uint8)


def unpack_residual(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [K/2,M] uint8 into signed [K,M] int8 residual codes."""
    if packed.dtype != torch.uint8:
        raise TypeError("packed residual must be torch.uint8")
    if packed.dim() != 2:
        raise ValueError("packed residual must be [K/2, M]")
    value = packed.to(torch.int16)
    low = value & 0xF
    high = (value >> 4) & 0xF
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    out = torch.empty((packed.shape[0] * 2, packed.shape[1]), dtype=torch.int8)
    out[0::2] = low.to(torch.int8)
    out[1::2] = high.to(torch.int8)
    return out


def pack_expert(high: torch.Tensor, low: torch.Tensor,
                scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[M,K] int8 + [M,K] int8 + [M,K/128] fp32 -> [K,M], [K/2,M], [K/128,M]."""
    _require_int8("high", high)
    _require_int8("residual", low)
    if high.dim() != 2 or low.shape != high.shape:
        raise ValueError("high and residual must share [M,K]")
    if high.shape[1] % TILE:
        raise ValueError("K must be divisible by 128")
    if scales.dtype != torch.float32:
        raise TypeError("scales must be torch.float32")
    if tuple(scales.shape) != (high.shape[0], high.shape[1] // TILE):
        raise ValueError("scales must be [M, K/128]")
    high_t = high.t().contiguous()
    low_t = low.t().contiguous()
    return high_t, pack_residual(low_t), scales.t().contiguous()


def dequant_from_packed(high_t: torch.Tensor, packed: torch.Tensor,
                        scales_t: torch.Tensor) -> torch.Tensor:
    """Reference reconstruction in [K,M], matching the R030 operation order."""
    low_t = unpack_residual(packed)
    residual_scale = scales_t / 14.0
    expanded = scales_t.repeat_interleave(TILE, dim=0)
    expanded_residual = residual_scale.repeat_interleave(TILE, dim=0)
    blocks = high_t.float() * expanded + low_t.float() * expanded_residual
    return blocks.to(torch.bfloat16)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_frozen() -> None:
    int8_int4.require_frozen_parents()
    actual = file_sha(TOOLS / "int8_int4_weight_only_numerics.py")
    if actual != R030_SHA256:
        raise RuntimeError("Frozen R030 numeric driver changed")
    reference = PROJECT / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/reference.py"
    if file_sha(reference) != REFERENCE_SHA256:
        raise RuntimeError("Reference model changed")


def clocks():
    try:
        output = subprocess.run(
            ["nvidia-smi", "-i", str(PHYSICAL_INDEX),
             "--query-gpu=clocks.sm,clocks.mem", "--format=csv,noheader,nounits"],
            capture_output=True, encoding="utf-8", timeout=10, check=True).stdout.strip()
        sm, memory = (int(part.strip()) for part in output.split(","))
        return [sm, memory]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def boundary_case(device) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(7)
    high = torch.randint(-127, 128, (256, TILE), generator=generator, dtype=torch.int8)
    pattern = torch.tensor([-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int8)
    low = pattern[(torch.arange(256)[:, None] + torch.arange(TILE)[None, :]) % pattern.numel()]
    low = low.to(torch.int8).clone()
    zero_columns = torch.arange(0, 256, 17)
    high[zero_columns, :] = 0
    low[zero_columns, :] = 0
    scales = torch.full((256, 1), 0.00390625, dtype=torch.float32)
    # A zero block uses the R030 scale=1 convention.
    scales[zero_columns, 0] = 1.0
    high_t, packed, scales_t = pack_expert(high, low, scales)
    expected = dequant_from_packed(high_t, packed, scales_t).t().contiguous()
    out = extension().dequant_write(high_t.to(device), packed.to(device),
                                    scales_t.to(device))
    equal = bool(torch.equal(out.cpu().t(), expected))
    return {
        "equal": equal,
        "mismatches": int((out.cpu().t() != expected).sum().item()),
        "covers_negative_nibble": bool((low < 0).any().item()),
        "covers_positive_nibble": bool((low > 0).any().item()),
        "zero_blocks": int(zero_columns.numel()),
    }


def real_expert_case(reference, device) -> dict:
    expert = reference.w1_routed[0].detach()
    high, low, scales, quant_diag = int8_int4.quantize_int8_int4_blocks(expert)
    expected = int8_int4.dequantize_int8_int4_blocks_to_bf16(high, low, scales)
    high_t, packed, scales_t = pack_expert(
        high.reshape(expert.shape), low.reshape(expert.shape), scales)
    out = extension().dequant_write(high_t.to(device), packed.to(device),
                                    scales_t.to(device))
    return {
        "shape": list(expert.shape),
        "equal": bool(torch.equal(out.cpu().t(), expected.cpu())),
        "mismatches": int((out.cpu().t() != expected.cpu()).sum().item()),
        "max_abs_bf16_dequant_error": float(
            (out.cpu().t().float() - expert.float().cpu()).abs().max().item()),
        "quantization": quant_diag,
    }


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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=15)
    args = parser.parse_args(argv)
    require_frozen()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.experts <= 0 or args.rounds <= 0 or args.samples <= 0:
        parser.error("experts, rounds and samples must be positive")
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
    reference_module = int8_int4.base.load_module(
        "packed_probe_reference", args.problem / "reference.py")
    reference_module.T = 17
    with torch.device("cuda:0"):
        reference = reference_module.Model(*reference_module.get_init_inputs()).eval()

    report = {
        "kind": "int8_int4_packed_native_stream_probe",
        "scope": "Native packed INT8+INT4 read/dequant probe only. No GEMM, routing, memcheck, correctness gate, candidate, official score, or speedup claim.",
        "candidate": False,
        "native_status": "probe_only",
        "device_uuid": REQUIRED_GPU_UUID,
        "physical_index": PHYSICAL_INDEX,
        "packed_bytes_per_weight": PACKED_BYTES_PER_WEIGHT,
        "packed_layout": {
            "high": "[experts, K, M] int8, M contiguous",
            "residual": "[experts, K/2, M] uint8, low nibble k=2j, high nibble k=2j+1",
            "scale": "[experts, K/128, M] fp32",
        },
        "script_sha256": file_sha(Path(__file__)),
        "cuda_source_sha256": file_sha(TOOLS / "int8_int4_packed_probe.cu"),
        "r030_script_sha256": R030_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "hypotheses": {
            "H1_min_packed_read_gb_s": 1400.0,
            "H2_max_dequant_overhead_ratio": 1.25,
            "H3_bitwise_dequant_equal_r030": True,
        },
        "bit_exact_boundary": None,
        "bit_exact_real_expert": None,
        "stream": None,
        "status": "running",
        "passed": False,
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    save()
    try:
        report["bit_exact_boundary"] = boundary_case(device)
        save()
        report["bit_exact_real_expert"] = real_expert_case(reference, device)
        save()
        del reference
        torch.cuda.empty_cache()
        bit_exact = (report["bit_exact_boundary"]["equal"]
                     and report["bit_exact_real_expert"]["equal"])
        if not bit_exact:
            report["status"] = "failed"
            report["passed"] = False
            return 1

        experts, m, k = args.experts, 4096, 4096
        generator = torch.Generator(device="cuda").manual_seed(11)
        high = torch.randint(-127, 128, (experts, k, m), generator=generator,
                             dtype=torch.int8, device=device)
        residual = torch.randint(-7, 8, (experts, m, k), generator=generator,
                                 dtype=torch.int8, device=device)
        packed = (residual.to(torch.int16) & 0xF).to(torch.uint8)
        packed = (packed[:, :, 0::2] | (packed[:, :, 1::2] << 4)).transpose(1, 2).contiguous()
        del residual
        scales = torch.full((experts, k // TILE, m), 0.001953125,
                            dtype=torch.float32, device=device)
        bf16 = torch.zeros((experts, m, k), dtype=torch.bfloat16, device=device)
        flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)

        packed_bytes = experts * k * m * PACKED_BYTES_PER_WEIGHT
        bf16_bytes = experts * m * k * 2
        ext = extension()
        functions = {
            "packed_read": lambda: ext.bench_read(high, packed, scales, experts),
            "packed_dequant": lambda: ext.bench_dequant(high, packed, scales, experts),
            "bf16_read": lambda: ext.bench_bf16(bf16, experts),
        }
        # Drive the GPU to its sustained clocks before sampling round boundaries.
        for _ in range(50):
            functions["packed_dequant"]()
        torch.cuda.synchronize()
        report["clocks_after_stabilize"] = clocks()
        rounds = []
        for round_index in range(args.rounds):
            before = clocks()
            order = ["packed_read", "packed_dequant", "bf16_read"]
            if round_index % 2:
                order = ["packed_dequant", "packed_read", "bf16_read"]
            measurements = {}
            for name in order:
                values = timed(functions[name], args.samples, args.warmup, flush)
                measurements[name] = {
                    "median_ms": statistics.median(values),
                    "min_ms": min(values),
                    "max_ms": max(values),
                }
            after = clocks()
            valid = before is not None and before == after
            for name, item in measurements.items():
                byte_count = bf16_bytes if name == "bf16_read" else packed_bytes
                item["effective_gb_s"] = byte_count / (item["median_ms"] * 1e-3) / 1e9
            ratio = (measurements["packed_dequant"]["median_ms"]
                     / measurements["packed_read"]["median_ms"])
            rounds.append({
                "round": round_index,
                "order": order,
                "clocks_before": before,
                "clocks_after": after,
                "clock_matched": valid,
                "measurements": measurements,
                "dequant_overhead_ratio": ratio,
            })
            report["stream"] = {
                "experts": experts,
                "M": m,
                "K": k,
                "packed_bytes": packed_bytes,
                "bf16_bytes": bf16_bytes,
                "rounds": rounds,
            }
            save()

        valid_rounds = [item for item in rounds if item["clock_matched"]]
        if not valid_rounds:
            report["status"] = "failed"
            report["passed"] = False
            report["failure"] = "No round had identical clocks before and after"
            return 1
        packed_gb_s = statistics.median(
            item["measurements"]["packed_read"]["effective_gb_s"] for item in valid_rounds)
        dequant_gb_s = statistics.median(
            item["measurements"]["packed_dequant"]["effective_gb_s"] for item in valid_rounds)
        bf16_gb_s = statistics.median(
            item["measurements"]["bf16_read"]["effective_gb_s"] for item in valid_rounds)
        overhead = statistics.median(
            item["dequant_overhead_ratio"] for item in valid_rounds)
        h1 = packed_gb_s >= report["hypotheses"]["H1_min_packed_read_gb_s"]
        h2 = overhead <= report["hypotheses"]["H2_max_dequant_overhead_ratio"]
        report["summary"] = {
            "valid_rounds": len(valid_rounds),
            "total_rounds": len(rounds),
            "packed_read_gb_s": packed_gb_s,
            "packed_dequant_gb_s": dequant_gb_s,
            "bf16_read_gb_s": bf16_gb_s,
            "dequant_overhead_ratio": overhead,
            "H1_passed": h1,
            "H2_passed": h2,
            "H3_passed": bit_exact,
        }
        report["status"] = "completed"
        report["passed"] = bool(h1 and h2 and bit_exact)
        return 0 if report["passed"] else 1
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    raise SystemExit(main())
