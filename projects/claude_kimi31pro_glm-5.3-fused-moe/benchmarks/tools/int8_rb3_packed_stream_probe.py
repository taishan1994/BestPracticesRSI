#!/usr/bin/env python3
"""Native probe for packed INT8 high + 3-bit bit-plane residual weights.

Diagnostic only, not a candidate kernel or performance claim. It packs one real
expert and synthetic expert tables into [K,M] int8 high, [K/128,M,48] bit-plane
residual and [K/128,M] fp32 scale, then checks bitwise dequantization against
the frozen R030 numeric encoder and measures streaming bandwidth for the
W1 3-bit / W2 INT8-only / shared BF16 representation.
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

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

import int8_int4_weight_only_numerics as int8_int4  # noqa: E402

R030_SHA256 = "a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4"
R036_SHA256 = "6d1777cd3f168bd487fcb2a7958855322e1ca28aa3be950a9abe1e854088aa38"
REFERENCE_SHA256 = "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9"
REQUIRED_GPU_UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
PHYSICAL_INDEX = 6
W1_BYTES_PER_WEIGHT = 1.0 + 3.0 / 8.0 + 4.0 / 128.0
W2_BYTES_PER_WEIGHT = 1.0 + 4.0 / 128.0
TOTAL_MODEL_BYTES = 8_304_721_920
TILE = 128
COMPUTE_PEAK_TF_S = 413.246
FLOPS_PER_TOKEN = 452_984_832

_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _EXTENSION = load(
            name="int8_rb3_packed_probe_ext",
            sources=[str(TOOLS / "int8_rb3_packed_probe.cu")],
            build_directory=os.environ.get("KERNELBENCH_BUILD_DIR"),
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"],
            verbose=os.environ.get("GLM_MOE_VERBOSE") == "1",
        )
    return _EXTENSION


def _require_int8(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype != torch.int8:
        raise TypeError(f"{name} must be torch.int8")


def pack_rb3(low: torch.Tensor) -> torch.Tensor:
    """Pack signed 3-bit codes along K: [M,K] int8 -> [K/128,M,48] uint8."""
    _require_int8("residual", low)
    if low.dim() != 2 or low.shape[1] % TILE:
        raise ValueError("residual must be [M, K] with K divisible by 128")
    if int(low.abs().max().item()) > 3:
        raise ValueError("residual code exceeds signed 3-bit range")
    low_t = low.t().contiguous().cpu().numpy()
    m, k = low.shape
    blocks = ((low_t.astype(np.int16) & 7).astype(np.uint8)
              .reshape(k // TILE, TILE, m).transpose(0, 2, 1))
    planes = np.stack([(blocks >> p) & 1 for p in range(3)], axis=2)
    packed = np.packbits(planes, axis=-1, bitorder="little")
    return torch.from_numpy(packed.reshape(k // TILE, m, 48).copy())


def unpack_rb3(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [K/128,M,48] uint8 into signed [K,M] int8 residual codes."""
    if packed.dtype != torch.uint8 or packed.dim() != 3 or packed.shape[2] != 48:
        raise TypeError("packed residual must be uint8 [K/128, M, 48]")
    blocks, m, _ = packed.shape
    bits = np.unpackbits(packed.cpu().numpy(), axis=-1, bitorder="little")
    bits = bits.reshape(blocks, m, 3, TILE)
    code = (bits[..., 0, :].astype(np.int16)
            + 2 * bits[..., 1, :].astype(np.int16)
            + 4 * bits[..., 2, :].astype(np.int16))
    code = np.where(code >= 4, code - 8, code)
    out = code.transpose(0, 2, 1).reshape(blocks * TILE, m).copy()
    return torch.from_numpy(out).to(torch.int8)


def pack_expert(high: torch.Tensor, low: torch.Tensor,
                scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[M,K] int8 + [M,K] int8 + [M,K/128] fp32 -> [K,M], [K/128,M,48], [K/128,M]."""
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
    return high.t().contiguous(), pack_rb3(low), scales.t().contiguous()


def dequant_from_packed(high_t: torch.Tensor, packed: torch.Tensor,
                        scales_t: torch.Tensor) -> torch.Tensor:
    """Reference reconstruction in [K,M], matching the R030 operation order."""
    low_t = unpack_rb3(packed).to(scales_t.device)
    residual_scale = scales_t / 6.0
    expanded = scales_t.repeat_interleave(TILE, dim=0)
    expanded_residual = residual_scale.repeat_interleave(TILE, dim=0)
    blocks = high_t.float() * expanded + low_t.float() * expanded_residual
    return blocks.to(torch.bfloat16)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_frozen() -> None:
    int8_int4.require_frozen_parents()
    if file_sha(TOOLS / "int8_int4_weight_only_numerics.py") != R030_SHA256:
        raise RuntimeError("Frozen R030 numeric driver changed")
    if file_sha(TOOLS / "int8_int4_residual_bits_official_suite.py") != R036_SHA256:
        raise RuntimeError("Frozen R036 suite driver changed")
    reference = (PROJECT / "benchmarks/problems-rtxpro6000/"
                 "01_glm52_fused_moe_c010_device_groups_lda/reference.py")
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
    pattern = torch.tensor([-3, -2, -1, 0, 1, 2, 3], dtype=torch.int8)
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
    out = extension().dequant_rb3_write(high_t.to(device), packed.to(device),
                                        scales_t.to(device))
    equal = bool(torch.equal(out.cpu().t(), expected))
    return {
        "equal": equal,
        "mismatches": int((out.cpu().t() != expected).sum().item()),
        "covers_negative_code": bool((low < 0).any().item()),
        "covers_positive_code": bool((low > 0).any().item()),
        "zero_blocks": int(zero_columns.numel()),
        "codes_exercised": sorted(set(low.flatten().tolist())),
    }


def real_expert_case(reference, device) -> dict:
    expert = reference.w1_routed[0].detach()
    high, low, scales, quant_diag = int8_int4.quantize_int8_int4_blocks(
        expert, residual_bits=3)
    expected = int8_int4.dequantize_int8_int4_blocks_to_bf16(
        high, low, scales, residual_bits=3)
    high_t, packed, scales_t = pack_expert(
        high.reshape(expert.shape), low.reshape(expert.shape), scales)
    expected_packed = dequant_from_packed(high_t, packed, scales_t).t().contiguous()
    out = extension().dequant_rb3_write(high_t.to(device), packed.to(device),
                                        scales_t.to(device))
    return {
        "shape": list(expert.shape),
        "equal": bool(torch.equal(out.cpu().t(), expected.cpu())),
        "mismatches": int((out.cpu().t() != expected.cpu()).sum().item()),
        "packed_reference_equal_r030": bool(
            torch.equal(expected_packed.cpu(), expected.cpu())),
        "max_abs_bf16_dequant_error": float(
            (out.cpu().t().float() - expert.float().cpu()).abs().max().item()),
        "code_min": int(low.min().item()),
        "code_max": int(low.max().item()),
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


def projected_limit(gb_s: float, tokens: int) -> dict:
    memory_ms = TOTAL_MODEL_BYTES / (gb_s * 1e6)
    compute_ms = tokens * FLOPS_PER_TOKEN / (COMPUTE_PEAK_TF_S * 1e9)
    floor_ms = max(memory_ms, compute_ms)
    flops = tokens * FLOPS_PER_TOKEN
    return {
        "tokens": tokens,
        "memory_ms": memory_ms,
        "compute_ms": compute_ms,
        "bound": "memory" if memory_ms > compute_ms else "compute",
        "fraction_limit": flops / (floor_ms * 1e-3) / 500e12,
        "compute_fraction_limit": COMPUTE_PEAK_TF_S / 500.0,
    }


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
        "rb3_probe_reference", args.problem / "reference.py")
    reference_module.T = 17
    with torch.device("cuda:0"):
        reference = reference_module.Model(*reference_module.get_init_inputs()).eval()

    report = {
        "kind": "int8_rb3_packed_native_stream_probe",
        "scope": ("Native packed W1 INT8+3bit / W2 INT8-only read-dequant probe only. "
                  "No GEMM, routing, memcheck, correctness gate, candidate, official "
                  "score, or speedup claim."),
        "candidate": False,
        "native_status": "probe_only",
        "device_uuid": REQUIRED_GPU_UUID,
        "physical_index": PHYSICAL_INDEX,
        "w1_bytes_per_weight": W1_BYTES_PER_WEIGHT,
        "w2_bytes_per_weight": W2_BYTES_PER_WEIGHT,
        "packed_layout": {
            "high": "[experts, K, M] int8, M contiguous",
            "residual": ("[experts, K/128, M, 48] uint8; per (block, m) three "
                         "16-byte bit planes; plane p bit j is code bit p of k=8*byte+j"),
            "scale": "[experts, K/128, M] fp32",
        },
        "script_sha256": file_sha(Path(__file__)),
        "cuda_source_sha256": file_sha(TOOLS / "int8_rb3_packed_probe.cu"),
        "r030_script_sha256": R030_SHA256,
        "r036_script_sha256": R036_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "hypotheses": {
            "H1_min_w1_packed_read_gb_s": 1350.0,
            "H2_max_w1_dequant_overhead_ratio": 1.30,
            "H3_min_mixed_dequant_gb_s": 1350.0,
            "H4_bitwise_dequant_equal_r030": True,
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
                     and report["bit_exact_real_expert"]["equal"]
                     and report["bit_exact_real_expert"]["packed_reference_equal_r030"])
        if not bit_exact:
            report["status"] = "failed"
            report["passed"] = False
            return 1

        experts, m1, k1, m2, k2 = args.experts, 4096, 4096, 4096, 2048
        generator = torch.Generator(device="cuda").manual_seed(11)
        high1 = torch.randint(-127, 128, (experts, k1, m1), generator=generator,
                              dtype=torch.int8, device=device)
        lo3 = torch.randint(0, 256, (experts, k1 // TILE, m1, 48),
                            generator=generator, dtype=torch.uint8, device=device)
        scale1 = torch.full((experts, k1 // TILE, m1), 0.001953125,
                            dtype=torch.float32, device=device)
        high2 = torch.randint(-127, 128, (experts, k2, m2), generator=generator,
                              dtype=torch.int8, device=device)
        scale2 = torch.full((experts, k2 // TILE, m2), 0.001953125,
                            dtype=torch.float32, device=device)
        flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)

        w1_bytes = experts * k1 * m1 * W1_BYTES_PER_WEIGHT
        w2_bytes = experts * k2 * m2 * W2_BYTES_PER_WEIGHT
        ext = extension()
        functions = {
            "w1_packed_read": lambda: ext.bench_rb3_read(high1, lo3, scale1, experts),
            "w1_packed_dequant": lambda: ext.bench_rb3_dequant(high1, lo3, scale1, experts),
            "w2_packed_read": lambda: ext.bench_high_read(high2, scale2, experts),
            "w2_packed_dequant": lambda: ext.bench_high_dequant(high2, scale2, experts),
            "mixed_dequant": lambda: (ext.bench_rb3_dequant(high1, lo3, scale1, experts),
                                      ext.bench_high_dequant(high2, scale2, experts)),
            "mixed_read": lambda: (ext.bench_rb3_read(high1, lo3, scale1, experts),
                                   ext.bench_high_read(high2, scale2, experts)),
        }
        # Drive the GPU to its sustained clocks before sampling round boundaries.
        for _ in range(50):
            functions["mixed_dequant"]()
        torch.cuda.synchronize()
        report["clocks_after_stabilize"] = clocks()
        rounds = []
        order = ["w1_packed_read", "w1_packed_dequant", "w2_packed_read",
                 "w2_packed_dequant", "mixed_read", "mixed_dequant"]
        for round_index in range(args.rounds):
            before = clocks()
            active = list(order)
            if round_index % 2:
                active = list(reversed(active))
            measurements = {}
            for name in active:
                values = timed(functions[name], args.samples, args.warmup, flush)
                measurements[name] = {
                    "median_ms": statistics.median(values),
                    "min_ms": min(values),
                    "max_ms": max(values),
                }
            after = clocks()
            valid = before is not None and before == after
            for name, item in measurements.items():
                if name.startswith("w1_"):
                    byte_count = w1_bytes
                elif name.startswith("w2_"):
                    byte_count = w2_bytes
                else:
                    byte_count = w1_bytes + w2_bytes
                item["effective_gb_s"] = byte_count / (item["median_ms"] * 1e-3) / 1e9
            w1_ratio = (measurements["w1_packed_dequant"]["median_ms"]
                        / measurements["w1_packed_read"]["median_ms"])
            rounds.append({
                "round": round_index,
                "order": active,
                "clocks_before": before,
                "clocks_after": after,
                "clock_matched": valid,
                "measurements": measurements,
                "w1_dequant_overhead_ratio": w1_ratio,
            })
            report["stream"] = {
                "experts": experts,
                "W1": {"M": m1, "K": k1, "bytes": w1_bytes},
                "W2": {"M": m2, "K": k2, "bytes": w2_bytes},
                "rounds": rounds,
            }
            save()

        valid_rounds = [item for item in rounds if item["clock_matched"]]
        if not valid_rounds:
            report["status"] = "failed"
            report["passed"] = False
            report["failure"] = "No round had identical clocks before and after"
            return 1
        w1_read = statistics.median(
            item["measurements"]["w1_packed_read"]["effective_gb_s"]
            for item in valid_rounds)
        w1_dequant = statistics.median(
            item["measurements"]["w1_packed_dequant"]["effective_gb_s"]
            for item in valid_rounds)
        w2_read = statistics.median(
            item["measurements"]["w2_packed_read"]["effective_gb_s"]
            for item in valid_rounds)
        w2_dequant = statistics.median(
            item["measurements"]["w2_packed_dequant"]["effective_gb_s"]
            for item in valid_rounds)
        mixed_dequant = statistics.median(
            item["measurements"]["mixed_dequant"]["effective_gb_s"]
            for item in valid_rounds)
        mixed_read = statistics.median(
            item["measurements"]["mixed_read"]["effective_gb_s"]
            for item in valid_rounds)
        overhead = statistics.median(
            item["w1_dequant_overhead_ratio"] for item in valid_rounds)
        h1 = w1_read >= report["hypotheses"]["H1_min_w1_packed_read_gb_s"]
        h2 = overhead <= report["hypotheses"]["H2_max_w1_dequant_overhead_ratio"]
        h3 = mixed_dequant >= report["hypotheses"]["H3_min_mixed_dequant_gb_s"]
        report["summary"] = {
            "valid_rounds": len(valid_rounds),
            "total_rounds": len(rounds),
            "w1_packed_read_gb_s": w1_read,
            "w1_packed_dequant_gb_s": w1_dequant,
            "w2_packed_read_gb_s": w2_read,
            "w2_packed_dequant_gb_s": w2_dequant,
            "mixed_read_gb_s": mixed_read,
            "mixed_dequant_gb_s": mixed_dequant,
            "w1_dequant_overhead_ratio": overhead,
            "H1_passed": h1,
            "H2_passed": h2,
            "H3_passed": h3,
            "H4_passed": bit_exact,
        }
        report["projection"] = {
            "note": ("Uniform full-weight streaming ceiling from the measured mixed "
                     "dequant bandwidth; excludes activations, routing, output writes, "
                     "and the T=1 9-expert working set. Not a score prediction."),
            "mixed_dequant_gb_s": mixed_dequant,
            "shapes": [projected_limit(mixed_dequant, tokens)
                       for tokens in (4096, 4127, 8192, 512, 1000)],
        }
        report["status"] = "completed"
        report["passed"] = bool(h1 and h2 and h3 and bit_exact)
        return 0 if report["passed"] else 1
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    raise SystemExit(main())
