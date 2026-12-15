#!/usr/bin/env python3
"""Single-expert A-side fused rb3 dequant + BF16 MMA prototype (diagnostic only).

Places the packed INT8+rb3 weights on operand A ([4096 output channels, K]) and
the token rows on N, matching the C010 grouped-GEMM dataflow. With one N-tile
each expert's weights are decoded exactly once per K pass, instead of once per
token M-tile as in the R038-R040 B-side probe. No routing, no W2, no SiLU, no
candidate, no official score.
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
N = 4096
_EXTENSION = None


def extension():
    global _EXTENSION
    if _EXTENSION is None:
        from torch.utils.cpp_extension import load
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
        _EXTENSION = load(
            name="int8_rb3_fused_a_gemm_probe_ext",
            sources=[str(TOOLS / "int8_rb3_fused_a_gemm_probe.cu")],
            build_directory=os.environ.get("KERNELBENCH_BUILD_DIR"),
            extra_include_paths=[str(CUTLASS_INCLUDE)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"],
            verbose=os.environ.get("GLM_MOE_VERBOSE") == "1",
        )
    return _EXTENSION


def make_header(high_t: torch.Tensor, packed: torch.Tensor,
                scales_t: torch.Tensor) -> torch.Tensor:
    values = [high_t.data_ptr(), packed.data_ptr(), scales_t.data_ptr(),
              K, N, 1]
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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

    expert = reference.w1_routed[0].detach()
    high, low, scales, quant_diag = r037.int8_int4.quantize_int8_int4_blocks(
        expert, residual_bits=3)
    expected = r037.int8_int4.dequantize_int8_int4_blocks_to_bf16(
        high, low, scales, residual_bits=3)
    high_t, packed, scales_t = r037.pack_expert(
        high.reshape(expert.shape), low.reshape(expert.shape), scales)
    weights_dequant = r037.dequant_from_packed(high_t, packed, scales_t)
    pack_exact = bool(torch.equal(
        weights_dequant.t().contiguous().cpu(), expected.cpu()))

    # CUTLASS B is ColumnMajor(K): memory offset k + n*K holds B[k,n] = W1[n,k].
    # The expert itself [N,K] row-major has exactly that byte order, so the
    # fused packed `hi` and the plain BF16 baseline both point at the [N,K]
    # buffers directly.
    high_gemm = high.reshape(expert.shape).contiguous()
    weights_nk = expected.contiguous()
    del high_t, weights_dequant

    high_gemm = high_gemm.to(device)
    packed = packed.to(device)
    scales_t = scales_t.to(device)
    weights_nk = weights_nk.to(device)
    header = make_header(high_gemm, packed, scales_t)
    del reference, expert, high, low, scales, expected
    torch.cuda.empty_cache()

    report = {
        "kind": "int8_rb3_fused_dequant_a_side_gemm_probe",
        "variant": "weights_as_A_row_major_tokens_as_N",
        "orientation": ("A = packed rb3 weights [M=4096 output channels, K]; "
                        "B = x [N=tokens, K] ColumnMajor(K); C/D RowMajor "
                        "[M, N]. Matches C010's first-grouped-GEMM dataflow so "
                        "each expert's A is decoded once per N-tile."),
        "predecessor": ("r039/int8_rb3_fused_gemm_probe_v2.cu@" +
                        r037.file_sha(TOOLS / "int8_rb3_fused_gemm_probe_v2.cu")),
        "scope": ("Single-expert W1 A-side fused dequant+BF16 MMA prototype "
                  "only. No routing, W2, SiLU, grouped schedule, memcheck, "
                  "correctness gate, candidate, official score or speedup "
                  "claim."),
        "candidate": False,
        "native_status": "probe_only",
        "device_uuid": REQUIRED_GPU_UUID,
        "physical_index": PHYSICAL_INDEX,
        "shape": {"K": K, "M": N},
        "script_sha256": r037.file_sha(Path(__file__)),
        "cuda_source_sha256": r037.file_sha(
            TOOLS / "int8_rb3_fused_a_gemm_probe.cu"),
        "r037_source_sha256": r037.file_sha(TOOLS / "int8_rb3_packed_stream_probe.py"),
        "r030_script_sha256": r037.R030_SHA256,
        "reference_sha256": r037.REFERENCE_SHA256,
        "quantization": quant_diag,
        "packed_reference_equal_r030": pack_exact,
        "hypotheses": {
            "H9_a_side_fused_equal_plain_bitwise": True,
            "H10_max_fused_over_plain_time_ratio_at_n_ge_512": 0.80,
        },
        "correctness": [],
        "timing": [],
        "shared_storage_bytes": None,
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
        report["shared_storage_bytes_plain"] = int(
            ext.shared_storage_bytes_plain())
        save()

        generator = torch.Generator(device="cuda").manual_seed(23)
        correctness_passed = True
        for m in (128, 200, 256, 512, 4096):
            x = (torch.randn(m, K, generator=generator, dtype=torch.bfloat16,
                             device=device) * 0.02)
            fused = ext.fused_w1_gemm(x, header)
            plain = ext.plain_w1_gemm(x, weights_nk)
            torch_ref = torch.matmul(x, weights_nk.t())
            fp32_ref = torch.matmul(x.float(), weights_nk.t().float())
            # Kernels return C[M=4096, N=tokens] row-major, i.e. [4096, m].
            torch_ref_t = torch_ref.t().contiguous()
            fp32_ref_t = fp32_ref.t().contiguous()
            exact_fused_plain = bool(torch.equal(fused, plain))
            item = {
                "m": m,
                "exact_fused_plain": exact_fused_plain,
                "fused_vs_plain": tensor_error(fused, plain),
                "fused_vs_torch_bf16": tensor_error(fused, torch_ref_t),
                "fused_vs_fp32": tensor_error(fused, fp32_ref_t),
                "plain_vs_torch_bf16": tensor_error(plain, torch_ref_t),
                "reference_abs_max": float(torch_ref.float().abs().max().item()),
            }
            report["correctness"].append(item)
            save()
            if not exact_fused_plain or not item["fused_vs_torch_bf16"]["finite"]:
                correctness_passed = False
            del x, fused, plain, torch_ref, fp32_ref, torch_ref_t, fp32_ref_t
            torch.cuda.empty_cache()

        if not correctness_passed or not pack_exact:
            report["status"] = "failed_correctness"
            report["passed"] = False
            save()
            return 1

        functions = {}
        outputs = {}
        inputs = {}
        for m in (128, 256, 512, 4096):
            x = (torch.randn(m, K, generator=generator, dtype=torch.bfloat16,
                             device=device) * 0.02)
            inputs[m] = x
            fused_out = torch.empty((N, m), dtype=torch.bfloat16, device=device)
            plain_out = torch.empty((N, m), dtype=torch.bfloat16, device=device)
            outputs[m] = (fused_out, plain_out)
            functions[(m, "fused")] = (
                lambda m=m, x=x, o=fused_out: ext.fused_w1_gemm_into(x, header, o))
            functions[(m, "plain")] = (
                lambda m=m, x=x, o=plain_out: ext.plain_w1_gemm_into(
                    x, weights_nk, o))

        # Drive sustained clocks before sampling round boundaries.
        for _ in range(200):
            functions[(4096, "plain")]()
        torch.cuda.synchronize()
        report["clocks_after_stabilize"] = r037.clocks()
        flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)

        rounds = []
        for round_index in range(args.rounds):
            before = r037.clocks()
            measurements = {}
            order = [(m, kind) for m in (128, 256, 512, 4096)
                     for kind in ("fused", "plain")]
            if round_index % 2:
                order = list(reversed(order))
            for m, kind in order:
                values = timed(functions[(m, kind)], args.samples, args.warmup,
                               flush)
                measurements[f"{m}:{kind}"] = {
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

        for m in (128, 256, 512, 4096):
            fused_ms = statistics.median(
                item["measurements"][f"{m}:fused"]["median_ms"]
                for item in valid_rounds)
            plain_ms = statistics.median(
                item["measurements"][f"{m}:plain"]["median_ms"]
                for item in valid_rounds)
            flops = 2.0 * m * N * K
            report["timing"].append({
                "m": m,
                "fused_ms": fused_ms,
                "plain_ms": plain_ms,
                "fused_over_plain_time_ratio": fused_ms / plain_ms,
                "fused_tf_s": flops / (fused_ms * 1e-3) / 1e12,
                "plain_tf_s": flops / (plain_ms * 1e-3) / 1e12,
                "valid_rounds": len(valid_rounds),
            })
        report["rounds"] = rounds

        m256 = next(item for item in report["timing"] if item["m"] == 256)
        m512 = next(item for item in report["timing"] if item["m"] == 512)
        m4096 = next(item for item in report["timing"] if item["m"] == 4096)
        max_ratio_large = max(item["fused_over_plain_time_ratio"]
                              for item in report["timing"] if item["m"] >= 512)
        report["summary"] = {
            "max_fused_over_plain_time_ratio_large": max_ratio_large,
            "fused_over_plain_time_ratio_m512": m512[
                "fused_over_plain_time_ratio"],
            "fused_over_plain_time_ratio_m4096": m4096[
                "fused_over_plain_time_ratio"],
            "fused_tf_s_m256": m256["fused_tf_s"],
            "fused_tf_s_m512": m512["fused_tf_s"],
            "fused_tf_s_m4096": m4096["fused_tf_s"],
            "plain_tf_s_m4096": m4096["plain_tf_s"],
            "valid_rounds": len(valid_rounds),
            "H9_passed": all(item["exact_fused_plain"]
                             for item in report["correctness"]),
            "H10_ratio_passed": max_ratio_large <= 0.80,
        }
        report["status"] = "completed"
        report["passed"] = bool(report["summary"]["H9_passed"]
                                and report["summary"]["H10_ratio_passed"])
        save()
        return 0 if report["passed"] else 0
    except Exception as error:  # keep the raw failure recorded
        report["status"] = "error"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
