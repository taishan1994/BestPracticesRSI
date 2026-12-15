#!/usr/bin/env python3
"""Standalone heterogeneous grouped FP8 numerical probe; never a speed or MoE gate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import traceback

UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
import torch  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--calls", type=int, default=2)
    parser.add_argument("--host-problem-shapes", choices=("both", "provided", "omitted"),
                        default="both",
                        help="Run host-problem-shapes branches in this process or separately")
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("--calls must be positive")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.build.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    directory = Path(__file__).resolve().parent
    fp8 = load_module("sm120_fp8_probe_numerics", args.project / "benchmarks/tools/fp8_numerics.py")
    report = {
        "kind": "standalone_native_grouped_interface_probe",
        "device_uuid": UUID, "status": "initialized",
        "calls": args.calls, "host_problem_shapes_mode": args.host_problem_shapes,
        "host_shape_branches": {"both": [True, False], "provided": [True],
                                "omitted": [False]}[args.host_problem_shapes],
        "source_sha256": hashlib.sha256((directory / "probe.cu").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numerical_helper_sha256": hashlib.sha256(Path(fp8.__file__).read_bytes()).hexdigest(),
        "timing": "not_measured",
        "cases": [],
    }
    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)
    save()
    try:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one GPU6 device")
        if str(torch.cuda.get_device_properties(0).uuid) != UUID.removeprefix("GPU-"):
            raise RuntimeError("Physical GPU UUID mismatch")
        previous = os.environ.get("KERNELBENCH_BUILD_DIR")
        os.environ["KERNELBENCH_BUILD_DIR"] = str(args.build.resolve())
        include_flags = [
            "-I" + str(args.repo / "third_party/cutlass-4.3.5" / path)
            for path in ("include", "tools/util/include")
        ]
        try:
            extension = torch.utils.cpp_extension.load(
                name="glm_sm120_fp8_grouped_probe",
                sources=[str(directory / "probe.cu")],
                build_directory=str(args.build.resolve()),
                extra_cflags=["-O3", *include_flags],
                extra_cuda_cflags=["-O3", "-lineinfo", *include_flags],
            )
        finally:
            if previous is None:
                os.environ.pop("KERNELBENCH_BUILD_DIR", None)
            else:
                os.environ["KERNELBENCH_BUILD_DIR"] = previous
        torch.manual_seed(2026)
        m, k, groups, rows = 256, 256, 5, [1, 3, 0, 129, 128]
        a_q, a_s, _ = fp8.quantize_blocks(torch.randn(groups, m, k, device="cuda") * 0.05)
        b_q, b_s, expected = [], [], []
        for index, n in enumerate(rows):
            if n:
                b = torch.randn(n, k, device="cuda") * 0.25
                # Deliberately distinguish groups, reduction blocks and finite scales.
                b[:, :128] *= index + 1
                q, s, _ = fp8.quantize_blocks(b)
            else:
                q = torch.empty((0, k), dtype=torch.float8_e4m3fn, device="cuda")
                s = torch.empty((0, k // 128), dtype=torch.float32, device="cuda")
            b_q.append(q)
            b_s.append(s)
            expected.append(fp8.block_scaled_matmul(a_q[index], a_s[index], q, s).t().contiguous())
        report["problem"] = {"groups": groups, "m": m, "k": k, "n": rows,
                             "scale_granularity_m_n_k": [1, 1, 128],
                             "scale_storage": "K-major both operands"}
        save()
        all_passed = True
        with torch.no_grad():
            for index in range(args.calls):
                for supply_host_shapes in report["host_shape_branches"]:
                    label = f"call{index}_host_shapes_{int(supply_host_shapes)}"
                    report["current_call"] = {"label": label, "stage": "before_extension_call"}
                    save()
                    print("starting_" + label, flush=True)
                    actual = extension.probe_grouped(a_q, a_s, b_q, b_s, supply_host_shapes)
                    torch.cuda.synchronize()
                    records = []
                    for group, n in enumerate(rows):
                        output = actual[group].float()
                        truth = expected[group]
                        max_abs = float((output - truth).abs().max()) if n else None
                        finite = bool(torch.isfinite(output).all())
                        passed = bool(torch.allclose(output, truth, atol=0.005, rtol=0.003)) and finite
                        records.append({"group": group, "n": n, "max_abs": max_abs,
                                        "finite": finite, "passed": passed,
                                        "shape": list(output.shape)})
                        all_passed = all_passed and passed
                    record = {"call": index, "host_problem_shapes": supply_host_shapes,
                              "passed": all(item["passed"] for item in records), "groups": records}
                    report["cases"].append(record)
                    report["status"] = "running"
                    save()
                    print(json.dumps(record), flush=True)
        report["status"] = "completed"
        report["passed"] = all_passed
    except BaseException:
        report["status"] = "failed"
        report["exception"] = traceback.format_exc()
        raise
    finally:
        save()
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
