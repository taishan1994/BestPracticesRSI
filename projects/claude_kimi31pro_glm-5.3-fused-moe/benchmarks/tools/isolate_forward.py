#!/usr/bin/env python3
"""Single-model forward isolation with an explicit build directory; never measures speed."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
import torch  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--calls", type=int, default=10)
    args = parser.parse_args()
    problem = args.problem.resolve()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.build.mkdir(parents=True, exist_ok=True)
    os.environ["KERNELBENCH_BUILD_DIR"] = str(args.build.resolve())
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    sys.path.insert(0, str(problem))
    import reference
    report = {
        "device_uuid": UUID, "problem": str(problem), "build": str(args.build.resolve()),
        "tokens": args.tokens, "seed": args.seed, "calls": args.calls,
        "timing": "not_measured", "status": "initialized",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [problem / name for name in ("solution.py", "reference.py", "moe_fused_silu.cu")]
        },
        "records": [],
    }
    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)
    save()
    try:
        import solution
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        with torch.device("cuda:0"):
            ref = reference.Model(*reference.get_init_inputs()).eval()
            model = solution.Model(*reference.get_init_inputs()).eval()
        model.load_state_dict(ref.state_dict(), strict=True)
        for tokens in args.tokens:
            reference.T = tokens
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            inputs = [value.cuda() for value in reference.get_inputs()]
            expected = ref(*inputs)
            for index in range(args.calls):
                print(f"forward_start_tokens_{tokens}={index}", flush=True)
                actual = model(*inputs)
                torch.cuda.synchronize()
                difference = actual.float() - expected.float()
                record = {
                    "tokens": tokens, "call": index,
                    "max_abs": float(difference.abs().max().item()),
                    "max_excess": float((difference.abs() - 0.08 - 0.08 * expected.float().abs()).max().item()),
                    "finite": bool(torch.isfinite(actual).all().item()),
                    "passed": bool(torch.allclose(expected.float(), actual.float(), atol=0.08, rtol=0.08)),
                }
                report["records"].append(record)
                report["status"] = "running"
                save()
                print(json.dumps(record), flush=True)
        report["status"] = "completed"
        report["passed"] = all(item["passed"] for item in report["records"])
    except BaseException as error:
        report["status"] = "failed"
        report["exception"] = traceback.format_exc()
        raise
    finally:
        save()
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
