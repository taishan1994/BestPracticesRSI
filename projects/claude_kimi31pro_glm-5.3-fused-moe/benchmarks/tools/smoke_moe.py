#!/usr/bin/env python3
"""Small feedback gate using the unmodified official task implementation."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 512])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    problem = args.problem.resolve()
    bench_root = problem.parents[1]
    sys.path.insert(0, str(bench_root))
    sys.path.insert(0, str(problem))

    from src.eval import cuda_language
    from src.eval.correctness import check_correctness
    import reference

    report = {"problem": str(problem), "seed": args.seed, "tokens": args.tokens}
    meta = yaml.safe_load((problem / "problem.yaml").read_text())
    source = cuda_language.collect_solution_sources(problem)
    for forbidden in meta.get("forbidden", []):
        if re.search(re.escape(forbidden), source):
            raise RuntimeError(f"forbidden operation: {forbidden}")
    ok, messages, language = cuda_language.check_cuda_language(source, meta)
    report["language"] = language
    if not ok:
        raise RuntimeError("; ".join(messages))
    print(f"cuda_language: ok framework={language['framework']}", flush=True)

    import solution

    results = []
    try:
        for tokens in args.tokens:
            reference.T = tokens
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
            print(f"T={tokens}: reference ready", flush=True)
            sol = solution.Model(*reference.get_init_inputs()).cuda().eval()
            sol.load_state_dict(ref.state_dict(), strict=True)
            print(f"T={tokens}: solution ready", flush=True)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            inputs = [tensor.cuda() for tensor in reference.get_inputs()]
            with torch.no_grad():
                expected = ref(*inputs)
                actual = sol(*inputs)
            ok, message = check_correctness(expected.float(), actual.float(), dtype=torch.bfloat16,
                                            override=meta.get("tolerance"))
            difference = (actual.float() - expected.float()).abs()
            result = {
                "T": tokens,
                "passed": bool(ok),
                "message": message,
                "max_abs": difference.max().item(),
                "mean_abs": difference.mean().item(),
                "reference_mean_abs": expected.float().abs().mean().item(),
                "finite": bool(torch.isfinite(actual).all().item()),
            }
            results.append(result)
            print(json.dumps(result), flush=True)
            del ref, sol, inputs, expected, actual, difference
            torch.cuda.empty_cache()
            if not ok:
                break
    finally:
        report["results"] = results
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if len(results) == len(args.tokens) and all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
