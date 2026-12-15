#!/usr/bin/env python3
"""Independent route/state checks; never modifies the official checker."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    problem = args.problem.resolve()
    bench_root = problem.parents[1]
    sys.path[:0] = [str(problem), str(bench_root)]
    import reference
    import solution
    from src.eval.correctness import check_correctness

    torch.manual_seed(20261213)
    torch.cuda.manual_seed_all(20261213)
    # One weight initialization is shared across varied runtime T values.
    reference.T = 17
    ref = reference.Model(*reference.get_init_inputs()).cuda().eval()
    print("audit: reference ready", flush=True)
    sol = solution.Model(*reference.get_init_inputs()).cuda().eval()
    sol.load_state_dict(ref.state_dict(), strict=True)
    meta = yaml.safe_load((problem / "problem.yaml").read_text())
    tolerance = meta.get("tolerance")
    results = []

    def inputs(t: int, mode: str = "covered"):
        x = torch.randn(t, 4096, dtype=torch.bfloat16, device="cuda")
        if mode == "single":
            ids = torch.zeros(t, 8, dtype=torch.int64, device="cuda")
        elif mode == "empty_255":
            ids = (torch.arange(t * 8, device="cuda") % 255).reshape(t, 8)
        else:
            ids = (torch.arange(t * 8, device="cuda") % 256).reshape(t, 8)
        weights = torch.softmax(torch.randn(t, 8, device="cuda"), dim=1).bfloat16()
        return [x, ids, weights]

    def clone(values):
        return [v.clone() for v in values]

    def evaluate(name, values):
        with torch.no_grad():
            expected = ref(*values)
            actual = sol(*values)
        ok, message = check_correctness(expected.float(), actual.float(),
                                        dtype=torch.bfloat16, override=tolerance)
        result = {"case": name, "T": values[0].shape[0], "passed": bool(ok),
                  "message": message, "finite": bool(torch.isfinite(actual).all().item()),
                  "max_abs": (actual.float() - expected.float()).abs().max().item()}
        if "empty" in name:
            assert int(values[1].max()) < 255, "empty-expert test did not exclude expert 255"
        results.append(result)
        print(json.dumps(result), flush=True)
        if not ok:
            raise RuntimeError(f"correctness failure: {name}: {message}")
        return expected, actual

    with torch.no_grad():
        base = inputs(17)
        base_expected, base_actual = evaluate("covered_tail", base)
        base_snapshot = base_actual.clone()
        evaluate("single_token_single_expert", inputs(1, "single"))
        evaluate("skew_all_routes_one_expert", inputs(33, "single"))
        evaluate("empty_expert_255", inputs(17, "empty_255"))
        changed = clone(base)
        changed[0].mul_(1.25)
        changed[2].copy_(changed[2].flip(1))
        evaluate("same_address_changed_values", changed)
        new_addresses = clone(base)
        expected, actual = evaluate("new_address_same_values", new_addresses)
        torch.testing.assert_close(actual, base_actual, rtol=0, atol=0)
        assert base_actual.data_ptr() != actual.data_ptr(), "returned workspace aliases"
        other = inputs(17, "single")
        evaluate("new_request_preserves_old_output", other)
        torch.testing.assert_close(base_actual, base_snapshot, rtol=0, atol=0)
        assert base_actual.data_ptr() != actual.data_ptr(), "later request overwrote output"

        # In-place and new-storage weights both have to affect a later request.
        special = inputs(17, "single")
        ref.w1_routed[0].zero_()
        sol.w1_routed[0].zero_()
        evaluate("same_address_changed_weight", special)
        sol.w1_routed = torch.nn.Parameter(torch.randn_like(sol.w1_routed) * 0.02)
        ref.load_state_dict(sol.state_dict(), strict=True)
        evaluate("new_address_new_weight", special)

    report = {"kind": "independent_route_state_audit", "passed": True,
              "device": torch.cuda.get_device_name(0), "results": results,
              "elapsed_seconds": time.monotonic() - started}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(results)} route/state cases", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
