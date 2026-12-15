"""Small feedback for C001; this does not replace official check.py."""
import argparse
import json
import time
from pathlib import Path

import torch

from src.eval.correctness import check_correctness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import reference
    import solution

    reference.T = args.tokens
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    ref = reference.Model(*reference.get_init_inputs()).to(device).eval()
    candidate = solution.Model(*reference.get_init_inputs()).to(device).eval()
    candidate.load_state_dict(ref.state_dict(), strict=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    inputs = [t.to(device) for t in reference.get_inputs()]
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        expected = ref(*inputs)
        actual = candidate(*inputs)
    torch.cuda.synchronize()
    ok, message = check_correctness(
        expected.float(), actual.float(), dtype=torch.bfloat16,
        override={"bfloat16": 0.08},
    )
    result = {
        "candidate": "c001-cublas-grouped",
        "tokens": args.tokens,
        "seed": args.seed,
        "passed": bool(ok),
        "message": message,
        "max_abs": (expected.float() - actual.float()).abs().max().item(),
        "mean_abs": (expected.float() - actual.float()).abs().mean().item(),
        "elapsed_s": time.perf_counter() - start,
        "device": torch.cuda.get_device_name(0),
        "device_uuid": "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    }
    print(json.dumps(result, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
