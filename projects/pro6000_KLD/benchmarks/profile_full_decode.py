"""Capture warmed decode launches for the replay or frozen timing windows."""
import argparse
import json

import torch
import reference
import solution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-windows", action="store_true",
                        help="Take context lengths and decode counts from the frozen shapes module")
    args = parser.parse_args()
    windows = [(2048, 16), (8192, 16), (16384, 16)]
    if args.frozen_windows:
        from shapes import SHAPES

        windows = [(shape["context_len"], shape["steps"]) for shape in SHAPES]
    cfg = reference.Config()
    oracle = reference.Model(cfg).cuda().eval()
    model = solution.Model(cfg).cuda().eval()
    model.load_state_dict(oracle.state_dict(), strict=True)
    del oracle
    runs = []
    final_lengths = []
    with torch.no_grad():
        for length, steps in windows:
            h = reference.init_token(cfg, 27)
            state = reference.init_state_attn(cfg, length, 27)
            model.step(h, reference.init_state(cfg, length, 7))
            runs.append((h, state, steps))
        torch.cuda.synchronize()
        api = torch.cuda.cudart()
        api.cudaProfilerStart()
        for h, state, steps in runs:
            for _ in range(steps):
                h, state = model.step(h, state)
            final_lengths.append(state[3]["c_kv"].shape[0])
        torch.cuda.synchronize()
        api.cudaProfilerStop()
    print(json.dumps({"expected_launches": sum(steps for _, steps in windows),
                      "final_lengths": final_lengths}))


if __name__ == "__main__":
    main()
