"""Paired timing with identical parameters and inputs across launch sizes."""
import json
from statistics import median
import torch
import reference
import solution


def sample(model, context, seed, blocks, steps):
    model.single_launch_decode.blocks_per_sm = blocks
    h = reference.init_token(model.cfg, seed)
    state = reference.init_state_attn(model.cfg, context, seed)
    h, state = model.step(h, state)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        h, state = model.step(h, state)
    end.record()
    end.synchronize()
    return start.elapsed_time(end)/steps, h, state


def main():
    cfg = reference.Config()
    oracle = reference.Model(cfg).cuda().eval()
    model = solution.Model(cfg).cuda().eval()
    model.load_state_dict(oracle.state_dict(), strict=True)
    del oracle
    result = []
    with torch.no_grad():
        for context in (2048,8192,16384):
            latencies = {k: [] for k in (1,2,3,4)}
            for seed in (11,27,41,64,76,89):
                order = (1,2,3,4) if seed%2 else (4,3,2,1)
                observations = {b: sample(model,context,seed,b,16) for b in order}
                _, hidden, state = observations[2]
                for b, (elapsed, alt, other) in observations.items():
                    if not torch.equal(hidden, alt):
                        raise ValueError(f"Different hidden: {context=} {seed=} {b=}")
                    for x,y in zip(state,other):
                        for key in x.keys() & y.keys() - {"_kld_cache"}:
                            if not torch.equal(x[key],y[key]):
                                raise ValueError(f"Different state: {context=} {seed=} {b=} {key=}")
                    latencies[b].append(elapsed)
            result.append(dict(context=context, samples=latencies,
                               medians_ms={key:median(values) for key,values in latencies.items()}))
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
