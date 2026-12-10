"""Collect GPU globaltimer intervals from the instrumented cooperative binary."""
import json
from statistics import median

import torch
import reference
import solution


def main():
    cfg = reference.Config()
    master = reference.Model(cfg).cuda().eval()
    model = solution.Model(cfg).cuda().eval()
    model.load_state_dict(master.state_dict(), strict=True)
    del master
    names = ("kda_moe_0", "kda_moe_1", "kda_moe_2", "mla_qkv_and_cache",
             "mla_score_and_value_tiles", "mla_merge", "mla_absorb_value",
             "mla_output_projection", "last_moe", "last_residual")
    rows = []
    with torch.no_grad():
        for length in (2048,8192,16384):
            for blocks in (2,3):
                model.single_launch_decode.blocks_per_sm = blocks
                times = torch.empty(30, dtype=torch.int64, device="cuda")
                model.single_launch_decode.trace = times.data_ptr()
                inp = reference.init_token(cfg, 27)
                state = reference.init_state_attn(cfg, length, 27)
                inp, state = model.step(inp,state)
                samples = []
                for i in range(12):
                    inp,state = model.step(inp,state)
                    row = times.tolist()
                    delta = [(b-a)/1000 for a,b in zip(row[:10],row[1:11])]
                    if not all(a > 0 for a in delta):
                        raise RuntimeError((length,blocks,i,row))
                    sample = dict(zip(names,delta))
                    for layer in range(4):
                        start = 12 + 5*layer if layer < 3 else 26
                        routed, gate_up, activation, down = row[start:start+4]
                        sample[f"moe_{layer}_gate_up"] = (gate_up-routed)/1000
                        sample[f"moe_{layer}_activation"] = (activation-gate_up)/1000
                        sample[f"moe_{layer}_down"] = (down-activation)/1000
                        if layer < 3:
                            sample[f"kda_{layer}"] = (row[start-1]-row[layer])/1000
                    samples.append(sample)
                rows.append(dict(context=length, blocks_per_sm=blocks, samples=samples,
                                 medians_us={k:median(row[k] for row in samples) for k in samples[0]}))
    print(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()
