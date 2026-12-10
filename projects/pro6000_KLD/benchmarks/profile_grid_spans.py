"""Measure representative CTA arrival and release times around grid barriers."""
import json
import os
from statistics import median

import torch
import reference
import solution


def summarize(trace, names, execution_order, segments):
    values = trace.cpu()
    nonzero = int(torch.count_nonzero(values))
    blocks, remainder = divmod(nonzero, 2 * len(execution_order))
    if not blocks or remainder or len(values) < 2 * len(names) * blocks:
        raise RuntimeError("Incomplete barrier trace")
    shape_size = 2 * len(names) * blocks
    entries = values[:shape_size].reshape(len(names), 2, blocks)
    valid = torch.zeros(len(names), dtype=torch.bool)
    valid[execution_order] = True
    if (torch.any(entries[valid] == 0) or torch.any(entries[~valid] != 0)
            or torch.any(values[shape_size:] != 0)):
        raise RuntimeError("Incomplete or unexpected barrier trace")
    arrival, released = entries.unbind(1)
    start = arrival.amin(dim=1, keepdim=True)
    arrivals = (arrival - start).double() / 1000
    waits = (released - arrival).double() / 1000
    if torch.any(waits < 0):
        raise RuntimeError("A barrier release preceded its arrival")
    metrics = {
        "arrival_span_us": arrivals.amax(dim=1),
        "arrival_p95_minus_p05_us": torch.quantile(arrivals, 0.95, dim=1)
        - torch.quantile(arrivals, 0.05, dim=1),
        "wait_p50_us": torch.quantile(waits, 0.50, dim=1),
        "wait_max_us": waits.amax(dim=1),
        "latest_to_release_p50_us":
            (released.double().median(dim=1).values - arrival.amax(dim=1)) / 1000,
    }
    rows = [{key: float(data[i]) for key, data in metrics.items()} for i in range(len(names))]
    for before, after in zip(execution_order, execution_order[1:]):
        between = arrival[after] - released[before]
        if torch.any(between < 0):
            raise RuntimeError(f"Barrier order regressed: {names[before]} -> {names[after]}")
        rows[after]["between_barriers_p50_us"] = float(between.double().median()) / 1000
        rows[after]["between_barriers_max_us"] = float(between.max()) / 1000
    spans = {}
    for name, (begin, end) in segments.items():
        elapsed = (arrival[end] - released[begin]).double() / 1000
        spans[name] = {
            "cta_p50_us": float(elapsed.median()),
            "cta_max_us": float(elapsed.max()),
            "envelope_us": float(arrival[end].max() - released[begin].min()) / 1000,
        }
    return blocks, rows, spans


def main():
    kda = ("qkvg", "projection_finish", "recurrent", "output_projection")
    moe = ("router_logits", "router_top8", "gate_up", "activation", "down")
    names = [f"kda.{i}.{stage}" for i in range(3) for stage in kda]
    names += [f"moe.{i}.{stage}" for i in range(4) for stage in moe]
    names += ["mla.qkv", "mla.qkv_finish", "mla.prepare", "mla.tiles",
              "mla.combine", "mla.value", "mla.value_finish", "mla.output"]
    path = [i for layer in range(3) for interval in
            (range(4*layer,4*layer+4),range(12+5*layer,17+5*layer)) for i in interval]
    path.extend(range(32,40))
    path.extend(range(27,32))
    flags = set(os.environ.get("KLD_COMPILE_FLAGS", "").split())
    omit = set()
    if ("-DKLD_KDA_TILE_QKVG" in flags or
            ("-DKLD_KDA_FUSED_PROJECTION_FINISH" in flags and "-DKLD_WIDE_RECURRENT" not in flags)):
        omit.update(range(1,12,4))
    if "-DKLD_MOE_ACTIVATION" in flags:
        omit.update(range(14,32,5))
    path = [i for i in path if i not in omit]
    segments = {}
    for layer in range(4):
        router = 12 + 5 * layer
        gate_up = router + 2
        if gate_up in path:
            segments[f"moe.{layer}.through_gate_up"] = (path[path.index(router)-1], gate_up)
    segments["mla.through_combine"] = (names.index("mla.prepare"), names.index("mla.combine"))
    top8_scope = os.environ.get("KLD_GRID_TOP8_SCOPE", "grid")
    cfg = reference.Config()
    source = reference.Model(cfg).cuda().eval()
    candidate = solution.Model(cfg).cuda().eval()
    candidate.load_state_dict(source.state_dict(), strict=True)
    del source
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    trace = torch.empty(len(names)*2*4*sms, dtype=torch.int64, device="cuda")
    candidate.single_launch_decode.trace = trace.data_ptr()
    results = []
    with torch.no_grad():
        for context in (2048, 8192, 16384):
            h = reference.init_token(cfg, 27)
            state = reference.init_state_attn(cfg, context, 27)
            for _ in range(3):
                h, state = candidate.step(h, state)
            samples = []
            segment_samples = []
            for _ in range(12):
                trace.zero_()
                h, state = candidate.step(h, state)
                blocks, rows, spans = summarize(trace, names, path, segments)
                samples.append(rows)
                segment_samples.append(spans)
            medians = {
                name: {metric: round(median(sample[i][metric] for sample in samples), 3)
                       for metric in samples[0][i]}
                for i, name in enumerate(names) if i not in omit
            }
            if top8_scope == "cta":
                for name in names:
                    if name.endswith(".router_top8"):
                        medians[name].pop("latest_to_release_p50_us")
            for before, after in zip(path, path[1:]):
                medians[names[after]]["from_previous_release"] = names[before]
            segment_medians = {
                name: {metric: round(median(sample[name][metric] for sample in segment_samples), 3)
                       for metric in segment_samples[0][name]}
                | {"from_release": names[begin], "to_arrival": names[end]}
                for name, (begin, end) in segments.items()
            }
            results.append(dict(context=context, blocks=blocks, samples=len(samples),
                                top8_scope=top8_scope, omitted_barriers=[names[i] for i in sorted(omit)],
                                barriers=medians, segments=segment_medians))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
