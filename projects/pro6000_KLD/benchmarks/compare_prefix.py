"""Interleaved absolute latency and state comparisons for decode candidates."""
import argparse
import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

import torch
import reference


def load_variant(folder, name, shared, oracle):
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(name, folder / "solution.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
    os.environ["KLD_KDA_LIBRARY"] = "/r6/cooperative_kda.so"
    os.environ["KLD_MOE_LIBRARY"] = str(shared)
    os.environ["KLD_PREFIX_LIBRARY"] = str(shared)
    os.environ["KLD_FULL_LIBRARY"] = str(shared)
    model = module.Model(oracle.cfg).cuda().eval()
    model.load_state_dict(oracle.state_dict(), strict=True)
    return model


def compare_outputs(ref, pair):
    results = {}
    for length in (2048, 8192):
        for seed in (7, 27):
            make = reference.init_state_attn if seed == 27 else reference.init_state
            h = reference.init_token(ref.cfg, seed)
            expected, expected_state = ref.step(h, make(ref.cfg, length, seed))
            for name, model in pair.items():
                actual, actual_state = model.step(h, make(ref.cfg, length, seed))
                lhs = [expected] + [s["S"] for s in expected_state[:3]] + [expected_state[3]["c_kv"]]
                rhs = [actual] + [s["S"] for s in actual_state[:3]] + [actual_state[3]["c_kv"]]
                similarity = [torch.nn.functional.cosine_similarity(a.float().flatten(),
                              b.float().flatten(), dim=0).item() for a, b in zip(lhs, rhs)]
                if not all(torch.isfinite(a).all() for a in rhs) or min(similarity) < 0.98:
                    raise RuntimeError((name, length, seed, similarity))
                results.setdefault(name, []).append({"length": length, "seed": seed, "cosine": similarity})
    return results


def compare_native_exact(cfg, models, extra_contexts=()):
    def live_state(state):
        # The backing MLA allocation can have unused rows. Compare its live views.
        return [{key: value for key, value in block.items() if key != "_kld_cache"}
                for block in state]

    results = []
    for length in dict.fromkeys((2048, 8192, 16384, *extra_contexts)):
        for seed in (27, 64):
            inputs = {name: (reference.init_token(cfg, seed), reference.init_state_attn(cfg, length, seed))
                      for name in models}
            for step in range(3):
                inputs = {name: model.step(*inputs[name]) for name, model in models.items()}
                (parent_name, (parent_hidden, parent_state)), *candidates = inputs.items()
                parent_state = live_state(parent_state)
                fields = ["hidden"] + [f"block{index}.{key}" for index, block in enumerate(parent_state)
                                       for key in block]
                parent = [parent_hidden] + [tensor for block in parent_state for tensor in block.values()]
                for name, (hidden, state) in candidates:
                    state = live_state(state)
                    if [set(block) for block in state] != [set(block) for block in parent_state]:
                        raise RuntimeError((name, parent_name, length, seed, step, "state fields"))
                    actual = [hidden] + [block[key] for block, expected in zip(state, parent_state)
                                         for key in expected]
                    for field, lhs, rhs in zip(fields, parent, actual, strict=True):
                        if lhs.dtype != rhs.dtype or not torch.equal(lhs, rhs):
                            raise RuntimeError((name, parent_name, length, seed, step, field))
                results.append(dict(length=length, seed=seed, step=step, fields=fields))
    return results


def measure(model, length, seed, steps=16):
    cfg = model.cfg
    h = reference.init_token(cfg, seed)
    state = reference.init_state(cfg, length, seed)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    start.record()
    for _ in range(steps):
        h, state = model.step(h, state)
    end.record()
    end.synchronize()
    return {"wall_ms": (time.perf_counter() - t0) * (1000 / steps),
            "event_ms": start.elapsed_time(end) / steps}


def balanced_samples(pair, length, steps, count):
    """For each seed, measure both adjacent orders with fresh initial states."""
    variants = tuple(pair)
    samples = []
    for index in range(count):
        seed = 21 + index
        first_order = variants if index % 2 == 0 else variants[::-1]
        for order in (first_order, first_order[::-1]):
            samples.append({"seed": seed, "order": order,
                            **{name: measure(pair[name], length, seed, steps) for name in order}})
    return samples


def share_decode_storage(pair):
    """Share only compatible packed weights and scratch across synchronous replays."""
    owner_name, *others = pair
    owner = pair[owner_name].single_launch_decode
    abi_queries = ("kld_projection_mma_layout", "kld_split_k", "kld_moe_mma_layout",
                   "kld_mla_tile_tokens", "kld_mla_tile_value_bytes", "kld_mla_packed_tile_min_length")

    def layout(decode):
        values = {}
        for symbol in abi_queries:
            query = getattr(decode.lib, symbol, None)
            if query is not None:
                query.argtypes, query.restype = (), ct.c_int
            values[symbol] = query() if query is not None else None
        return values

    expected = layout(owner)
    for name in others:
        other = pair[name].single_launch_decode
        if layout(other) != expected:
            raise ValueError(f"Incompatible native weight or scratch layout: {name}")
        # Native launch callables and occupancy caches remain attached to each binary.
        other.layers, other.mla, other.temporary = owner.layers, owner.mla, owner.temporary
    return {"owner": owner_name, "layout": expected}


def verify_shared_bridge(runs):
    names = ("solution.py", "cooperative_decode.py", "cooperative_kda.py", "cooperative_moe.py",
             "kda_prefix.py", "packed_gemv.py", "reference.py", "shapes.py")
    first, second = (run / "bench" for run in runs)
    for name in names:
        if (first / name).read_bytes() != (second / name).read_bytes():
            raise ValueError(f"Different native binding or fixture source: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", nargs="+", type=Path, metavar="RUN",
                        help="Two or more native benchmark run directories")
    parser.add_argument("--exact-native", action="store_true",
                        help="Require identical output and live state tensors over three decode steps")
    parser.add_argument("--exact-context", action="append", type=int, default=[],
                        help="Also start an exact native replay at this context length")
    parser.add_argument("--balanced-samples", type=int,
                        help="For two native runs, measure both orders for each seed at frozen step counts")
    parser.add_argument("--shared-decode-storage", action="store_true",
                        help="Use one packed weight and scratch allocation for the sequential timing replays")
    parser.add_argument("--candidate-blocks-per-sm", type=int, choices=range(1, 5),
                        help="Override only the second native run's requested grid residency")
    args = parser.parse_args()
    if args.exact_native and not args.native:
        parser.error("--exact-native requires --native")
    if args.exact_context and (not args.exact_native or min(args.exact_context) < 1):
        parser.error("--exact-context requires --exact-native and a positive length")
    if args.native and (len(args.native) < 2 or len({run.name for run in args.native}) != len(args.native)):
        parser.error("--native requires at least two distinct directory names")
    if args.balanced_samples is not None and (not args.native or len(args.native) != 2 or args.balanced_samples < 2):
        parser.error("--balanced-samples requires two native runs and at least two seeds")
    if args.shared_decode_storage and (not args.balanced_samples or not args.exact_native):
        parser.error("--shared-decode-storage requires balanced timing and exact native validation")
    if args.candidate_blocks_per_sm and not args.balanced_samples:
        parser.error("--candidate-blocks-per-sm requires balanced two-run timing")
    if args.shared_decode_storage:
        verify_shared_bridge(args.native)
    ref = reference.Model(reference.Config()).cuda().eval()
    if args.native:
        # Use the same current ABI-aware loader for both native binaries.
        import cooperative_decode

        pair = {run.name:load_variant(run/"bench",run.name,run/"cooperative_decode.so",ref)
                for run in args.native}
        if args.candidate_blocks_per_sm:
            pair[args.native[1].name].single_launch_decode.blocks_per_sm = args.candidate_blocks_per_sm
    else:
        pair = {
            "r7": load_variant(Path("/r7/bench"), "candidate_r7", Path("/r7/cooperative_moe.so"), ref),
            "r9": load_variant(Path("/r9/bench"), "candidate_r9", Path("/r9/kda_prefix.so"), ref),
        }
    variants = tuple(pair)
    rounds = (8 + len(variants) - 1) // len(variants)
    windows = [(2048, 16), (8192, 16), (16384, 16)]
    if args.balanced_samples:
        from shapes import SHAPES

        windows = [(shape["context_len"], shape["steps"]) for shape in SHAPES]
    results = []
    with torch.no_grad():
        correctness = compare_outputs(ref, pair)
        if args.exact_native:
            correctness["exact_native"] = compare_native_exact(ref.cfg, pair, args.exact_context)
        storage = None
        if args.shared_decode_storage:
            storage = share_decode_storage(pair)
            correctness["exact_shared_storage"] = compare_native_exact(ref.cfg, pair, args.exact_context)
        for ctx, steps in windows:
            for model in pair.values():
                measure(model, ctx, 17, steps)
            if args.balanced_samples:
                samples = balanced_samples(pair, ctx, steps, args.balanced_samples)
            else:
                samples = []
                for step in range(rounds * len(variants)):
                    seed = 21 + step
                    first = step % len(variants)
                    order = variants[first:] + variants[:first]
                    samples.append({"seed": seed, "order": order,
                                    **{name: measure(pair[name], ctx, seed) for name in order}})
            result = {"ctx": ctx, "samples": samples,
                      "medians": {name: {metric: median(s[name][metric] for s in samples)
                                         for metric in ("wall_ms", "event_ms")}
                                  for name in pair}}
            if args.balanced_samples:
                result["steps"] = steps
            results.append(result)
    report = {"correctness": correctness, "paired_absolute_latency": results}
    if args.balanced_samples:
        report["preparation_order"] = variants
    if storage:
        report["shared_decode_storage"] = storage
    if args.native:
        report["prepared_grid_blocks"] = {
            name: [{"device": device, "requested_blocks_per_sm": requested,
                    "packed_entry": packed, "grid_blocks": blocks}
                   for (device, requested, packed), blocks in decode.grids.items()]
            for name, model in pair.items()
            if hasattr((decode := model.single_launch_decode), "grids")
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
