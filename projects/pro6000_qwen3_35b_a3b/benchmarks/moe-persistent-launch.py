"""Measure a graph-safe, fixed-grid FP8 MoE launch against the native tile grid."""

import argparse
import ast
import inspect
import json
from pathlib import Path
import runpy
from statistics import median, quantiles

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources


def persistent_kernel(module, output):
    source = inspect.getsource(module.fused_moe_kernel.fn)
    node, = ast.parse(source).body
    header, separator, _ = source.partition("\n):\n")
    if not separator or node.name != "fused_moe_kernel":
        raise ValueError("Unexpected pinned Triton MoE kernel signature")
    pid = "    pid = tl.program_id(axis=0)\n"
    rows = "    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)\n"
    if source.count(pid) != 1 or source.count(rows) != 1:
        raise ValueError("Unexpected pinned Triton MoE tile mapping")
    tile = source.replace("def fused_moe_kernel(\n", "def _persistent_tile(\n    pid,\n", 1)
    tile = tile.replace(pid, "", 1)
    tile = tile.replace(rows, "    num_pid_m = tl.cdiv(tl.load(num_tokens_post_padded_ptr), BLOCK_SIZE_M)\n", 1)
    names = ", ".join(argument.arg for argument in node.args.args)
    wrapper = header.replace("def fused_moe_kernel(", "def persistent_moe_kernel(", 1) + separator
    wrapper += """    valid_rows = tl.load(num_tokens_post_padded_ptr)
    live_tiles = tl.cdiv(valid_rows, BLOCK_SIZE_M) * tl.cdiv(N, BLOCK_SIZE_N)
    for tile in range(tl.program_id(0), live_tiles, tl.num_programs(0)):
"""
    wrapper += f"        _persistent_tile(tile, {names})\n"
    generated = tile + "\n\n" + wrapper
    output.write_text(generated, encoding="utf-8")
    namespace = dict(vars(module))
    exec(compile(generated, str(output), "exec"), namespace)
    return namespace["persistent_moe_kernel"]


class BoundedLaunch:
    def __init__(self, kernel, limit):
        self.kernel = kernel
        self.limit = limit

    def __getitem__(self, grid):
        return self.kernel[lambda meta: (min(grid(meta)[0], self.limit),)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("microbench", type=Path)
    parser.add_argument("tuned_config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned GPU")
    torch.manual_seed(1001)
    bench = runpy.run_path(str(args.microbench))
    module = inspect.getmodule(bench["invoke_fused_moe_triton_kernel"])
    baseline_kernel = module.fused_moe_kernel
    persistent = persistent_kernel(module, args.output.with_name("persistent-kernel.py"))
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    config = json.loads(args.tuned_config.read_text(encoding="utf-8"))["256"]
    tokens = 256
    results = []
    with torch.inference_mode():
        for up, k, n in ((True, 2048, 1024), (False, 512, 2048)):
            inputs = bench["operands"](tokens, k, n, up)
            for skewed in (False, True):
                weights, ids = bench["route"](tokens, skewed)
                args_for_graph = (tokens, inputs, weights, ids, config, up)
                reference_graph, reference, assignment = bench["graph_for"](*args_for_graph)
                if not torch.isfinite(reference).all():
                    raise ValueError("Nonfinite reference output")
                plans = [("reference", reference_graph, reference)]
                rejected = []
                for waves in (2, 4):
                    try:
                        module.fused_moe_kernel = BoundedLaunch(persistent, waves * sm_count)
                        graph, output, _ = bench["graph_for"](*args_for_graph)
                        torch.testing.assert_close(output, reference, rtol=1 / 64, atol=1e-3)
                        plans.append((f"{waves}ctas_per_sm", graph, output))
                    except (CompilationError, OutOfResources, AssertionError) as error:
                        rejected.append({"ctas_per_sm": waves, "reason": str(error)})
                    finally:
                        module.fused_moe_kernel = baseline_kernel
                samples = bench["measure_graphs"]([graph for _, graph, _ in plans])
                old = median(samples[0])
                result = {
                    "projection": "up" if up else "down",
                    "routing": "biased" if skewed else "uniform",
                    "useful_rows": tokens * bench["TOP_K"],
                    "live_padded_rows": int(assignment[2].item()),
                    "static_grid_blocks": (assignment[0].numel() // config["BLOCK_SIZE_M"])
                    * ((n + config["BLOCK_SIZE_N"] - 1) // config["BLOCK_SIZE_N"]),
                    "cases": [
                        {
                            "launch": label,
                            "median_ms": median(times),
                            "quartiles_ms": quantiles(times, method="inclusive"),
                            "median_ratio": median(times) / old,
                            "useful_tflop_s": 2 * tokens * bench["TOP_K"] * k * n / (median(times) * 1e9),
                        }
                        for (label, _, _), times in zip(plans, samples, strict=True)
                    ],
                    "rejected": rejected,
                }
                results.append(result)
                print(json.dumps(result, allow_nan=False), flush=True)
            del inputs
    args.output.write_text(json.dumps({"sm_count": sm_count, "cases": results},
                                     indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
