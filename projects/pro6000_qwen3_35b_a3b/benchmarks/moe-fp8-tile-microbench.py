"""Screen launch tiles for the two routed FP8 GEMMs seen in the C64 trace."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    invoke_fused_moe_triton_kernel,
)
from vllm.triton_utils import tl, triton

EXPERTS = 256
TOP_K = 8
BLOCK = 128
VARIANTS = {
    "group4": {"GROUP_SIZE_M": 4},
    "stage1": {"num_stages": 1},
    "stage3": {"num_stages": 3},
    "tile_m32": {"BLOCK_SIZE_M": 32},
    "tile_n64": {"BLOCK_SIZE_N": 64},
    "tile_n256": {"BLOCK_SIZE_N": 256},
    "warps8": {"num_warps": 8},
}


def fp8_matrix(shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)


def scales(*shape):
    return torch.empty(shape, dtype=torch.float32, device="cuda").uniform_(0.01, 0.05)


def route(tokens, skewed):
    logits = torch.rand(tokens, EXPERTS, device="cuda")
    if skewed:
        logits[:, : EXPERTS // 4] += 0.15
    scores, ids = logits.topk(TOP_K, dim=1)
    return scores.softmax(dim=1).contiguous(), ids.to(torch.int32).contiguous()


def operands(tokens, input_width, output_width, up):
    rows = tokens if up else tokens * TOP_K
    a = fp8_matrix((rows, input_width))
    a_scale = scales(rows, input_width // BLOCK)
    b = fp8_matrix((EXPERTS, output_width, input_width))
    b_scale = scales(EXPERTS, output_width // BLOCK, input_width // BLOCK)
    return a, a_scale, b, b_scale


def graph_for(tokens, inputs, weights, ids, config, up):
    a, a_scale, b, b_scale = inputs
    assignment = _prepare_expert_assignment(ids, config, tokens, TOP_K, EXPERTS, None)
    c = torch.empty((tokens, TOP_K, b.size(1)), dtype=torch.bfloat16, device="cuda")

    def call():
        invoke_fused_moe_triton_kernel(
            a, b, c, a_scale, b_scale, None if up else weights, *assignment,
            mul_routed_weight=not up, top_k=TOP_K if up else 1, config=config,
            compute_type=tl.bfloat16, use_fp8_w8a8=True, use_int8_w8a8=False,
            use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
            block_shape=[BLOCK, BLOCK],
        )

    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    torch.cuda.synchronize()
    return graph, c, assignment


def measure_graphs(graphs):
    timings = [[] for _ in graphs]
    for repeat in range(32):
        # Rotate order to spread clock and cache transients over the candidates.
        for index in ((repeat + i) % len(graphs) for i in range(len(graphs))):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[index].replay()
            end.record()
            timings[index].append((start, end))
    torch.cuda.synchronize()
    return [[start.elapsed_time(end) for start, end in samples] for samples in timings]


def run_case(tokens, inputs, skewed, config, up):
    weights, ids = route(tokens, skewed)
    trial = {"reference": config}
    if tokens == 256:
        trial.update({name: {**config, **changes} for name, changes in VARIANTS.items()})
    plans = []
    rejected = []
    for name, current in trial.items():
        try:
            graph, output, assignment = graph_for(tokens, inputs, weights, ids, current, up)
        except (CompilationError, OutOfResources) as error:
            if name == "reference":
                raise
            rejected.append({"variant": name, "reason": type(error).__name__})
            continue
        if name == "reference":
            if not torch.isfinite(output).all():
                raise ValueError("The reference GEMM returned non-finite values")
            reference = output
        else:
            try:
                torch.testing.assert_close(output, reference, rtol=1 / 64, atol=1e-3)
            except AssertionError:
                rejected.append({"variant": name, "reason": "bf16_output_tolerance"})
                continue
        difference = float((output.float() - reference.float()).abs().max())
        aligned_ids, _, padded = assignment
        m_tile, n_tile = current["BLOCK_SIZE_M"], current["BLOCK_SIZE_N"]
        grid = triton.cdiv(aligned_ids.numel(), m_tile) * triton.cdiv(inputs[2].size(1), n_tile)
        if name == "reference":
            expected = (tokens * TOP_K + EXPERTS * 15) // 16 * (inputs[2].size(1) // 128)
            if grid != expected:
                raise ValueError(f"Reference grid {grid} differs from the captured graph: {expected}")
        plans.append((graph, output, assignment, {
            "variant": name, "config": current, "grid_blocks": grid,
            "live_padded_rows": int(padded.item()), "max_bf16_abs_difference": difference,
        }))
    timings = measure_graphs([plan[0] for plan in plans])
    baseline = timings[0]
    baseline_median = median(baseline)
    cases = []
    for (_, _, _, row), samples in zip(plans, timings, strict=True):
        median_ms = median(samples)
        q1, _, q3 = quantiles(samples, method="inclusive")
        paired_changes = [(new / old - 1) * 100 for old, new in zip(baseline, samples, strict=True)]
        row.update(
            kernel_median_ms=median_ms,
            kernel_q1_ms=q1,
            kernel_q3_ms=q3,
            change_pct=(median_ms / baseline_median - 1) * 100,
            paired_median_change_pct=median(paired_changes),
            faster_replays=sum(change < 0 for change in paired_changes),
            replays=len(samples),
        )
        cases.append(row)
    return {"tokens": tokens, "projection": "up" if up else "down",
            "routing": "biased" if skewed else "uniform", "cases": cases, "rejected": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tuned_config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned GPU")
    torch.manual_seed(1001)
    cfg = json.loads(args.tuned_config.read_text())
    results = []
    with torch.inference_mode():
        for tokens in (64, 256):
            for up, input_width, output_width in ((True, 2048, 1024), (False, 512, 2048)):
                data = operands(tokens, input_width, output_width, up)
                for skewed in (False, True):
                    result = run_case(tokens, data, skewed, cfg[str(tokens)], up)
                    results.append(result)
                    print(json.dumps(result), flush=True)
                del data
    args.output.write_text(json.dumps(
        {"gpu": torch.cuda.get_device_name(0), "results": results}, indent=2, allow_nan=False,
    ) + "\n")


if __name__ == "__main__":
    main()
