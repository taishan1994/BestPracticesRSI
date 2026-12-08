"""Compare FP32 and BF16 recurrent state in the deployed CUDA GDN MTP operator."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from safetensors import safe_open
import torch
from vllm import _custom_ops as ops
from vllm.platforms import current_platform

REQUESTS = 64
WIDTH = 4
CHECKPOINTS = (1, 8, 32, 128, 256)
DTYPES = (torch.float32, torch.bfloat16)
PREFIX = "model.language_model.layers."


def load_layers(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    layers = sorted({
        int(name.split(".")[3]) for name in index
        if name.startswith(PREFIX) and name.endswith(".linear_attn.A_log")
    })
    params = []
    for layer in (layers[0], layers[len(layers) // 2], layers[-1]):
        stem = f"{PREFIX}{layer}.linear_attn."
        tensors = []
        for suffix, dtype in (
            ("A_log", torch.float32), ("dt_bias", torch.float32), ("norm.weight", torch.bfloat16),
        ):
            name = stem + suffix
            with safe_open(model / index[name], framework="pt", device="cpu") as handle:
                tensors.append(handle.get_tensor(name).to(device="cuda", dtype=dtype).contiguous())
        params.append((layer, tensors))
    return params


def error(reference, candidate):
    x = reference.float()
    y = candidate.float()
    delta = x - y
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("GDN state or output became non-finite")
    return {
        "relative_rmse": float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(x).clamp_min(1e-12)),
        "max_abs": float(delta.abs().max()),
    }


def benchmark_layer(parameters, inputs, initial, indices, seqlens, accepted, heads, dim, eps):
    log_a, bias, rms_weight = parameters
    states = [initial.to(dtype=dt, copy=True) for dt in DTYPES]
    outputs = [torch.empty_like(inputs[0][3]) for _ in DTYPES]
    pdl = current_platform.is_arch_support_pdl()
    if any(x.numel() != heads for x in (log_a, bias)) or rms_weight.numel() != dim:
        raise ValueError("GDN parameter shape mismatch")

    def call(index, values):
        qkv, a, b, gate = values
        ops.fused_gdn_decode_post_conv_mtp(
            qkv, a, b, log_a, bias, indices, seqlens, accepted,
            states[index], gate, rms_weight, out=outputs[index], scale=dim**-0.5,
            norm_eps=eps, output_gate_activation="silu", enable_pdl=pdl,
        )

    drift = []
    for step in range(1, max(CHECKPOINTS) + 1):
        values = inputs[(step - 1) % len(inputs)]
        accepted.fill_(1 + (step - 1) % WIDTH)
        call(0, values)
        call(1, values)
        if step in CHECKPOINTS:
            # Retain differences in each live slot without including the unused sentinel.
            drift.append({"steps": step, "output": error(*outputs),
                          "state": error(states[0][1:], states[1][1:])})

    graphs = []
    torch.cuda.synchronize()
    for index in range(len(DTYPES)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call(index, inputs[0])
        graph.replay()
        graphs.append(graph)
    torch.cuda.synchronize()
    events = [[], []]
    for repeat in range(40):
        for index in (repeat % 2, 1 - repeat % 2):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[index].replay()
            end.record()
            events[index].append((start, end))
    torch.cuda.synchronize()
    fp32, bf16 = [median(a.elapsed_time(b) for a, b in row) for row in events]
    if not (0 < fp32 < math.inf and 0 < bf16 < math.inf):
        raise ValueError("Invalid kernel timing")
    return {"fp32_median_ms": fp32, "bf16_median_ms": bf16,
            "bf16_time_change_pct": (bf16 / fp32 - 1) * 100, "drift": drift}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned GPU")
    config = json.loads((args.model / "config.json").read_text())["text_config"]
    h, hv, k, v = (config[name] for name in (
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
    ))
    if (h, hv, k, v, config["mamba_ssm_dtype"]) != (16, 32, 128, 128, "float32"):
        raise ValueError("Qwen4 GDN checkpoint geometry or declared state dtype changed")
    tokens = REQUESTS * WIDTH
    torch.manual_seed(1001)
    indices = torch.arange(1, tokens + 1, device="cuda", dtype=torch.int32).view(REQUESTS, WIDTH)
    seqlens = torch.arange(0, tokens + 1, WIDTH, device="cuda", dtype=torch.int32)
    accepted = torch.ones(REQUESTS, device="cuda", dtype=torch.int32)
    inputs = [
        [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in (
            (tokens, 2 * h * k + hv * v), (tokens, hv), (tokens, hv), (tokens, hv, v),
        )]
        for _ in range(8)
    ]
    initial = torch.zeros(tokens + 1, hv, v, k, dtype=torch.float32, device="cuda")
    eps = config["rms_norm_eps"]
    results = []
    with torch.inference_mode():
        for layer, params in load_layers(args.model):
            result = benchmark_layer(params, inputs, initial, indices, seqlens, accepted, hv, v, eps)
            result["layer"] = layer
            print(json.dumps(result, allow_nan=False), flush=True)
            results.append(result)
    args.output.write_text(json.dumps({"requests": REQUESTS, "query_tokens": WIDTH,
                                       "results": results}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
