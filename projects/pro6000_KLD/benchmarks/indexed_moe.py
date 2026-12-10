"""W4A16 expert GEMV: use router IDs directly without gathering weight tensors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _expert_partials(x, ids, packed, scales, zeros, partial, k: tl.constexpr,
                     n: tl.constexpr, group: tl.constexpr, splits: tl.constexpr,
                     stride_x: tl.constexpr, pairs: tl.constexpr, columns: tl.constexpr):
    slot = tl.program_id(2)
    expert = tl.load(ids + slot)
    pair = tl.program_id(1) * pairs + tl.arange(0, pairs)
    col = tl.program_id(0) * columns + tl.arange(0, columns)
    valid_col = col < n
    valid_pair = pair < k // 2
    valid = valid_pair[:, None] & valid_col[None, :]
    weight_offset = (expert * (k // 2) + pair[:, None]) * n + col[None, :]
    byte = tl.load(packed + weight_offset, valid, 0)
    meta_offset = (expert * (k // group) + (2 * pair[:, None]) // group) * n + col[None, :]
    scale = tl.load(scales + meta_offset, valid, 0).to(tl.float32)
    zero = tl.load(zeros + meta_offset, valid, 0).to(tl.float32)
    lo = (((byte & 15).to(tl.float32) - zero) * scale).to(tl.bfloat16).to(tl.float32)
    hi = (((byte >> 4).to(tl.float32) - zero) * scale).to(tl.bfloat16).to(tl.float32)
    base = x + stride_x * slot
    even = tl.load(base + 2 * pair, valid_pair, 0).to(tl.float32)
    odd = tl.load(base + 2 * pair + 1, valid_pair, 0).to(tl.float32)
    value = tl.sum(lo * even[:, None] + hi * odd[:, None], axis=0)
    out_offset = (slot * splits + tl.program_id(1)) * n + col
    tl.store(partial + out_offset, value, valid_col)


def indexed_expert_gemv(x, weight, ids):
    k, n = weight.in_f, weight.out_f
    pairs, columns = 64, 32
    rows = ids.numel()
    splits = triton.cdiv(k // 2, pairs)
    partial = torch.empty((rows, splits, n), dtype=torch.float32, device=x.device)
    _expert_partials[(triton.cdiv(n, columns), splits, rows)](
        x, ids, weight.w_q, weight.scales, weight.zeros, partial, k, n, weight.group,
        splits, 0 if x.ndim == 1 else x.stride(0), pairs, columns, num_warps=4,
    )
    return partial.sum(dim=1).to(x.dtype)


def moe_step(moe, x):
    cfg = moe.cfg
    probs = torch.softmax(moe.router(x).float(), dim=-1)
    route_weight, ids = torch.topk(probs, cfg.n_active)
    route_weight = (route_weight / (route_weight.sum() + 1e-9) * cfg.routed_scaling).to(x.dtype)
    gate = indexed_expert_gemv(x, moe.gate, ids)
    up = indexed_expert_gemv(x, moe.up, ids)
    routed = indexed_expert_gemv(torch.nn.functional.silu(gate) * up, moe.down, ids)
    shared_ids = torch.arange(cfg.n_shared, device=x.device)
    shared_gate = indexed_expert_gemv(x, moe.s_gate, shared_ids)
    shared_up = indexed_expert_gemv(x, moe.s_up, shared_ids)
    shared = indexed_expert_gemv(torch.nn.functional.silu(shared_gate) * shared_up,
                                 moe.s_down, shared_ids)
    return (route_weight[:, None] * routed).sum(dim=0) + shared.sum(dim=0)
