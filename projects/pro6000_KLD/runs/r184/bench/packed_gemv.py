"""Independent W4A16 split-K GEMV for KernelBench's packed [K/2, N] layout."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partials(x, packed, scales, zeros, partial, k: tl.constexpr,
              n: tl.constexpr, group: tl.constexpr, pairs: tl.constexpr,
              columns: tl.constexpr):
    pair = tl.program_id(1) * pairs + tl.arange(0, pairs)
    col = tl.program_id(0) * columns + tl.arange(0, columns)
    valid = (pair[:, None] < k // 2) & (col[None, :] < n)
    byte = tl.load(packed + pair[:, None] * n + col[None, :], valid, 0)
    metadata = (2 * pair[:, None] // group) * n + col[None, :]
    scale = tl.load(scales + metadata, valid, 0).to(tl.float32)
    zero = tl.load(zeros + metadata, valid, 0).to(tl.float32)
    low = (((byte & 15).to(tl.float32) - zero) * scale).to(tl.bfloat16)
    high = (((byte >> 4).to(tl.float32) - zero) * scale).to(tl.bfloat16)
    even = tl.load(x + 2 * pair, pair < k // 2, 0).to(tl.float32)
    odd = tl.load(x + 2 * pair + 1, pair < k // 2, 0).to(tl.float32)
    value = tl.sum(low.to(tl.float32) * even[:, None]
                   + high.to(tl.float32) * odd[:, None], axis=0)
    tl.store(partial + tl.program_id(1) * n + col, value, col < n)


def packed_gemv(x, layer):
    k, n = layer.in_f, layer.out_f
    pairs, columns = 64, 32
    splits = triton.cdiv(k // 2, pairs)
    partial = torch.empty((splits, n), dtype=torch.float32, device=x.device)
    _partials[(triton.cdiv(n, columns), splits)](
        x, layer.w_q, layer.scales, layer.zeros, partial,
        k, n, layer.group, pairs, columns, num_warps=4,
    )
    return partial.sum(dim=0).to(x.dtype)
