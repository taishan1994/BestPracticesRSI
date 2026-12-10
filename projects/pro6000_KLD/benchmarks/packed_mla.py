"""Fuse the two absorbed MLA projections directly against INT4 storage."""
import torch
import triton
import triton.language as tl


@triton.jit
def _key_absorb(q, packed, scales, zeros, result):
    head = tl.program_id(0)
    latent = tl.program_id(1) * 16 + tl.arange(0, 16)
    feature = tl.arange(0, 128)
    col = head * 256 + feature
    byte = tl.load(packed + (latent[:, None] // 2) * 8192 + col[None, :])
    q4 = (byte >> (4 * (latent[:, None] % 2))) & 15
    index = latent[:, None] // 128 * 8192 + col[None, :]
    scale = tl.load(scales + index).to(tl.float32)
    zero = tl.load(zeros + index).to(tl.float32)
    weight = ((q4.to(tl.float32) - zero) * scale).to(tl.bfloat16).to(tl.float32)
    x = tl.load(q + head * 128 + feature).to(tl.float32)
    value = tl.sum(weight * x[None, :], axis=1)
    tl.store(result + head * 512 + latent, value)


@triton.jit
def _value_absorb(context, packed, scales, zeros, result):
    head = tl.program_id(0)
    feature = tl.program_id(1) * 32 + tl.arange(0, 32)
    latent = tl.arange(0, 512)
    col = head * 256 + 128 + feature
    byte = tl.load(packed + (latent[:, None] // 2) * 8192 + col[None, :])
    q4 = (byte >> (4 * (latent[:, None] % 2))) & 15
    index = latent[:, None] // 128 * 8192 + col[None, :]
    scale = tl.load(scales + index).to(tl.float32)
    zero = tl.load(zeros + index).to(tl.float32)
    weight = ((q4.to(tl.float32) - zero) * scale).to(tl.bfloat16).to(tl.float32)
    x = tl.load(context + head * 512 + latent).to(tl.float32)
    value = tl.sum(weight * x[:, None], axis=0)
    tl.store(result + head * 128 + feature, value)


def key_projection(q, weights):
    result = torch.empty((32, 512), dtype=torch.float32, device=q.device)
    _key_absorb[(32, 32)](q.contiguous(), weights.w_q, weights.scales, weights.zeros, result)
    return result


def value_projection(context, weights):
    result = torch.empty((32, 128), dtype=torch.bfloat16, device=context.device)
    _value_absorb[(32, 4)](context.contiguous(), weights.w_q, weights.scales, weights.zeros,
                          result, num_warps=8)
    return result
