"""Split-context MLA over compressed latent and RoPE caches."""
import torch
import triton
import triton.language as tl


@triton.jit
def _tiles(q, qr, cache, rope, partial, maximum, divisor, length: tl.constexpr,
           scale: tl.constexpr, splits: tl.constexpr, span: tl.constexpr):
    head = tl.program_id(0) * 16 + tl.arange(0, 16)
    split = tl.program_id(1)
    features = tl.arange(0, 512)
    inner = tl.arange(0, 64)
    local_pos = tl.arange(0, 64)
    rope_q = tl.load(qr + head[:, None] * 64 + inner[None, :])
    running_max = tl.full((16,), -float("inf"), tl.float32)
    running_sum = tl.full((16,), 0.0, tl.float32)
    weighted = tl.full((16, 512), 0.0, tl.float32)
    for tile in range(span // 64):
        pos = split * span + tile * 64 + local_pos
        valid = pos < length
        rope_k = tl.load(rope + inner[:, None] + pos[None, :] * 64,
                         valid[None, :], 0)
        logits = tl.dot(rope_q, rope_k)
        for chunk in range(8):
            ix = chunk * 64 + inner
            q_tile = tl.load(q + head[:, None] * 512 + ix[None, :])
            k_tile = tl.load(cache + ix[:, None] + pos[None, :] * 512,
                             valid[None, :], 0)
            logits += tl.dot(q_tile, k_tile)
        # Entire padding tiles occur at the last split. Preserve the online
        # state for those tiles, including the all-masked initial state.
        logits = logits * scale
        logits = tl.where(valid[None, :], logits, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(logits, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        weights = tl.exp(logits - safe_max[:, None])
        retain = tl.exp(running_max - safe_max)
        running_sum = running_sum * retain + tl.sum(weights, axis=1)
        value = tl.load(cache + pos[:, None] * 512 + features[None, :],
                        valid[:, None], 0)
        weighted = weighted * retain[:, None] + tl.dot(weights.to(tl.bfloat16), value)
        running_max = new_max
    offset = head * splits + split
    tl.store(partial + offset[:, None] * 512 + features[None, :], weighted)
    tl.store(maximum + offset, running_max)
    tl.store(divisor + offset, running_sum)


@triton.jit
def _merge(partial, maximum, divisor, output, splits: tl.constexpr, block_splits: tl.constexpr):
    head = tl.program_id(0)
    features = tl.program_id(1) * 32 + tl.arange(0, 32)
    tiles = tl.arange(0, block_splits)
    offsets = head * splits + tiles
    tile_max = tl.load(maximum + offsets, tiles < splits, -float("inf"))
    tile_sum = tl.load(divisor + offsets, tiles < splits, 0.0)
    weight = tl.exp(tile_max - tl.max(tile_max, axis=0))
    values = tl.load(partial + offsets[:, None] * 512 + features[None, :],
                     (tiles < splits)[:, None], 0.0)
    normalizer = tl.sum(tile_sum * weight, axis=0)
    result = tl.sum(values * weight[:, None], axis=0) / normalizer
    tl.store(output + head * 512 + features, result)


def split_latent_attention(query, query_rope, latent_cache, rope_cache, scale):
    query = query.to(torch.bfloat16).contiguous()
    query_rope = query_rope.contiguous()
    length = latent_cache.shape[0]
    span = 128
    splits = triton.cdiv(length, span)
    partial = torch.empty((32, splits, 512), device=query.device, dtype=torch.float32)
    maximum = torch.empty((32, splits), device=query.device, dtype=torch.float32)
    divisor = torch.empty_like(maximum)
    result = torch.empty((32, 512), device=query.device, dtype=torch.float32)
    _tiles[(2, splits)](query, query_rope, latent_cache, rope_cache, partial, maximum, divisor,
                        length, scale, splits, span, num_warps=8, num_stages=1)
    _merge[(32, 16)](partial, maximum, divisor, result, splits, triton.next_power_of_2(splits))
    return result
