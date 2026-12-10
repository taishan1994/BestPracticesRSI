"""Absorb MLA's key and value projections into the query and reduced latent."""
import torch


def absorbed_attention(q_nope, q_rope, latent_cache, rope_cache, packed_weight, scale, *,
                       split=False, packed=False):
    heads, d_key = q_nope.shape
    if packed:
        from packed_mla import key_projection, value_projection

        query_latent = key_projection(q_nope, packed_weight)
    else:
        rank = latent_cache.shape[-1]
        weights = packed_weight.weight_bf().reshape(rank, heads, -1).float()
        query_latent = torch.einsum("hd,lhd->hl", q_nope.float(), weights[:, :, :d_key])
    if split:
        from split_latent_attention import split_latent_attention

        context_latent = split_latent_attention(query_latent, q_rope, latent_cache, rope_cache,
                                                scale)
    else:
        logits = (latent_cache.float() @ query_latent.T
                  + rope_cache.float() @ q_rope.float().T) * scale
        probabilities = torch.softmax(logits, dim=0).to(q_nope.dtype)
        context_latent = probabilities.float().T @ latent_cache.float()
    if packed:
        return value_projection(context_latent, packed_weight)
    return torch.einsum("hl,lhv->hv", context_latent, weights[:, :, d_key:]).to(q_nope.dtype)
