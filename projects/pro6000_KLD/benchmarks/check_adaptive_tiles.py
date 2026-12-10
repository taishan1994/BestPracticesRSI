"""Supplement the frozen grader with a multi-step BF16 scratch transition check."""
import json

import torch

import reference
import solution


def state_tensors(state):
    for block in state[:3]:
        yield from (block[key] for key in ("S", "cq", "ck", "cv"))
    yield state[3]["c_kv"]
    yield state[3]["k_rope"]


@torch.no_grad()
def main():
    cfg = reference.Config()
    oracle = reference.Model(cfg).cuda().eval()
    candidate = solution.Model(cfg).cuda().eval()
    candidate.load_state_dict(oracle.state_dict(), strict=True)
    mla = candidate.single_launch_decode.mla
    threshold = mla.packed_tile_min_length
    if threshold is None:
        raise ValueError("Adaptive MLA scratch is not enabled")

    results = []
    for seed in (27, 64):
        ref_hidden = native_hidden = reference.init_token(cfg, seed)
        ref_state = reference.init_state_attn(cfg, threshold-1, seed)
        native_state = reference.init_state_attn(cfg, threshold-1, seed)
        for index in range(3):
            ref_hidden, ref_state = oracle.step(ref_hidden, ref_state)
            native_hidden, native_state = candidate.step(native_hidden, native_state)
            expected = torch.float32 if index == 0 else torch.bfloat16
            if mla.scratch[0].dtype != expected:
                raise ValueError((index, mla.scratch[0].dtype, expected))
            similarities = []
            for ref, actual in zip((ref_hidden, *state_tensors(ref_state)),
                                   (native_hidden, *state_tensors(native_state)), strict=True):
                if actual.shape != ref.shape or not torch.isfinite(actual).all().item():
                    raise ValueError((seed, index, actual.shape, ref.shape))
                ref, actual = ref.float().flatten(), actual.float().flatten()
                similarity = torch.nn.functional.cosine_similarity(ref, actual, dim=0).item()
                if torch.count_nonzero(ref).item() == torch.count_nonzero(actual).item() == 0:
                    similarity = 1.0
                similarities.append(similarity)
            if min(similarities) < 0.98:
                raise ValueError((seed, index, similarities))
            results.append(dict(seed=seed, start=threshold-1+index,
                                tile_dtype=str(expected), min_cosine=min(similarities)))
    print(json.dumps(dict(status="PASS", threshold=threshold, steps=results), indent=2))


if __name__ == "__main__":
    main()
