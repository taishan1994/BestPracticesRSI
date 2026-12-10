"""Check the binary's scratch layout and legacy MLA cache reuse on the CPU."""
import argparse
import ctypes as ct
import json
from pathlib import Path

import torch

from cooperative_decode import BoundMLA, mla_packed_tile_min_length, mla_tile_dtype
from cooperative_kda import CooperativeKDA, projection_split_k


def check_cache(tile_tokens, tile_dtype, tile_value_bytes, threshold):
    mla = BoundMLA.__new__(BoundMLA)
    mla.device = torch.device("cpu")
    mla.tile_tokens = tile_tokens
    mla.tile_dtype = tile_dtype
    mla.packed_tile_min_length = threshold
    mla.tiles = 0
    mla.scratch = ()
    cases = ((31, 64), (63, 64), (64, 96), (127, 128), (128, 128), (129, 256))
    if threshold is not None:
        capacity = (threshold // tile_tokens + 1) * tile_tokens
        cases += ((threshold-1, capacity), (threshold, capacity), (threshold-1, capacity))
    for length, capacity in cases:
        storage = torch.empty((capacity, 576), dtype=torch.bfloat16)
        state = {"c_kv": storage[:length, :512], "k_rope": storage[:length, 512:],
                 "_kld_cache": storage}
        required = (length // tile_tokens + 1) * tile_tokens
        old_latent, old_rope, next_storage, copy_history = mla.buffers(state)
        assert old_latent is state["c_kv"] and old_rope is state["k_rope"]
        assert copy_history == (capacity < required), (tile_tokens, length, capacity)
        assert next_storage.shape[0] >= required
        assert mla.scratch[0].numel() >= required // tile_tokens * 32 * 512
        expected_size = 2 if threshold is not None and length >= threshold else tile_value_bytes
        assert mla.scratch[0].element_size() == expected_size
        assert all(t.dtype == torch.float32 for t in mla.scratch[1:])
        reused = next_storage.data_ptr() == storage.data_ptr()
        assert reused == (not copy_history)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--tile", type=int, required=True)
    parser.add_argument("--prepare-words", type=int, required=True)
    parser.add_argument("--tile-value-bytes", choices=(2, 4), type=int, default=4)
    args = parser.parse_args()
    native = ct.CDLL(str(args.library.resolve()))
    tile = native.kld_mla_tile_tokens()
    prepare_words = native.kld_kda_prepare_words()
    assert tile == args.tile and prepare_words == args.prepare_words
    kda = CooperativeKDA.__new__(CooperativeKDA)
    kda.device = torch.device("cpu")
    kda.split_k = projection_split_k(native)
    kda.extra_partials = prepare_words
    partials = kda.allocate()[0]
    assert partials.numel() == 16384 * (2304 // kda.split_k) + prepare_words
    threshold = mla_packed_tile_min_length(native)
    print(json.dumps({"status": "PASS", "tile": tile, "prepare_words": prepare_words,
                      "tile_value_bytes": args.tile_value_bytes,
                      "packed_tile_min_length": threshold,
                      "cache_cases": check_cache(tile, mla_tile_dtype(native), args.tile_value_bytes, threshold),
                      "device": "cpu"}))


if __name__ == "__main__":
    main()
