# R046 source snapshot path audit

The first manifest attempt checked an invalid short path `t-probe-v1.cu`: `exists=False`, `lexists=False`, `is_symlink=False` at that lookup. The actual preserved snapshot is the differently named `t1_packed_mma_probe-probe-v1.cu`. Its rechecked SHA256 is `28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311`, matching both the canonical source and `probe-v1.json.cuda_sha256`.

The manifest stops before replacing this source; no source is reconstructed, removed or overwritten. The presumed `build-unit-v2/t1_bf16_mma_fragment_v3.so` name was likewise incorrect: the actual file is `t1_bf16_mma_fragment_v2.so`, whose hash is checked against `unit-v2-result.json`. The failed manifest presence checks and launcher logs are retained. The manifest is generated only from subsequently presence-checked real files; no result is changed.
