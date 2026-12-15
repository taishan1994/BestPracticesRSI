"""Sole gate for the packed-B probe: sum exactly 64 raw BF16 weights per feature.

The input is all ones. There is no routing, random activation, second K chunk,
or stride/padding case. The CPU oracle sums the original [feature, K] BF16
storage; the test rejects even one packed-read mismatch (including zero rows).
"""
from pathlib import Path

import torch
from torch.utils.cpp_extension import _import_module_from_library


p = Path(__file__).resolve().parent
m = _import_module_from_library(
    "glm52_c46_packed_probe_v3", str(p / "build_v3"), True
)
assert torch.cuda.get_device_properties(0).total_memory > 90 * 2**30

# A single group, exactly one K=64 WMMA block, exactly 128 outputs.
# One contiguous 4*K64 segment checks the outer-K lifetime without extending
# the output shape, adding a route, or changing the fundamental all-ones rule.
G, M, N, K = 1, 16, 128, 256
torch.manual_seed(4601)
x = torch.ones(G, M, K, device="cuda", dtype=torch.bfloat16)

# Separately exercise 0, +/-1 and exactly summable BF16 dyadic values.
w0 = torch.zeros(N, K, dtype=torch.float32)
for feature in range(1, 6):
    w0[feature] = torch.randint(-17, 18, (K,), dtype=torch.int32) / (17 * 4)
for feature in range(6, 10):
    w0[feature] = torch.tensor([2.0 ** (i % 4 - 3) for i in range(K)])
# The check must cover the last fragments too, not only the leading examples.
for feature in (N - 2, N - 1):
    w0[feature] = torch.arange(K, dtype=torch.float32) / 127.0
w0 = w0.bfloat16()
w = w0.unsqueeze(0).cuda().contiguous()

# All BF16 row sums are exactly representable at this scale: no reduction-order
# tolerance is used. Read the original BF16 values, never packed storage.
expected = w0.float().sum(dim=-1, dtype=torch.float64).float()[None, None, :]
expected = expected.expand(G, M, N).contiguous()

# Physical WMMA B layout: [N/16,K/16,16(k),16(n)]. Every 16x16 fragment is
# row-major [K,N], mapped naturally onto the original [N,K] by col_major B.
# original axes G,Nb,n,Kb,k -> packed axes G,Nb,Kb,k,n.
packed = w.reshape(G, N // 16, 16, K // 16, 16).permute(0, 1, 3, 4, 2).contiguous()
assert packed.data_ptr() != w.data_ptr()
# Reconstruct the raw layout through the exact host/GPU address formula.
unpacked = packed.reshape(
    G, N // 16, K // 16, 16, 16
).permute(0, 1, 4, 2, 3).reshape(G, N, K)
assert torch.equal(unpacked[0].cpu(), w0), "invalid host packing permutation"
natural = m.run(x, w, N, K, 0).cpu()
y = m.run(x, packed, N, K, 1)
torch.cuda.synchronize()
actual = y.cpu()
delta = actual - expected
bad = torch.nonzero(delta != 0.0)
print(f"ONES_ONLY raw_BF16_K64 sums G={G} rows={M} N={N} K={K}")
print(f"mismatches={bad.numel() // 3} max_abs_error={delta.abs().max().item()}")
path_bad = torch.nonzero(natural != actual)
natural_bad = torch.nonzero(natural != expected)
print(
    "path_mismatches=", path_bad.numel() // 3,
    "path_max_abs_delta=", (natural - actual).abs().max().item(),
)
print("natural_value_mismatches=", natural_bad.numel() // 3)
for feature in (0, 1, 6, 7, 8, 9, 10, N - 2, N - 1):
    natural_exact = torch.all(
        natural[:, :, feature] == expected[:, :, feature]
    ).item()
    packed_exact = torch.all(
        actual[:, :, feature] == expected[:, :, feature]
    ).item()
    print(
        "feature", feature,
        "expected_bf16_sum", expected[0, 0, feature].item(),
        "natural_read", natural[0, 0, feature].item(),
        "packed_read", actual[0, 0, feature].item(),
        "natural_exact", natural_exact,
        "packed_exact", packed_exact,
        "direct_row0", natural[0, 0, feature].item() == expected[0, 0, feature].item(),
    )
if bad.numel():
    for index in bad[:16].tolist():
        g, row, feature = index
        print(
            "MISMATCH", index,
            "expected_bf16_sum", expected[g, row, feature].item(),
            "packed_read", actual[g, row, feature].item(),
        )
raise SystemExit(1 if bad.numel() or path_bad.numel() or natural_bad.numel() else 0)
