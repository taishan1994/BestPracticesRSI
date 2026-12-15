"""Generate independent R048 sources from the actual frozen R047 sources."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parents = {
    tools / "t1_packed_mma_ilp2_probe.cu": "c1ccfa8bbc61d7e4cad1605ced7611d15cccdd47b4980f776072ce6518164575",
    tools / "t1_packed_mma_ilp2_probe.py": "b5419779584f641c697d7e60046a7acfeb457df2b02b5df011a303ef06292f53",
    root / "tests/test_t1_mma_fragment_ilp2_probe.py": "93104fcbc5404fa1ed4e81b75e5de387d09561b56b3aeb29df5c775446e176b7",
}
for path, expected in parents.items():
    assert sha(path) == expected, (path, sha(path), expected)


def replace_once(text, old, new):
    assert text.count(old) == 1, (text.count(old), old)
    return text.replace(old, new, 1)


cuda = parents and (tools / "t1_packed_mma_ilp2_probe.cu").read_text()
cuda = replace_once(cuda,
    "// R047 diagnostic: W1 two interleaved FP32 chains; W2/combine unchanged. real T=1 BF16 m16n8k16 with prepacked B fragments.",
    "// R048 diagnostic: two W1 CTAs split K; ordered FP32 finish; W2/combine math retained.\n"
    "// Real T=1 BF16 m16n8k16 MMA with prepacked B fragments.")
cuda = replace_once(cuda,
    "constexpr int GEMV_HIDDEN_BYTES = (TOP_K + 1) * INTER * sizeof(BF16);",
    "constexpr int W1_PARTIAL_BYTES = 2 * (TOP_K + 1) * HIDDEN * int(sizeof(float));\n"
    "constexpr int GEMV_HIDDEN_BYTES = (TOP_K + 1) * INTER * sizeof(BF16);")
cuda = replace_once(cuda,
    "           BF16* hidden_out, BF16* down) {",
    "           float* partial, BF16* hidden_out, BF16* down) {")
cuda = replace_once(cuda,
    "  const BF16* input = First ? x : hidden + static_cast<int64_t>(route) * INTER;",
    "  const BF16* input = First ? x + blockIdx.y * (HIDDEN / 2)\n"
    "                            : hidden + static_cast<int64_t>(route) * INTER;")
old_w1 = """  if constexpr (First) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < K; k += 32) {
      // Alternate whole 16-wide K tiles between two independent FP32 chains.
      // All original weights are read, not skipped or recombined as BF16.
      const int pair = 2 * (lane & 3);
      const uint32_t a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
      const uint32_t a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
      const uint32_t a1 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 16 + pair)) : 0u;
      const uint32_t a3 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 24 + pair)) : 0u;
      const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(weights));
      const uint2 b1 = __ldg(reinterpret_cast<const uint2*>(weights + 128));
      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b0.x, b0.y);
      mma_bf16(d0, d1, d2, d3, a1, 0u, a3, 0u, b1.x, b1.y);
      weights += 256;
    }
    // One extra FP32 chain join before the unchanged gate/up BF16 round-trip.
    c0 += d0;
    c1 += d1;
    c2 += d2;
    c3 += d3;
"""
new_w1 = """  if constexpr (First) {
    const int k_begin = blockIdx.y * (K / 2);
    const int k_end = k_begin + K / 2;
    weights += static_cast<int64_t>(blockIdx.y) * ((K / 16) / 2) * 128;
    #pragma unroll 4
    for (int k = k_begin; k < k_end; k += 16) {
      // Each CTA has one serial K chain. Two CTAs cover all original weights.
      const int pair = 2 * (lane & 3);
      const uint32_t a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
      const uint32_t a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
      const uint2 b = __ldg(reinterpret_cast<const uint2*>(weights));
      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);
      weights += 128;
    }
"""
cuda = replace_once(cuda, old_w1, new_w1)
cuda = replace_once(cuda,
    """      const float gate = __bfloat162float(__float2bfloat16(c0));
      const float up = __bfloat162float(__float2bfloat16(c1));
      hidden_out[route * INTER + local_m / 2 + lane]
          = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);""",
    """      // Every real N column has exactly one FP32 value in each K half.
      float2 part = {c0, c1};
      const int64_t offset = (static_cast<int64_t>(blockIdx.y) * (TOP_K + 1) + route) * HIDDEN
                             + local_m + 2 * lane;
      *reinterpret_cast<float2*>(partial + offset) = part;""")
finish = """__global__ void w1_finish(const float* partial, BF16* hidden_out) {
  const int route = blockIdx.x;
  const float* low = partial + static_cast<int64_t>(route) * HIDDEN;
  const float* high = low + (TOP_K + 1) * HIDDEN;
  for (int col = threadIdx.x; col < INTER; col += blockDim.x) {
    // Fixed low-half-then-high-half FP32 order precedes the original epilogue.
    const float gate_fp32 = low[2 * col] + high[2 * col];
    const float up_fp32 = low[2 * col + 1] + high[2 * col + 1];
    const float gate = __bfloat162float(__float2bfloat16(gate_fp32));
    const float up = __bfloat162float(__float2bfloat16(up_fp32));
    hidden_out[route * INTER + col]
        = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
  }
}

"""
cuda = replace_once(cuda, "__global__ void combine_one(", finish + "__global__ void combine_one(")
cuda = replace_once(cuda,
    """  auto* hidden = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>());
  auto* down = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>() + GEMV_HIDDEN_BYTES);""",
    """  auto* partial = reinterpret_cast<float*>(workspace.data_ptr<uint8_t>());
  auto* hidden = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>() + W1_PARTIAL_BYTES);
  auto* down = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>()
                                      + W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES);""")
cuda = replace_once(cuda,
    "  mma_kernel<true><<<blocks, THREADS, 0, stream>>>(",
    "  mma_kernel<true><<<dim3(blocks, 2), THREADS, 0, stream>>>(")
cuda = replace_once(cuda,
    "  mma_kernel<false><<<blocks, THREADS, 0, stream>>>(",
    "  w1_finish<<<TOP_K + 1, THREADS, 0, stream>>>(partial, hidden);\n"
    "  mma_kernel<false><<<blocks, THREADS, 0, stream>>>(")
assert cuda.count("      hidden, down);") == 2
cuda = cuda.replace("      hidden, down);", "      partial, hidden, down);")
cuda = replace_once(cuda,
    '"R047 T=1 BF16 MMA, W1 interleaved dual FP32 accumulators"',
    '"R048 T=1 BF16 MMA, W1 two CTA K halves plus fixed-order FP32 finish"')
assert old_w1 not in cuda
assert "float d0 = 0.0f" not in cuda
assert "mma_kernel<false><<<blocks, THREADS" in cuda
assert "w1_finish<<<TOP_K + 1, THREADS" in cuda

python = (tools / "t1_packed_mma_ilp2_probe.py").read_text()
python = replace_once(python,
    '"""R047 W1-interleaved dual FP32 accumulator BF16 MMA versus frozen C010.',
    '"""R048 W1 two-CTA split-K BF16 MMA, FP32 partials and ordered finish versus frozen C010.')
start = python.index("VARIANTS = {")
end = python.index("\n}\n\n\ndef prepare_probe_packed_weights", start) + 2
variants = """VARIANTS = {
    "mma8w1ksplit2": ("t1_packed_mma_w1_split_probe.cu", "t1_bf16_mma_w1_split_v1",
                 {"warps_per_group_matrix": 8, "threads": 256,
                  "raw_outputs_per_warp": 8, "raw_outputs_per_block": 64,
                  "mma_shape": [16, 8, 16], "live_a_rows": 1,
                  "zero_padded_a_rows": 15, "accumulators_per_lane": 4,
                  "w1_independent_fp32_accumulator_groups_per_cta": 1,
                  "w1_cross_cta_k_splits": 2,
                  "w1_grid": [576, 2, 1], "w2_grid": [576, 1, 1],
                  "finish_grid": [9, 1, 1],
                  "w1_order": "two disjoint K halves, one serial FP32 chain per CTA, then low-half-plus-high-half FP32 finish",
                  "w2_order": "R046/R047 single-chain K order and BF16 hidden/down math retained",
                  "layout": "[E/1,M/8,K/16,32,4] weight-only BF16 fragments",
                  "fp32_partial_layout": "[2,9,4096]",
                  "fp32_partial_bytes": 294912,
                  "workspace_bytes": 405504}),
}"""
python = python[:start] + variants + python[end:]
python = python.replace("mma8ilp2", "mma8w1ksplit2")
python = python.replace("H19a", "H20a").replace("H19b", "H20b")
python = python.replace("H19, not an R044 result", "H20, not an R047/R044 result")
python = replace_once(python, '        "kind": "t1_packed_bf16_real_gemv_probe",\n', "")
python = replace_once(python, "t1_bf16_mma_interleaved_accum_probe", "t1_bf16_mma_w1_cross_cta_split_probe")
python = replace_once(python,
    '        "tile": variant_tile,\n',
    '        "tile": variant_tile,\n'
    '        "w1_cross_cta_split": {\n'
    '            "grid": [576, 2, 1], "one_fp32_chain_per_cta": True,\n'
    '            "partial_dtype": "float32", "partial_layout": [2, 9, 4096],\n'
    '            "partial_bytes": 294912, "workspace_bytes": 405504,\n'
    '            "finish_kernel_launch_in_timed_forward": True,\n'
    '            "merge_order": "low half plus high half before BF16 gate/up round-trip",\n'
    '            "bitwise_equal_r047_or_c010_claimed": False,\n'
    '        },\n')
assert "mma8ilp2" not in python
assert "H19" not in python

unit = (root / "tests/test_t1_mma_fragment_ilp2_probe.py").read_text()
unit = replace_once(unit,
    '"""R047 W1 dual-chain fragment mapping, dynamic routes and numeric regression."""',
    '"""R048 W1 cross-CTA K partials, fragment mapping, dynamic routes and numeric regression."""')
unit = replace_once(unit, "import t1_packed_mma_ilp2_probe as probe", "import t1_packed_mma_w1_split_probe as probe")
unit = replace_once(unit, "class T1MmaFragmentTest", "class T1MmaW1SplitTest")
unit = replace_once(unit, "r047-t1-mma-interleaved-accum/build-unit-v1", "r048-t1-mma-w1-cross-cta-k-split/build-unit-v1")
unit = replace_once(unit, "R047_TEST_BUILD_DIR", "R048_TEST_BUILD_DIR")
unit = unit.replace('"mma8ilp2"', '"mma8w1ksplit2"')
unit = replace_once(unit,
    """            self.assertTrue(torch.equal(packed[2][0, 2, 2].float(), expected_fragment))
""",
    """            self.assertTrue(torch.equal(packed[2][0, 2, 2].float(), expected_fragment))
            # The final tile of the low half starts at K=2032, not K=2048.
            original = w1s[0, 2032:2048, 120:128].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 15, 127].float(), expected_fragment))
            # The first tile of the high half must preserve the same ABI.
            original = w1s[0, 2048:2064, 256:264].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 32, 128].float(), expected_fragment))
""")
unit = replace_once(unit,
    """            workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)
""",
    """            workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)
            partial_bytes = 2 * 9 * h * 4
            hidden_bytes = 9 * i * 2
            down_bytes = 9 * h * 2
            self.assertEqual(workspace.numel(), partial_bytes + hidden_bytes + down_bytes)
""")
unit = replace_once(unit,
    """            actual_hidden = workspace[:9 * i * 2].view(torch.bfloat16).reshape(9, i)
            actual_down = workspace[9 * i * 2:].view(torch.bfloat16).reshape(9, h)
""",
    """            actual_partial = workspace[:partial_bytes].view(torch.float32).reshape(2, 9, h)
            actual_hidden = workspace[partial_bytes:partial_bytes + hidden_bytes].view(torch.bfloat16).reshape(9, i)
            actual_down = workspace[partial_bytes + hidden_bytes:].view(torch.bfloat16).reshape(9, h)
            # Read true partial values before the finish epilogue. This verifies
            # both actual weight/input K offsets, not just the Python packer.
            for route, expert in ((0, 13), (8, None)):
                plain = (w1s[0].t().contiguous() if expert is None else w1[expert].t().contiguous())
                plain = plain.reshape(i, 2, h).permute(1, 0, 2).reshape(h, h)
                for split in range(2):
                    begin = split * (h // 2)
                    expected_part = x.float() @ plain[:, begin:begin + h // 2].float().t()
                    difference = (actual_partial[split, route] - expected_part[0]).abs().max().item()
                    self.assertLess(difference, 0.002,
                                    f"partial route={route} split={split} difference={difference}")
""")
unit = unit.replace("H19 full-stress", "H20 full-stress")
assert "R047" not in unit and "r047" not in unit and "mma8ilp2" not in unit

outputs = {
    tools / "t1_packed_mma_w1_split_probe.cu": cuda,
    tools / "t1_packed_mma_w1_split_probe.py": python,
    root / "tests/test_t1_mma_w1_split_probe.py": unit,
    run / "cuda-source-v1.cu": cuda,
    run / "driver-source-v1.py": python,
    run / "unit-source-v1.py": unit,
}
for path, contents in outputs.items():
    assert not path.exists(), path
    path.write_text(contents)

audit = {
    "round": 48,
    "hypotheses": {"numeric": "H20a", "speed": "H20b"},
    "parents": [{"path": str(path.relative_to(root)), "sha256": expected}
                for path, expected in parents.items()],
    "outputs": [{"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                 "sha256": sha(path)} for path in outputs],
    "generation_assertions_passed": True,
    "partial_bytes": 294912,
    "hidden_bytes": 36864,
    "down_bytes": 73728,
    "workspace_bytes": 405504,
    "w1_k_ranges_by_block_y": {"0": [0, 2048], "1": [2048, 4096]},
    "w1_grid_source": [576, 2, 1],
    "finish_grid_source": [9, 1, 1],
    "w2_grid_source": [576, 1, 1],
    "combine_grid_source": [1, 1, 1],
    "four_launches_per_forward_source": True,
    "fragment_layout_unchanged": True,
    "selected_weight_bytes": 452984832,
    "w1_accumulator_chains_per_cta_source": 1,
    "w1_partial_dtype": "float32",
    "finish_order": "low half plus high half, then BF16 gate/up round-trip, FP32 SiLU*up and BF16 hidden",
    "weight_pack_before_correctness_and_timing": True,
    "w2_and_combine_math_changed": False,
    "source_claims_only_no_sass_or_counter_claim": True,
    "official_score_claimed": False,
    "candidate_created": False,
    "bitwise_equality_claimed": False,
    "other_model_or_website_optimization_traces_used": False,
    "knowledge_cards_used": [],
}
report_path = run / "source-audit-v1.json"
assert not report_path.exists(), report_path
report_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(audit, ensure_ascii=False, indent=2))
