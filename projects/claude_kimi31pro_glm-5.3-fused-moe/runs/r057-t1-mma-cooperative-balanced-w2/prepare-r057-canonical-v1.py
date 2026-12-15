"""Derive R057 canonical files from the frozen R056 source, without changing R056."""
import ast
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / 'benchmarks/tools'
cuda = tools / 't1_packed_mma_cooperative_balanced_w2_probe.cu'
driver = tools / 't1_packed_mma_cooperative_balanced_w2_probe.py'
unit = root / 'tests/test_t1_mma_cooperative_balanced_w2_probe.py'
assert all(not path.exists() for path in (cuda, driver, unit))
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
placement = json.loads((run / 'placement-v1.json').read_text())
assert [item['smid_count_by_ctas'] for item in placement['observations']] == [
    {'3': 176, '4': 12}, {'6': 188}]
assert placement['not_a_gemm_candidate'] and placement['not_official_score']
assert sha(run.parent / 'r056-t1-mma-cooperative-full-w1/evidence-manifest-v1.json') == 'a35ddb51f37a49176389fada147970764a685ac15b0f81d65e33a8f417ea4c0b'
original_cuda = (tools / 't1_packed_mma_cooperative_full_w1_probe.cu').read_text()
original_driver = (tools / 't1_packed_mma_cooperative_full_w1_probe.py').read_text()
original_unit = (root / 'tests/test_t1_mma_cooperative_full_w1_probe.py').read_text()


def replaced(text, old, new):
    assert text.count(old) == 1, (old[:100], text.count(old))
    return text.replace(old, new)


c = replaced(original_cuda,
"""// R056: retain original W1 virtual-tile parallelism in the cooperative four phases.
// 1128 resident CTAs cover 1152 W1 tiles: only 24 CTAs execute a second tile.
// Every partial, hidden, down and output value is freshly computed each call.
// Real T=1 BF16 m16n8k16 MMA with prepacked B fragments.
// Real T=1 BF16 m16n8k16 MMA with prepacked B fragments.""",
"""// R057: split every real W2 output tile into two K=1024 FP32 half-chains.
// Both W1 and W2 now map 1152 virtual tiles onto 1128 resident CTAs.
// Only 24 CTAs execute a second virtual tile in either GEMM phase.
// W2 combines low then high FP32 halves, BF16-rounds, then uses the original
// shared-first and routed-order combine. Every value is freshly computed.
// Real T=1 BF16 m16n8k16 MMA with prepacked B fragments.""")
c = replaced(c,
"""constexpr int GEMV_DOWN_BYTES = (TOP_K + 1) * HIDDEN * sizeof(BF16);
constexpr int GEMV_WORKSPACE_BYTES = W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES;""",
"""constexpr int GEMV_DOWN_PARTIAL_BYTES = 2 * (TOP_K + 1) * HIDDEN * int(sizeof(float));
constexpr int GEMV_WORKSPACE_BYTES = W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES + GEMV_DOWN_PARTIAL_BYTES;""")
c = replaced(c, 'static_assert(GEMV_WORKSPACE_BYTES == 405504, "Full partial/hidden/down workspace is mandatory");',
             'static_assert(GEMV_WORKSPACE_BYTES == 626688, "W1/hidden/W2-half workspace is mandatory");')
assert c.count('float* partial, BF16* hidden_out, BF16* down,') == 2
c = c.replace('float* partial, BF16* hidden_out, BF16* down,',
              'float* partial, BF16* hidden_out, float* down,')
c = replaced(c,
"""    // Keep the R046 W2 accumulator source and schedule unchanged.
    #pragma unroll 4
    for (int k = 0; k < K; k += 16) {""",
"""    // Two full-coverage K=1024 halves; within each half the K16 order is unchanged.
    const int k_begin = block_y * (K / 2);
    const int k_end = k_begin + K / 2;
    weights += static_cast<int64_t>(block_y) * (K / 32) * 128;
    #pragma unroll 4
    for (int k = k_begin; k < k_end; k += 16) {""")
c = replaced(c,
"""      BF16 result[2] = {__float2bfloat16(c0), __float2bfloat16(c1)};
      *reinterpret_cast<uint32_t*>(down + route * HIDDEN + local_m + 2 * lane)
          = *reinterpret_cast<const uint32_t*>(result);""",
"""      float2 part = {c0, c1};
      const int offset = (block_y * (TOP_K + 1) + route) * HIDDEN + local_m + 2 * lane;
      *reinterpret_cast<float2*>(down + offset) = part;""")
c = replaced(c,
"""__device__ __forceinline__ void combine_one(const BF16* down, const BF16* weights, BF16* output) {
  __shared__ float route_weights[TOP_K];
  if (threadIdx.x < TOP_K) route_weights[threadIdx.x] = __bfloat162float(weights[threadIdx.x]);
  __syncthreads();
  for (int col = threadIdx.x; col < HIDDEN; col += THREADS) {
    float sum = __bfloat162float(down[TOP_K * HIDDEN + col]);
    for (int route = 0; route < TOP_K; ++route) {
      sum += __bfloat162float(down[route * HIDDEN + col]) * route_weights[route];
    }
    output[col] = __float2bfloat16(sum);
  }
}""",
"""__device__ __forceinline__ void combine_one(const float* down, const BF16* weights, BF16* output) {
  __shared__ float route_weights[TOP_K];
  if (threadIdx.x < TOP_K) route_weights[threadIdx.x] = __bfloat162float(weights[threadIdx.x]);
  __syncthreads();
  for (int col = threadIdx.x; col < HIDDEN; col += THREADS) {
    // The down rounding point remains before the original fixed-order route combine.
    float shared_down = down[TOP_K * HIDDEN + col]
                        + down[(TOP_K + 1 + TOP_K) * HIDDEN + col];
    float sum = __bfloat162float(__float2bfloat16(shared_down));
    for (int route = 0; route < TOP_K; ++route) {
      float low_plus_high = down[route * HIDDEN + col]
                            + down[(TOP_K + 1 + route) * HIDDEN + col];
      sum += __bfloat162float(__float2bfloat16(low_plus_high)) * route_weights[route];
    }
    output[col] = __float2bfloat16(sum);
  }
}""")
c = replaced(c,
"""  if (blockIdx.x < W2_BLOCKS) {
    mma_tile<false>(x, hidden_out, expert_ids, w1, w2, w1_shared, w2_shared,
                    partial, hidden_out, down, blockIdx.x, 0);
  }""",
"""  // Every original W2 output tile executes both full K halves; no route/tile is dropped.
  #pragma unroll 1
  for (int tile = blockIdx.x; tile < W1_VIRTUAL_BLOCKS; tile += GRID_BLOCKS) {
    const int block_x = tile % W2_BLOCKS;
    const int block_y = tile / W2_BLOCKS;
    mma_tile<false>(x, hidden_out, expert_ids, w1, w2, w1_shared, w2_shared,
                    partial, hidden_out, down, block_x, block_y);
  }""")
c = replaced(c,
"""  auto* down = reinterpret_cast<BF16*>(workspace.data_ptr<uint8_t>()
                                      + W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES);""",
"""  auto* down = reinterpret_cast<float*>(workspace.data_ptr<uint8_t>()
                                       + W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES);""")
c = replaced(c, 'R056 T=1 cooperative W1 pair128/unroll2, ordered finish, W2 and combine',
             'R057 T=1 cooperative W1 and balanced full-K W2 half-pairs')
assert c.count('grid.sync();') == 3
assert c.count('cudaLaunchCooperativeKernel(') == 1
assert c.count('mma_bf16(c0, c1, c2, c3,') == 3
assert c.count('for (int tile = blockIdx.x; tile < W1_VIRTUAL_BLOCKS; tile += GRID_BLOCKS)') == 2

d = original_driver
for old, new in (
    ('mma8coopfullw1', 'mma8coopbalancedw2'),
    ('t1_packed_mma_cooperative_full_w1_probe', 't1_packed_mma_cooperative_balanced_w2_probe'),
    ('t1_bf16_mma_cooperative_full_w1_v1', 't1_bf16_mma_cooperative_balanced_w2_v1'),
    ('"w2_virtual_grid": [576, 1, 1]', '"w2_virtual_grid": [576, 2, 1]'),
    ('"w2_order": "R046 single-chain K order and BF16 hidden/down math retained after second grid sync"',
     '"w2_order": "Two full-coverage K1024 halves; low+high FP32 then BF16 down round-trip; original route order"'),
    ('"fp32_partial_bytes": 294912, "workspace_bytes": 405504',
     '"fp32_partial_bytes": 294912,\n         "w2_fp32_partial_layout": [2, 9, 4096],\n'
     '         "w2_fp32_partial_bytes": 294912, "workspace_bytes": 626688'),
    ('"partial_bytes": 294912, "workspace_bytes": 405504',
     '"partial_bytes": 294912, "w2_partial_dtype": "float32",\n'
     '            "w2_partial_layout": [2, 9, 4096], "w2_partial_bytes": 294912,\n'
     '            "workspace_bytes": 626688'),
):
    assert old in d, old
    d = d.replace(old, new)
d = replaced(d, '"merge_order": "low half plus high half before BF16 gate/up round-trip",',
             '"merge_order": "W1 low plus high then BF16 gate/up; W2 low plus high then BF16 down; fixed route combine",')
d = '''#!/usr/bin/env python3
"""R057 full-coverage W2 K halves across 1128 cooperative CTAs.

The H20 timing/reference/tolerance protocol is inherited unchanged: only the
candidate source, variant metadata and the new workspace's declared layout differ.
This shape-isolated probe never creates an official score or production candidate.
"""
''' + d.split('\n', 1)[1]
ast.parse(d, filename=str(driver))

u = original_unit
for old, new in (
    ('R056 cooperative four-phase', 'R057 balanced-W2 cooperative four-phase'),
    ('t1_packed_mma_cooperative_full_w1_probe', 't1_packed_mma_cooperative_balanced_w2_probe'),
    ('r056-t1-mma-cooperative-full-w1', 'r057-t1-mma-cooperative-balanced-w2'),
    ('R056_TEST_BUILD_DIR', 'R057_TEST_BUILD_DIR'),
    ('mma8coopfullw1', 'mma8coopbalancedw2'),
):
    assert old in u, old
    u = u.replace(old, new)
u = replaced(u,
"""            actual_fragment = packed[3][0, 0, 0].float()
            self.assertTrue(torch.equal(actual_fragment, expected_fragment),
                            "every lane's four BF16 values must match CUTLASS BLayout")""",
"""            actual_fragment = packed[3][0, 0, 0].float()
            self.assertTrue(torch.equal(actual_fragment, expected_fragment),
                            "every lane's four BF16 values must match CUTLASS BLayout")
            # Prove both original half boundaries map to distinct, correct packed fragments.
            for half, k_group, n_tile in ((0, 7, 3), (1, 63, 7)):
                k_begin = half * (i // 2) + 16 * k_group
                original = w2s[0, k_begin:k_begin + 16, 8*n_tile:8*(n_tile+1)].float().reshape(2, 4, 2, 8)
                expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
                actual_fragment = packed[3][0, n_tile, half * 64 + k_group].float()
                self.assertTrue(torch.equal(actual_fragment, expected_fragment),
                                f'W2 half={half} K-group={k_group} non-origin fragment')""")
u = replaced(u,
"""            down_bytes = 9 * h * 2
            self.assertEqual(workspace.numel(), partial_bytes + hidden_bytes + down_bytes)""",
"""            w2_partial_bytes = 2 * 9 * h * 4
            self.assertEqual(workspace.numel(), partial_bytes + hidden_bytes + w2_partial_bytes)""")
u = replaced(u,
"""            actual_down = workspace[partial_bytes + hidden_bytes:].view(torch.bfloat16).reshape(9, h)""",
"""            actual_down_parts = workspace[partial_bytes + hidden_bytes:].view(torch.float32).reshape(2, 9, h)
            actual_down = (actual_down_parts[0] + actual_down_parts[1]).bfloat16()
            # Verify the real CUDA K offsets and FP32 stores, not only packed aliases.
            for route, expert in ((0, 13), (8, None)):
                source = w2s[0] if expert is None else w2[expert]
                for split in range(2):
                    expected_part = expected_hidden[route:route+1].float() @ source[split*i//2:(split+1)*i//2].float()
                    difference = (actual_down_parts[split, route:route+1] - expected_part).abs().max().item()
                    self.assertLess(difference, 0.002,
                                    f'W2 partial route={route} split={split} difference={difference}')""")
ast.parse(u, filename=str(unit))
for path, text in ((cuda, c), (driver, d), (unit, u)):
    path.write_text(text)
    print(f'{path}: {sha(path)}')
