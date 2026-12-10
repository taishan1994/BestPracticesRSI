#!/usr/bin/env bash
# Build or run the frozen check and benchmark on an allocated RTX PRO 6000 SE.
set -euo pipefail

# Bash parses the whole function before it can wait for the GPU lock.
main() {
  root="$HOME/rsi-pro6000-kld"
  revision=abdcfe5932140a10da8cb27795000e34f6734425
  image=sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57
  slot=${KLD_GPU_SLOT:-3}
  case $slot in
    0) gpu=GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c ;;
    2) gpu=GPU-29d9cab2-0bcb-f320-3844-5613ebea94be ;;
    3) gpu=GPU-7149f118-fb9f-974f-b47b-bb6840ce6660 ;;
    *) printf 'Unknown benchmark GPU slot: %s\n' "$slot" >&2; exit 2 ;;
  esac
  source=$(cd -- "$(dirname -- "$0")" && pwd -P)
  fixture="$root/fixture-$revision"
  id=$1
  mode=redux-expert-l2-mla-direct-local
  blocks=3
  action=grade
  if (( $# >= 2 )); then mode=$2; fi
  if (( $# >= 3 )); then blocks=$3; fi
  if (( $# >= 4 )); then action=$4; fi
  [[ $id =~ ^[a-zA-Z0-9_-]+$ && $blocks =~ ^[1-4]$ ]]
  expert_stream_flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE -DKLD_MMA_DENSE_L2_RETAIN -DKLD_MLA_QUERY_LATENT_PAIRS -DKLD_MMA_EXPERT_L2_STREAM"
  register16_flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_STATE_REGISTER_ROWS=16"
  case $mode in
    direct) flags="" ;;
    bf16x2) flags="-DKLD_BF16X2" ;;
    striped) flags="-DKLD_STRIPED_MLA_MERGE" ;;
    combined) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE" ;;
    mma) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA" ;;
    router) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PARALLEL_ROUTER" ;;
    mma-router) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PARALLEL_ROUTER" ;;
    all-mma) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA" ;;
    mma-affine) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_MMA_AFFINE" ;;
    all-mma-router) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER" ;;
    tiled-parameters) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_TILE_MMA_PARAMETERS" ;;
    int4-dense) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_INT4_DENSE -DKLD_PARALLEL_ROUTER" ;;
    int4-moe) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_INT4_MOE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER" ;;
    int4-full) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_INT4_MOE -DKLD_INT4_DENSE -DKLD_PARALLEL_ROUTER" ;;
    int4-mixed-rows) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_INT4_MOE -DKLD_INT4_DENSE -DKLD_PARALLEL_ROUTER -DKLD_INT4_DUAL_ROWS" ;;
    int8-native) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_INT4_MOE -DKLD_INT4_DENSE -DKLD_PARALLEL_ROUTER -DKLD_INT8_NATIVE" ;;
    mma-weight-rows) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A" ;;
    mma-weight-rows-full) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A" ;;
    mma-weight-rows-vector) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS" ;;
    mma-split-128) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_SPLIT_K=128" ;;
    mma-vector-quad) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_MMA_PREFETCH_QUAD" ;;
    mma-vector-quad-resident) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_MMA_PREFETCH_QUAD -DKLD_TARGET_RESIDENCY=3" ;;
    kda-two-stripes) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES" ;;
    bitonic-route) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_BITONIC_TOP8" ;;
    bitonic-route-local) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_BITONIC_TOP8 -DKLD_CTA_LOCAL_TOP8" ;;
    mla-warp-softmax) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_MLA_WARP_SOFTMAX" ;;
    bitonic-mla) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_BITONIC_TOP8 -DKLD_MLA_WARP_SOFTMAX" ;;
    bitonic-local-mla) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_BITONIC_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX" ;;
    redux-route) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8" ;;
    redux-local-mla) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX" ;;
    redux-mma-byte-permute) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE" ;;
    redux-mma-byte-permute-resident) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE -DKLD_TARGET_RESIDENCY=3" ;;
    redux-mma-byte-permute-mla-pairs) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE -DKLD_MLA_QUERY_LATENT_PAIRS" ;;
    redux-mma-byte-permute-kda-ilp) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE -DKLD_KDA_RECURRENCE_ILP" ;;
    redux-mma-byte-permute-dense-l2) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE -DKLD_MMA_DENSE_L2_RETAIN" ;;
    redux-mma-byte-permute-dense-l2-mla-pairs) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE -DKLD_MMA_DENSE_L2_RETAIN -DKLD_MLA_QUERY_LATENT_PAIRS" ;;
    redux-expert-l2-stream) flags="$expert_stream_flags" ;;
    redux-expert-l2-resident) flags="$expert_stream_flags -DKLD_TARGET_RESIDENCY=3" ;;
    redux-shared-expert-l2-retain) flags="$expert_stream_flags -DKLD_MMA_RETAIN_SHARED_EXPERT" ;;
    redux-expert-bypass-l1) flags="$expert_stream_flags -DKLD_MMA_EXPERT_BYPASS_L1" ;;
    redux-expert-l2-prepared-launch) flags="$expert_stream_flags -DKLD_PREPARED_DECODE_LAUNCH" ;;
    redux-expert-l2-tile128) flags="$expert_stream_flags -DKLD_MLA_TILE_TOKENS=128" ;;
    redux-expert-l2-bf16-tiles) flags="$expert_stream_flags -DKLD_MLA_BF16_TILE_OUTPUT" ;;
    redux-expert-l2-direct-bf16-tiles) flags="$expert_stream_flags -DKLD_MLA_BF16_TILE_OUTPUT -DKLD_MLA_DIRECT_TILE_OUTPUT" ;;
    redux-expert-l2-adaptive-tiles) flags="$expert_stream_flags -DKLD_MLA_ADAPTIVE_TILES -DKLD_PREPARED_DECODE_LAUNCH" ;;
    redux-expert-l2-specialized-tiles) flags="$expert_stream_flags -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH" ;;
    redux-expert-l2-specialized-wide-kda) flags="${expert_stream_flags/-DKLD_KDA_TWO_STRIPES/-DKLD_WIDE_RECURRENT} -DKLD_KDA_FUSED_PREPARE -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH" ;;
    redux-expert-l2-specialized-kda-reduce) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH" ;;
    redux-expert-l2-kda-state-registers) flags="$register16_flags" ;;
    redux-expert-l2-kda-router-pairs) flags="$register16_flags -DKLD_ROUTER_VECTOR_PAIRS" ;;
    redux-expert-l2-kda-router-unroll) flags="$register16_flags -DKLD_ROUTER_UNROLL_DOT" ;;
    redux-expert-l2-early-shared-gate) flags="$register16_flags -DKLD_MOE_EARLY_SHARED_GATE" ;;
    redux-expert-l2-mla-pair-merge) flags="$register16_flags -DKLD_MLA_PAIR_MERGE" ;;
    redux-expert-l2-mla-local-pair-factors) flags="$register16_flags -DKLD_MLA_PAIR_MERGE -DKLD_MLA_LOCAL_PAIR_FACTORS" ;;
    redux-expert-l2-mla-direct-tiles) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT" ;;
    redux-expert-l2-mla-direct-pair) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE" ;;
    redux-expert-l2-mla-direct-local) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_LOCAL_PAIR_FACTORS" ;;
    redux-expert-l2-moe-down-cta) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_LOCAL_PAIR_FACTORS -DKLD_MOE_DOWN_CTA_REDUCE" ;;
    redux-expert-l2-moe-gate-split-major) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_LOCAL_PAIR_FACTORS -DKLD_MOE_GATE_SPLIT_MAJOR" ;;
    redux-expert-l2-mla-direct-local-resident) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_LOCAL_PAIR_FACTORS -DKLD_PACKED_TARGET_RESIDENCY=3" ;;
    redux-expert-l2-mla-direct-local-short-kda) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_LOCAL_PAIR_FACTORS -DKLD_KDA_REGISTER_SHORT_CONTEXT_ONLY" ;;
    redux-expert-l2-mla-grouped-scratch) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_GROUPED_SCRATCH=64" ;;
    redux-expert-l2-mla-grouped-scratch128) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_GROUPED_SCRATCH=128" ;;
    redux-expert-l2-mla-colocate-head-groups) flags="$register16_flags -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_PAIR_MERGE -DKLD_MLA_COLOCATE_HEAD_GROUPS" ;;
    redux-expert-l2-kda-state-registers24) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_STATE_REGISTER_ROWS=24" ;;
    redux-expert-l2-kda-state-registers8) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_STATE_REGISTER_ROWS=8" ;;
    redux-expert-l2-kda-state-l1) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_STATE_L1" ;;
    redux-expert-l2-kda-precompute-beta) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_PRECOMPUTE_BETA" ;;
    redux-expert-l2-kda-state-beta) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_STATE_REGISTER_ROWS=16 -DKLD_KDA_PRECOMPUTE_BETA" ;;
    redux-expert-l2-kda-state-long) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_STATE_REGISTER_ROWS=16 -DKLD_KDA_REGISTER_LONG_CONTEXT_ONLY" ;;
    redux-expert-l2-kda-state-prefetch) flags="$expert_stream_flags -DKLD_KDA_FUSED_PROJECTION_FINISH -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_STATE_REGISTER_ROWS=16 -DKLD_KDA_STATE_PREFETCH" ;;
    redux-expert-l2-kda-tile-qkvg) flags="${expert_stream_flags/-DKLD_KDA_TWO_STRIPES/-DKLD_WIDE_RECURRENT} -DKLD_KDA_FUSED_PREPARE -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_KDA_TILE_QKVG" ;;
    redux-expert-l2-stream-tile-scratch) flags="$expert_stream_flags -DKLD_MLA_ADAPTIVE_TILES -DKLD_MLA_SPECIALIZED_TILE_KERNELS -DKLD_PREPARED_DECODE_LAUNCH -DKLD_MLA_DIRECT_TILE_OUTPUT -DKLD_MLA_STREAM_TILE_SCRATCH" ;;
    redux-expert-l2-bf16-tile128) flags="$expert_stream_flags -DKLD_MLA_BF16_TILE_OUTPUT -DKLD_MLA_TILE_TOKENS=128" ;;
    redux-expert-l2-dense-retain-half) flags="$expert_stream_flags -DKLD_MMA_DENSE_L2_RETAIN_HALF" ;;
    redux-fused-projection-norm) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MMA_BYTE_PERMUTE -DKLD_MMA_DENSE_L2_RETAIN -DKLD_MLA_QUERY_LATENT_PAIRS -DKLD_FUSED_PROJECTION_NORM" ;;
    redux-kda-component-warps) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_KDA_COMPONENT_WARPS" ;;
    redux-kda-specialized-components) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_KDA_SPECIALIZED_COMPONENTS" ;;
    redux-moe-tile-activation) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MOE_ACTIVATION" ;;
    redux-kda-fused-prepare) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_WIDE_RECURRENT -DKLD_KDA_FUSED_PREPARE -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX" ;;
    redux-local-mla-tile32) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MLA_TILE_TOKENS=32" ;;
    redux-local-mla-tile128) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MLA_TILE_TOKENS=128" ;;
    redux-local-mla-residual) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_MOE_RESIDUAL" ;;
    redux-parallel-local-mla) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_KDA_TWO_STRIPES -DKLD_REDUX_TOP8 -DKLD_CTA_LOCAL_TOP8 -DKLD_MLA_WARP_SOFTMAX -DKLD_REDUX_PARALLEL_WEIGHTS" ;;
    kda-wide-current) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_WIDE_RECURRENT" ;;
    mma-weight-rows-global-cache) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MMA_WEIGHTS_AS_A -DKLD_MOE_WEIGHTS_AS_A -DKLD_MMA_VECTOR_WEIGHT_ROWS -DKLD_MMA_WEIGHT_CACHE_GLOBAL" ;;
    moe-residual) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MOE_RESIDUAL" ;;
    moe-activation) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_MOE_ACTIVATION" ;;
    kda-fused-finish) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_KDA_FUSED_PROJECTION_FINISH" ;;
    warp-router) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_WARP_TOP8" ;;
    wide) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_WIDE_RECURRENT" ;;
    interleaved) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_INTERLEAVE_MMA" ;;
    resident) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_TARGET_RESIDENCY=3" ;;
    resident-direct) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_TARGET_RESIDENCY=3" ;;
    unroll2) flags="-DKLD_BF16X2 -DKLD_STRIPED_MLA_MERGE -DKLD_MOE_MMA -DKLD_PROJECTION_MMA -DKLD_PARALLEL_ROUTER -DKLD_DENSE_UNROLL2" ;;
    *) exit 2 ;;
  esac
  router_scope=grid
  case $action in
    grade) ;;
    compile-only) ;;
    phases) flags="$flags -DKLD_PROFILE_PHASES" ;;
    grid-spans)
      if [[ $flags == *-DKLD_CTA_LOCAL_TOP8* ]]; then router_scope=cta; fi
      flags="$flags -DKLD_PROFILE_GRID_SPANS"
      ;;
    *) exit 2 ;;
  esac

  run="$root/$id"
  mkdir "$run"
  mkdir "$run/bench" "$run/source"
  (cd "$fixture"; sha256sum --check "$root/fixture.sha256") > "$run/upstream-sha256.log"
  cp "$fixture"/{baseline,benchmark,check,reference,shapes}.py "$fixture/problem.yaml" "$run/bench"
  cp "$source"/{packed_gemv,cooperative_kda,cooperative_moe,kda_prefix,cooperative_decode}.py "$run/bench"
  if [[ $action == phases ]]; then cp "$source/profile_full_phases.py" "$run/bench"; fi
  if [[ $action == grid-spans ]]; then cp "$source/profile_grid_spans.py" "$run/bench"; fi
  cp "$source"/*.cu "$source"/*.cuh "$run/source"
  python3 "$source/build_candidate.py" --full-decode "$fixture" "$run/bench/solution.py"
  (cd "$run"; sha256sum source/* bench/*.py bench/problem.yaml > source-sha256.txt)
  device_options=(--cpus 2)
  recorded_gpu=none
  if [[ $action != compile-only ]]; then
    exec 9>"$root/gpu$slot.lock"
    flock -w 600 9
    memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    running=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ ! $memory =~ ^[0-9]+$ || $memory -gt 50 || -n $running ]]; then
      printf 'GPU %s is busy (%s MiB); grading was skipped\n' "$slot" "$memory" >&2
      exit 3
    fi
    device_options=(--gpus "device=$gpu" --cpus 4)
    recorded_gpu=$gpu
  fi
  printf 'image=%s\ngpu=%s\nrevision=%s\nmode=%s\nblocks_per_sm=%s\naction=%s\n' \
    "$image" "$recorded_gpu" "$revision" "$mode" "$blocks" "$action" > "$run/runtime.txt"
  printf '%s\n' "$flags" > "$run/compile-flags.txt"
  docker run --rm --network none "${device_options[@]}" --ipc private \
    --mount "type=bind,src=$run,dst=/out" --user "$(id -u):$(id -g)" \
    --env HOME=/tmp --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
    --env KLD_FULL_LIBRARY=/out/cooperative_decode.so --env "KLD_BLOCKS_PER_SM=$blocks" \
    --env "KLD_ACTION=$action" --env "KLD_GRID_TOP8_SCOPE=$router_scope" \
    --env "KLD_COMPILE_FLAGS=$flags" --entrypoint sh "$image" -c '
      set -eu
      # KLD_COMPILE_FLAGS is selected from the fixed options above.
      nvcc -O3 $KLD_COMPILE_FLAGS -arch=sm_120 --shared -Xcompiler=-fPIC \
        /out/source/cooperative_decode.cu -o /out/cooperative_decode.so > /out/compile.log 2>&1
      cd /out/bench
      if [ "$KLD_ACTION" = "compile-only" ]; then
        sha256sum /out/cooperative_decode.so > /out/binary-sha256.txt
      elif [ "$KLD_ACTION" = "phases" ]; then
        python3 profile_full_phases.py > /out/phases.json 2>&1
      elif [ "$KLD_ACTION" = "grid-spans" ]; then
        python3 profile_grid_spans.py > /out/grid-spans.json 2>&1
      else
        python3 check.py > /out/check.log 2>&1
        python3 benchmark.py > /out/benchmark.log 2>&1
      fi
    '
  if [[ $action == grade ]]; then cat "$run/check.log" "$run/benchmark.log"; fi
}

main "$@"
