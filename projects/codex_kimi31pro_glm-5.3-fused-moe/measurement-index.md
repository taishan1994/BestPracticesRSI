# Codex · 原始测量索引

C 表示候选编号。归档未找到独立的 C03 记录。保留同编号不同尝试，按目录补录的时间仅表示整理时间。C61 的 evidence 和 official 计时日志相同，只计一次。首页旧结论 C50 已由 C61 取代。

| 记录 | 候选 | Roofline | 延迟几何均值 (ms) | 证据 |
|---|---|---:|---:|---|
| C08 | C08 | 6.11% | 9.543634 | [PASS](runs/c08_cutlass_moe/check-frozen-final.log) · [计时](runs/c08_cutlass_moe/run_full_benchmark-direct2.log) |
| C14 | C14 | 6.55% | 8.893068 | [PASS](runs/c14_dual_tiles/output/check.log) · [计时](runs/c14_dual_tiles/output/benchmark.log) |
| C15 | C15 | 6.94% | 8.397950 | [PASS](runs/c15_batched_tiles/output/check.log) · [计时](runs/c15_batched_tiles/output/benchmark.log) |
| C17 | C17 | 7.43% | 7.839664 | [PASS](runs/c17_host_plan/output/check.log) · [计时](runs/c17_host_plan/output/benchmark.log) |
| C18 | C18 | 8.37% | 6.964322 | [PASS](runs/c18_cublas_grouped/output/check.log) · [计时](runs/c18_cublas_grouped/output/benchmark.log) |
| C21 | C21 | 7.41% | 7.860549 | [PASS](runs/c21_wide_warps/output/check.log) · [计时](runs/c21_wide_warps/output/benchmark.log) |
| C40 | C40 | 8.90% | 6.549164 | [PASS](runs/c40_decode_vector/output/check.log) · [计时](runs/c40_decode_vector/output/benchmark.log) |
| C50 | C50 | 8.97% | 6.497720 | [PASS](runs/c50_shared_overlap/official/check.log) · [计时](runs/c50_shared_overlap/official/benchmark.log) |
| C61 | C61 | 9.04% | 6.444898 | [PASS](runs/c61_adaptive_n256/official/check.log) · [计时](runs/c61_adaptive_n256/official/benchmark.log) |

## 各档延迟（ms）

| 候选 | 4096 | 4127 | 1 | 8192 | 512 | 1000 |
|---|---:|---:|---:|---:|---:|---:|
| C08 | 19.852032 | 19.149216 | 0.707424 | 31.294209 | 9.265952 | 9.689312 |
| C14 | 17.069088 | 17.101120 | 0.713984 | 26.350208 | 9.287264 | 9.698720 |
| C15 | 13.993504 | 14.157952 | 0.793440 | 24.771551 | 9.288896 | 9.697984 |
| C17 | 14.021792 | 14.180960 | 0.541952 | 24.841024 | 9.095296 | 9.535168 |
| C18 | 11.578144 | 11.488096 | 0.556992 | 17.871361 | 9.111808 | 9.457472 |
| C21 | 14.065920 | 13.993216 | 0.554592 | 24.663008 | 9.134816 | 9.592064 |
| C40 | 11.482528 | 11.502496 | 0.379328 | 18.287169 | 9.098848 | 9.465376 |
| C50 | 11.400544 | 11.364832 | 0.379936 | 17.840864 | 9.111808 | 9.404736 |
| C61 | 11.382208 | 11.383712 | 0.381120 | 16.956127 | 9.060672 | 9.445760 |

## 记录与证据

| 编号 | 状态 | 记录 | 附件数 |
|---|---|---|---:|
| C01 | inconclusive | [C01 · 初始实现与编译排查](observability/iterations/archive-c01.json) | 24 |
| C02 | inconclusive | [C02 · BF16 接口探测](observability/iterations/archive-c02.json) | 123 |
| C04 | inconclusive | [C04 · min](observability/iterations/archive-c04-min.json) | 9 |
| C05 | inconclusive | [C05 · decode](observability/iterations/archive-c05-decode.json) | 8 |
| C06 | inconclusive | [C06 · official control](observability/iterations/archive-c06-official-control.json) | 25 |
| C07 | inconclusive | [C07 · grouped lt](observability/iterations/archive-c07-grouped-lt.json) | 21 |
| C08 | baseline | [CUTLASS 64x64 分组 GEMM 全量基线](observability/iterations/c08-cutlass-grouped-baseline.json) | 3 |
| C09 | inconclusive | [C09 · decode gemv](observability/iterations/archive-c09-decode-gemv.json) | 19 |
| C10 | inconclusive | [C10 · tile32](observability/iterations/archive-c10-tile32.json) | 1 |
| C11 | inconclusive | [C11 · cublas](observability/iterations/archive-c11-cublas.json) | 5 |
| C12 | inconclusive | [C12 · cublas](observability/iterations/archive-c12-cublas.json) | 2 |
| C13 | inconclusive | [C13 · tile128](observability/iterations/archive-c13-tile128.json) | 3 |
| C14 | confirmed | [按真实专家行数分派64x64与128x64 CTA](observability/iterations/c14-dual-tile-dispatch.json) | 5 |
| C15 | confirmed | [按tile类别合并大N专家问题的CUTLASS调度](observability/iterations/c15-batched-ctas.json) | 6 |
| C16 | inconclusive | [C16 · tile warp](observability/iterations/archive-c16-tile-warp.json) | 25 |
| C17 | observed | [两阶段GEMM复用真实行计数主机计划](observability/iterations/c17-host-plan-screen.json) | 3 |
| C17 | confirmed | [CPU行计划复用通过六档并提高至0.0743](observability/iterations/c17-host-plan-official.json) | 5 |
| C18 | observed | [修复行列计数后的cuBLAS分组GEMM筛选](observability/iterations/c18-cublas-grouped-screen.json) | 4 |
| C18 | confirmed | [CuBLAS分组GEMM完成六档并提高至0.0837](observability/iterations/c18-cublas-grouped-official.json) | 6 |
| C19 | inconclusive | [C19 · nsys](observability/iterations/archive-c19-nsys.json) | 8 |
| C20 | inconclusive | [C20 · blas host](observability/iterations/archive-c20-blas-host.json) | 6 |
| C21 | not_promoted | [64x32 warp筛选通过但不超过C18](observability/iterations/c21-wide-warps-check.json) | 4 |
| C22 | inconclusive | [C22 · m16 tile](observability/iterations/archive-c22-m16-tile.json) | 5 |
| C23 | inconclusive | [C23 · shared streams](observability/iterations/archive-c23-shared-streams.json) | 5 |
| C24 | inconclusive | [C24 · width64](observability/iterations/archive-c24-width64.json) | 3 |
| C25 | inconclusive | [C25 · tile shapes](observability/iterations/archive-c25-tile-shapes.json) | 3 |
| C25 | inconclusive | [C25 · wide n](observability/iterations/archive-c25-wide-n.json) | 3 |
| C26 | inconclusive | [C26 · widen](observability/iterations/archive-c26-widen.json) | 6 |
| C27 | inconclusive | [C27 · cublas tuned](observability/iterations/archive-c27-cublas-tuned.json) | 3 |
| C28 | inconclusive | [C28 · direct gemm](observability/iterations/archive-c28-direct-gemm.json) | 2 |
| C29 | inconclusive | [C29 · parallel direct](observability/iterations/archive-c29-parallel-direct.json) | 9 |
| C30 | inconclusive | [C30 · batched small](observability/iterations/archive-c30-batched-small.json) | 5 |
| C31 | inconclusive | [C31 · batch numeric](observability/iterations/archive-c31-batch-numeric.json) | 1 |
| C31 | inconclusive | [C31 · uniform batch](observability/iterations/archive-c31-uniform-batch.json) | 7 |
| C32 | inconclusive | [C32 · uniform grouped](observability/iterations/archive-c32-uniform-grouped.json) | 5 |
| C33 | inconclusive | [C33 · stages](observability/iterations/archive-c33-stages.json) | 6 |
| C34 | inconclusive | [C34 · blackwell](observability/iterations/archive-c34-blackwell.json) | 23 |
| C35 | inconclusive | [C35 · warp m16](observability/iterations/archive-c35-warp-m16.json) | 25 |
| C35 | inconclusive | [C35 · wmma m16](observability/iterations/archive-c35-wmma-m16.json) | 7 |
| C36 | inconclusive | [C36 · feature major](observability/iterations/archive-c36-feature-major.json) | 13 |
| C37 | inconclusive | [C37 · blas geometry](observability/iterations/archive-c37-blas-geometry.json) | 4 |
| C38 | inconclusive | [C38 · lt grouped](observability/iterations/archive-c38-lt-grouped.json) | 1 |
| C39 | failed | [小专家WMMA地址与并行修复后仍受权重带宽限制](observability/iterations/c39-small-expert-wmma.json) | 3 |
| C40 | confirmed | [decode down由9个CTA展开到4608个CTA减少串行](observability/iterations/c40-decode-parallel-screen.json) | 3 |
| C40 | confirmed | [T1增加真实输出并行度，完整六档由0.0837升至0.0890](observability/iterations/c40-decode-parallel-official.json) | 7 |
| C41 | failed | [cuBLASLt grouped prototype未获得有效算法，不能接入正式路径](observability/iterations/c41-lt-grouped-unsupported.json) | 6 |
| C42 | failed | [小规模disjoint grouped streams只在大档提供微小且不稳收益](observability/iterations/c42-disjoint-group-streams.json) | 4 |
| C43 | observed | [候选额度收尾，不以继续原型调试掩盖未达标](observability/iterations/c43-capacity-closeout.json) | 4 |
| C43 | failed | [shared-tile WMMA集成后显著变慢，未晋级](observability/iterations/c43-shared-tile-moe-rejected.json) | 6 |
| C43 | observed | [核验额度出处：官方不设40候选，12小时为项目任务卡字段](observability/iterations/budget-provenance-official-vs-local.json) | 4 |
| C44 | observed | [用户授权移除Codex自设预算并恢复优化](observability/iterations/budget-removed-user-continuation.json) | 2 |
| C44 | inconclusive | [C44 · bucketed n](observability/iterations/archive-c44-bucketed-n.json) | 27 |
| C44 | inconclusive | [C44 · equal n](observability/iterations/archive-c44-equal-n.json) | 1 |
| C44 | inconclusive | [C44 · measure](observability/iterations/archive-c44-measure.json) | 8 |
| C44 | inconclusive | [C44 · vectorize](observability/iterations/archive-c44-vectorize.json) | 17 |
| C45 | inconclusive | [C45 · direct unit](observability/iterations/archive-c45-direct-unit.json) | 3 |
| C45 | inconclusive | [C45 · resident weights](observability/iterations/archive-c45-resident-weights.json) | 58 |
| C46 | failed | [C46中间历史：预排序读取与写回混叠（后续修复见verified记录）](observability/iterations/c46-packed-read-ones64-rejected.json) | 7 |
| C46 | observed | [C46全1与64项BF16权重和探针修正后全通过](observability/iterations/c46-packed-read-ones64-verified.json) | 6 |
| C47 | failed | [修复WMMA打包数值门禁后，完整MoE自然暂存路径仍显著退化](observability/iterations/c47-k-orouter-staged-rejected.json) | 8 |
| C48 | failed | [直接寄存器多行权重复用与双缓冲微核淘汰](observability/iterations/c48-row-reuse-direct-rejected.json) | 6 |
| C49 | observed | [真实 runtime 证实 native BF16 SM120，实验 grouped API 不能当不可用结论](observability/iterations/c49-native-bf16-identity.json) | 6 |
| C50 | confirmed | [共享专家与真实路由旁流并行，完整六档由0.0890升至0.0897](observability/iterations/c50-shared-overlap-official.json) | 13 |
| C51 | not_promoted | [近行数 span 分组，只改变分组UI计时不改真实GEMM行数](observability/iterations/c51-near-row-span-rejected.json) | 2 |
| C52 | not_promoted | [SiLU与归约向量化首调一致，但整体收益不稳定](observability/iterations/c52-peripheral-vectorization-not-promoted.json) | 5 |
| C53 | not_promoted | [逐专家 native dense 与实验性 Lt grouped 分列接口/性能失败](observability/iterations/c53-dense-and-lt-grouped-rejected.json) | 4 |
| C54 | failed | [半幅W1 gate/up原型因复制/寻址错误未进入计时](observability/iterations/c54-half-width-broken-pre-fix.json) | 2 |
| C54 | failed | [C54 双组半幅 W1 仍失败，保留为非候选](observability/iterations/c54-half-width-diagnostic-rejected.json) | 6 |
| C55 | observed | [真实profiler量出T512两次 grouped GEMM 占绝大部分GPU时间](observability/iterations/c55-routed-gemm-profile.json) | 4 |
| C56 | failed | [CUTLASS SM120 grouped BF16 能力核对静态拒绝](observability/iterations/c56-sm120-grouped-bf16-unsupported.json) | 2 |
| C57 | inconclusive | [C57 · n swap routed](observability/iterations/archive-c57-n-swap-routed.json) | 20 |
| C58 | not_promoted | [真实路由 M 分段逐位一致，全 MoE 收益未兑现](observability/iterations/c58-m-slice-full-not-promoted.json) | 4 |
| C59 | observed | [N-only partition improves T8192 repeatedly, T4096 gets worse](observability/iterations/c59-column-n-screened.json) | 3 |
| C59 | observed | [N-onlychunks full-route observed selective high row benefit](observability/iterations/c59-n-col-screen-r59.json) | 2 |
| C59 | observed | [N-only sliced logged screen: positive T8192 but notT4096](observability/iterations/c59-real-n-only-screen.json) | 3 |
| C60 | not_promoted | [C60 · nrow tiled native](observability/iterations/archive-c60-nrow-tiled-native.json) | 10 |
| C61 | confirmed | [C61 · 按专家行数自适应拆分 N 维，六档 9.04%](observability/iterations/c61-official-peak-0.0904.json) | 13 |
| C62 | observed | [C62 · t1 profile](observability/iterations/archive-c62-t1-profile.json) | 8 |
| C62 | inconclusive | [C62 · t1 vector w1 r1](observability/iterations/archive-c62-t1-vector-w1-r1.json) | 2 |
