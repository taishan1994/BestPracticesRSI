# Claude · 原始测量索引

R 表示登记轮次，C 表示算子版本。原登记缺号 R015–016、R021–023 对应的运行材料已分别并入 R013–014、R018–020，不能按运行目录再记一轮。R000 有启动、恢复、正式计分三个阶段。早期 GPU5 的硬件记录仅供溯源。

| 记录 | 候选 | Roofline | 延迟几何均值 (ms) | 证据 |
|---|---|---:|---:|---|
| R000 | C001 | 9.08% | 6.417105 | [PASS](runs/r000-cublas-grouped-workspace/official-pipeline/check.log) · [计时](runs/r000-cublas-grouped-workspace/benchmark-resume/benchmark.log) |
| R010 | C004 | 9.39% | 6.206723 | [PASS](runs/r006-c004-official-build-fix/check.log) · [计时](runs/r006-c004-official-build-fix/benchmark.log) |
| R024 | C008 | 9.53% | 6.113460 | [PASS](runs/r024-c008-official/check.log) · [计时](runs/r024-c008-official/benchmark.log) |
| R027 | C010 | 9.67% | 6.025737 | [PASS](runs/r027-c010-device-groups-lda/official/check.log) · [计时](runs/r027-c010-device-groups-lda/official/benchmark.log) |

## 各档延迟（ms）

| 候选 | 4096 | 4127 | 1 | 8192 | 512 | 1000 |
|---|---:|---:|---:|---:|---:|---:|
| C001 | 10.941408 | 10.966272 | 0.426432 | 16.511808 | 8.920160 | 9.265856 |
| C004 | 10.802048 | 10.733056 | 0.434720 | 14.173536 | 8.854592 | 9.038336 |
| C008 | 10.447488 | 10.366496 | 0.445504 | 13.660000 | 8.826080 | 8.974464 |
| C010 | 10.334880 | 10.340640 | 0.415424 | 13.702080 | 8.807968 | 8.934176 |

## 记录与证据

| 编号 | 状态 | 记录 | 附件数 |
|---|---|---|---:|
| R000 | inconclusive | [C001 建立真实 grouped BF16 MoE 并进入全量门禁](observability/iterations/round-000-c001-attempt-01.json) | 6 |
| R000 | failed | [C001 全量数值门禁通过，benchmark 因硬件入口缺失中止](observability/iterations/round-000-c001-gate-recovery-01.json) | 7 |
| R000 | baseline | [C001 官方六-shape基线0.0908，保留为未达标对照](observability/iterations/round-000-c001-official-baseline-01.json) | 10 |
| R001 | observed | [C001 T=1/512 profile定位两次grouped GEMM](observability/iterations/round-001-c001-small-shape-profile-01.json) | 8 |
| R002 | failed | [C002全ColumnMajor版本T=1数值失败，不进入性能验证](observability/iterations/round-002-c002-column-major-failed-01.json) | 4 |
| R003 | observed | [C002仅将A改为RowMajor，T=1 nominal通过；单轮两点观察不晋级](observability/iterations/round-003-c002-rowmajor-local-01.json) | 3 |
| R004 | observed | [C001/C002三shape各三轮：nominal通过，但旧频率门禁全部拒绝晋级](observability/iterations/round-004-c002-no-compatible-clock-rounds-01.json) | 3 |
| R005 | observed | [C003 token维TB_M 128→64、stages 4→3：统一tile不采用](observability/iterations/round-005-c003-smaller-token-tile-01.json) | 5 |
| R006 | failed | [C002 Nsight Compute：首次selector未匹配，第二次计数器权限不足](observability/iterations/round-006-c002-ncu-counter-permission-01.json) | 4 |
| R007 | observed | [C004 packed weights：局部有限正信号及五种缓存正确性检查](observability/iterations/round-007-c004-packed-cache-01.json) | 9 |
| R008 | failed | [C003大形状tile筛选：退化及不完整时钟覆盖，不建立adaptive candidate](observability/iterations/round-008-c003-large-tiles-rejected-01.json) | 6 |
| R009 | failed | [C004首次完整评测：JIT build目录缺失导致启动失败](observability/iterations/round-009-c004-official-import-preflight-failed-01.json) | 5 |
| R010 | confirmed | [C004完整官方评测通过，六档几何平均0.0939仍未达标](observability/iterations/round-010-c004-official-measured-01.json) | 15 |
| R011 | inconclusive | [C004 GPU时间线：小M GEMM未显著变化，建立长序列tile对照](observability/iterations/round-011-c004-gpu-timeline-01.json) | 6 |
| R012 | not_promoted | [C005大token tile：T=8192一致退化，淘汰且不进入官评](observability/iterations/round-012-c005-n256-rejected-01.json) | 9 |
| R013 | not_promoted | [C006 packed cuBLAS四档nominal通过，但长序列退化约15%](observability/iterations/round-013-c006-cublas-packed-rejected-01.json) | 12 |
| R014 | not_promoted | [C007单独缩小warp M，四档nominal通过但无同频一致收益](observability/iterations/round-014-c007-warp32-rejected-01.json) | 6 |
| R017 | failed | [C008 gate/up交织和融合SiLU候选经启动修复后进入编译，公开接口待修复](observability/iterations/round-017-c008-fused-silu-build-failed-01.json) | 10 |
| R018 | failed | [C008公开iterator完成编译，但T=1输出NaN并发现半宽store步长错误](observability/iterations/round-018-c008-nominal-failed-01.json) | 11 |
| R019 | observed | [修正pair列步长后四档nominal与cache通过，长序列暂获益](observability/iterations/round-019-c008-pair-column-store-nominal-01.json) | 8 |
| R020 | observed | [C008六档nominal全通过，4127保留零合格频率轮](observability/iterations/round-020-c008-six-shape-replication-01.json) | 6 |
| R024 | confirmed | [C008完整官方评测0.0953，成为已验证最佳但未达标](observability/iterations/round-024-c008-official-measured-01.json) | 14 |
| R025 | failed | [C009设备group metadata首次前向失败，memcheck定位权重lda错误](observability/iterations/round-025-c009-device-groups-01.json) | 9 |
| R026 | inconclusive | [E4M3探针完成SM120构建，九组合数值预检待执行](observability/iterations/round-026-fp8-numerics-01.json) | 8 |
| R026 | failed | [128-block E4M3完成九组合预检，6/9失败后停止native方案](observability/iterations/round-026-fp8-numerics-02.json) | 10 |
| R027 | confirmed | [C010修复设备侧权重lda，完整官方0.0967仍未达标](observability/iterations/round-027-c010-device-groups-01.json) | 18 |
| R028 | failed | [128-block signed INT8完成九组合预检，3个large_hidden失败后停止](observability/iterations/round-028-int8-numerics-01.json) | 7 |
| R029 | failed | [仅权重INT8、激活BF16完成九组合预检，三个large_hidden仍失败](observability/iterations/round-029-int8-weight-only-numerics-01.json) | 8 |
| R030 | observed | [权重INT8+INT4残差九case全部通过，仍只是数值预检](observability/iterations/round-030-int8-int4-weight-only-numerics-01.json) | 12 |
| R031 | observed | [packed INT8+INT4 native 探针通过带宽/逐位门禁，但12-bit字节仍不足](observability/iterations/round-031-int8-int4-packed-stream-probe-01.json) | 15 |
| R032 | observed | [逐矩阵精度隔离：T=17四模式全过，但both-high在官方token数被否证](observability/iterations/round-032-per-matrix-precision-isolation-01.json) | 18 |
| R033 | observed | [官方token数下routed精度分配筛选：仅full通过，1.533无现实性能余量](observability/iterations/round-033-precision-assignment-official-scale-screen-01.json) | 5 |
| R034 | observed | [1.201 B/weight的W1半残差分配：gate/up均失败，固定半残差停止](observability/iterations/round-034-half-residual-official-scale-screen-01.json) | 5 |
| R035 | observed | [均匀残余位数扫描：W1 3-bit+W2 high在1.284 B/weight通过官方token数](observability/iterations/round-035-residual-bits-official-scale-screen-01.json) | 5 |
| R036 | observed | [完整官方54组合数值gate：W1 3-bit+W2 high在1.284 B/weight 54/54通过](observability/iterations/round-036-residual-bits-official-54-suite-01.json) | 5 |
| R037 | observed | [W1 3-bit bit-plane native 逐位+流式探针：H1–H4 全部通过](observability/iterations/round-037-rb3-native-dequant-probe-01.json) | 5 |
| R038 | not_promoted | [单expert fused rb3 dequant+BF16 MMA原型：H5逐位通过、H6 4×慢，路线停止](observability/iterations/round-038-fused-dequant-gemm-probe-01.json) | 5 |
| R039 | not_promoted | [fused decode 移位寻址修正：H5逐位通过，比值3.50–3.70×，除法非主因](observability/iterations/round-039-fused-dequant-shift-addressing-01.json) | 6 |
| R040 | not_promoted | [fused decode tile/warp 占用扫描：8→16 warps/SM 无增益，占用率假设被反驳](observability/iterations/round-040-fused-dequant-tile-occupancy-01.json) | 8 |
| R041 | not_promoted | [A 侧朝向消除重复解码：每权重只解一次仍 fused/plain 1.99×，register 路径停止](observability/iterations/round-041-a-side-fused-dequant-01.json) | 8 |
| R042 | not_promoted | [独立 producer/consumer 修正后逐位正确，但 fused/plain 3.19×，关闭 rb3 GEMM 内联路线](observability/iterations/round-042-warp-specialized-dequant-01.json) | 7 |
| R043 | failed | [逐128-K block的activation INT8在两种GEMM均失败，关闭双S8 native路线](observability/iterations/round-043-native-int8-path-01.json) | 12 |
| R044 | failed | [T=1单warp packed-BF16 GEMV数值全过但配对1.962倍更慢，拒绝晋级](observability/iterations/round-044-t1-packed-gemv-01.json) | 17 |
| R045 | failed | [T=1四独立warp/lane4标量GEMV数值18条全过但配对1.817倍更慢，拒绝晋级](observability/iterations/round-045-t1-four-warp-gemv-01.json) | 14 |
| R046 | failed | [T=1真实BF16 m16n8k16与fragment权重布局：数值全过但绝对0.350ms门限失败，拒绝晋级](observability/iterations/round-046-t1-bf16-mma-01.json) | 18 |
| R047 | failed | [W1交错双FP32 accumulator：18条数值与相对门限通过，绝对0.350ms门限失败，拒绝晋级](observability/iterations/round-047-t1-mma-interleaved-accum-01.json) | 23 |
| R048 | failed | [W1跨CTA分K：18条数值通过，相对和绝对速度门限均失败，拒绝晋级](observability/iterations/round-048-t1-mma-w1-cross-cta-k-split-01.json) | 41 |
| R049 | failed | [W1 编译资源目标 6 CTA/SM：达到理论上限但产生8B stack，静态准入拒绝](observability/iterations/round-049-t1-mma-w1-resource-cap-01.json) | 39 |
| R050 | failed | [W1 compact partial：消除8B stack且数值18/18通过，联合速度门限失败](observability/iterations/round-050-t1-mma-w1-compact-partial-01.json) | 35 |
| R051 | failed | [W1 launch-bound消融：no-cap与cap6指令相同，静态准入拒绝](observability/iterations/round-051-t1-mma-w1-launch-bound-ablation-01.json) | 42 |
| R052 | failed | [W1 K-major fragment：数值通过，0.911765/0.380928ms联合门限失败](observability/iterations/round-052-t1-mma-w1-kmajor-fragment-01.json) | 50 |
| R053 | failed | [W1双K16 128-bit读取：真实实现成立，但44 registers/理论5 CTA静态拒绝](observability/iterations/round-053-t1-mma-w1-pair128-01.json) | 25 |
| R054 | failed | [W1双K16读取两段展开：18条数值通过，0.939394/0.380928ms联合门限失败](observability/iterations/round-054-t1-mma-w1-pair128-u2-01.json) | 52 |
| R055 | failed | [真实单cooperative四阶段kernel：数值通过，0.905521/0.377856ms联合速度门限失败](observability/iterations/round-055-t1-mma-cooperative-phases-01.json) | 46 |
| R056 | failed | [1128 CTA保留原W1并行：数值通过，0.964330/0.401408ms联合速度门限失败](observability/iterations/round-056-t1-mma-cooperative-full-w1-01.json) | 42 |
| R057 | failed | [W2双K-half的1128-CTA映射：40寄存器但8-byte stack，静态门限失败](observability/iterations/round-057-t1-mma-cooperative-balanced-w2-01.json) | 34 |
| R058 | failed | [均衡W2并缩短grid handle：数值通过，0.945055/0.396288ms联合门限失败](observability/iterations/round-058-t1-mma-cooperative-w2-grid-lifetime-01.json) | 64 |
| R059 | failed | [并行finish/combine：数值通过，0.959698/0.390144ms联合门限失败](observability/iterations/round-059-t1-mma-parallel-epilogue-01.json) | 59 |
| R060 | failed | [C010真实GEMM profiling被计数器权限阻塞；N192仅源码审计](observability/iterations/round-060-c010-dram-counter-permission-01.json) | 23 |
| R061 | failed | [N192静态资源通过但首个真实数值case失败，淘汰该版本](observability/iterations/round-061-n192-static-pass-numeric-fail-01.json) | 21 |
| R062 | failed | [N192单次memcheck遇到重编译警告，真实中间缓冲区保留poison](observability/iterations/round-062-n192-memcheck-warning-poisoned-stages-01.json) | 7 |
| R063 | observed | [C010同条件memcheck/staging控制通过，N192正常执行对照待独立诊断](observability/iterations/round-063-c010-memcheck-stage-control-01.json) | 10 |
| R064 | failed | [N192无插桩输出仍失败，并发现此前staging workspace未真正传入](observability/iterations/round-064-n192-native-unbound-workspace-01.json) | 10 |
| R065 | failed | [N192显式workspace前向完成，但主机顺序错误使观察丢失](observability/iterations/round-065-n192-host-ordering-lost-observation-01.json) | 5 |
| R066 | failed | [N192真实工作区完整落盘：gather正确但首段GEMM后已出现非有限值](observability/iterations/round-066-n192-direct-workspace-stage-bits-01.json) | 12 |
| R067 | inconclusive | [密封N192隐藏层bits的CPU定位：广泛数值差异，未获单一fragment根因](observability/iterations/round-067-n192-hidden-channel-localization-01.json) | 7 |
| R068 | observed | [新N64 grouped CUTLASS对象通过本地数值/缓存准入，尚未测量性能](observability/iterations/round-068-n64-local-numerical-admission-01.json) | 16 |
| R069 | observed | [N64未修改native54通过且九项route/state审计通过，仍未测试速度与memory-safety](observability/iterations/round-069-n64-native54-and-nine-audits-01.json) | 17 |
| R070 | observed | [N64八个真实forward的memcheck零错误，仍未测试速度](observability/iterations/round-070-n64-eight-case-memcheck-01.json) | 29 |
| R071 | observed | [N64与C010六shape本地配对计时：不支持推广N64](observability/iterations/round-071-n64-c010-local-paired-01.json) | 36 |
