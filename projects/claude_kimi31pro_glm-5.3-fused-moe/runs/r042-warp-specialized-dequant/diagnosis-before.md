# R042 预登记：producer/consumer 重叠的 fused rb3→BF16 GEMM

## 为什么这是新假设，而不是 R038–R041 已禁止的微调

R041 已永久停止 CUTLASS 2.x `MmaPipelined` register 路径的 fused 反量化
（A、B 两个朝向）。该路径的结构是：同一个 warp 先 `load()` 全局 packed
权重到寄存器并逐元素 decode，再 `store()` 到 smem，`__syncthreads()` 后才
允许 MMA。decode、全局读取、MMA 三者在**同一指令流**上串行，所以 R041b 在
“每权重只解一次、1024 CTA 满 GPU”下仍得到 fused/plain = 1.989×。

R042 检验的是另一件事：**把 decode 放进独立的 producer warp，让 BF16 MMA
在 consumer warp 上同时运行**，中间用多 stage smem 缓冲解耦。这不是同一
路线的 tile/warp/占用参数微调，而是把三条串行的工作放到不同的执行单元上。
R037 已独立测得流式 decode 在足够并发下是内存受限（1.06 T weights/s、
≈1.36 TB/s）；R041b 测得 packed 读取 0.517 ms 的 roofline。若 decode ALU
（按 R037 的每权重指令数估算约 0.1–0.2 ms）能被 packed 读取掩盖，则 fused
应接近字节比 0.703，即 fused/plain ≈0.70，而不是 1.99。

## 已有证据与定量预期

- R041b（G=32、tokens=128、1024 CTA、N-tile=1、每权重解 1 次）：
  fused 1.610752 ms / plain 0.809984 ms = 1.9886×；fused 85.33 TF/s、
  plain 169.68 TF/s；packed 755.0 MB、plain 1073.7 MB（字节比 0.703）；
  fused 有效读带宽 0.469 TB/s vs plain 1.326 TB/s。
- 纯 packed 读取 755.0 MB / 1.46 TB/s ≈ 0.517 ms；decode 增量约 0.801 ms。
- 若重叠成立：fused 时间应接近 max(packed 读取 ≈0.52 ms, MMA ≈0.34 ms +
  流水填充)，即 0.52–0.62 ms 量级；对 plain 0.81 ms 的比值 0.64–0.77。
- 预登记门限取 fused/plain ≤ 0.80，给流水启动、屏障和消费者与生产者的
  不完全均衡留 ~10–15% 余量。

## 本轮变更（实现前写定）

新增 `int8_rb3_ws_gemm_probe.cu/.py`，一个手写 warp-specialized 内核：

- 线程块 256 线程 = 4 consumer warps（线程 0–127）+ 4 producer warps
  （线程 128–255）。
- Block tile 复用 R041 的 128(M)×128(N)×32(K)；WarpShape 64×64×32；
  InstructionShape 16×8×16；`DefaultMmaCore` 的 Policy/MmaPolicy 不变。
- smem 改成 4 stage：`MmaBase<Shape, Policy, 4>::SharedStorage`，A 每 stage
  128×32 bf16 = 8 KiB、B 每 stage 32×128 bf16 = 8 KiB，共 64 KiB；epilogue
  与 mainloop 用 union（同 CUTLASS `Gemm` 的 SharedStorage），在 mainloop
  结束后 `__syncthreads()` 再进入 epilogue。
- Producer：用与 R041 完全相同的 `PackedRb3Iterator`（A，行主序 packed
  rb3）`load()` 全局 fragment，`SmemIteratorA/B`（RegularTileIterator，
  ThreadMap 即 `MmaCore::IteratorThreadMapA/B`，由 128 个 producer 线程
  执行）`store()` 到当前 stage；B 由同一批 producer 用普通
  `PredicatedTileIterator` 拷贝。生产者在 k≥kStages 时先等 empty(stage)。
- Consumer：直接驱动 `warp::MmaTensorOp`（`Policy::Operator`），
  warp 偏移、`set_kgroup_index`、每 stage 两次 kgroup 的 fragment 加载与
  `warp_mma` 顺序复制 `MmaPipelined::gemm_iters` 的读侧序列；在把该 stage
  的 fragment 读入寄存器后立即 arrive empty(stage)，让 producer 可以提前
  重填。
- 同步：`cutlass::arch::NamedBarrier`，ready/empty 各 4 个，共 8 个用户
  barrier id（CUTLASS 保留 8 个，effective id 8–15）；每次释放的参与者
  都是 256 线程（producer 用 `arrive`、consumer 用 `sync` 配对，empty 相反）。
- 前 kStages 个 stage 由 producer 无等待填充；消费者按 stage 顺序消费。
- Epilogue：复用 R041 的 `DefaultEpilogueTensorOp` 实例化，只由 128 个
  consumer 线程以虚拟 thread_idx 0–127 / warp_idx 0–3 执行（producer 线程
  跳过），因此输出映射与 R041/plain 完全相同。
- fused 与 plain 只差 A 的全局 iterator：fused 用 `PackedRb3Iterator`，
  plain 用 `PredicatedTileIterator`（BF16）。两者共用同一 consumer、
  barrier 与 epilogue 代码，所以时间差只反映 A 侧 decode。
- 宿主端沿用 R041 的 header/rows 处理与 `TORCH_CUDA_ARCH_LIST=12.0`、
  `-O3 -lineinfo --fmad=false`、CUTLASS 4.3.5 构建。

## 探针配置与固定条件

- 物理 GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，单可见设备
  （`CUDA_VISIBLE_DEVICES` 用 UUID）。
- 与 R041b 相同：G=32 个真实 expert 沿 M 堆叠，tokens=128，1024 CTA，
  K=4096，header.N=G*4096；输入种子、reference、packed 量化（residual_bits=3）
  与 R030/R037 冻结件一致。
- 5 warmup + 15 samples、每样本 128 MiB L2 flush、CUDA events、median、
  AB/BA 五轮；每轮前后 `(SM clock, memory clock)` 完全一致才计入，
  不一致的轮次保留原始数据但排除。
- 冻结：R030 `a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`、
  R037 driver `d865778d131203d7c34db5438cac158cf6a6f0f302871515cd5321074bc9a271`、
  reference `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。
- `cuobjdump -res-usage` 记录 fused/plain 构建产物的 REG/STACK/smem，并用
  `floor(65536/(REG×256))` 夹出 CTA/SM；与 R041b 的 8 warps/SM 对照。

## 预登记假设与门禁

- H11（正确性，硬门禁）：堆叠配置上 fused 与 plain 逐位相等，且 packed
  参考与 R030 逐位一致。失败即停止本 run，保留原始日志，不调 atol/rtol、
  不删样本。
- H12（重叠，硬门禁）：有效轮 ≥3/5 时 fused/plain 中位时间比 ≤ 0.80。
  - 通过：确认 decode 可在 producer/consumer 重叠下被权重流掩盖，允许下一
    轮设计 C010 数据流的 grouped A 侧候选原型（需重新预登记完整 54 门禁）；
    本 run 仍不产生候选、不产生官方分数。
  - ≥1.0：producer/consumer 在 SM120 + CUTLASS 2.x 组件下也无法掩盖逐元素
    decode；永久停止 rb3 fused-dequant 的 GEMM 内联路线（register 与 WS
    两种结构），记录为架构性结论。
  - (0.80, 1.0)：部分重叠。本 run 只记录资源与带宽归因，不连续调参；下一
    轮最多做一次单因素重设计（例如 stage 数或 producer/consumer 配比），
    并重新预登记。
- 记录 fused/plain 的 TF/s、有效读带宽、packed 字节比是否兑现；单点绝对
  值不作为候选分数。
- 附加诊断（不单独构成门禁）：plain 的绝对时间与 R041b plain（0.8100 ms）
  相差若 >10%，说明 WS 结构本身有代价，必须在解释中扣除。

## 边界

仅单层 W1 聚合原型（G=32 堆叠，非真实路由/grouped 语义）；不含路由、W2、
SiLU、grouped 调度、native memcheck、完整 54、9 项 audit、独立构建或官方
六档。若 H12 未通过，本 run 不声称压缩路线可行，官方最佳仍为 C010 0.0967，
严格 >0.1440 与 >0.1500 均未达到。
