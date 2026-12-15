# C004 packed weights：执行前诊断与缓存契约

## 已有证据

- C001 生产与官方基线保持，`peak_fraction=0.0908` 未达到严格目标 >0.1440/强目标 0.1500。已有 C001 profile 显示 GEMM 是 T=1/512 的主要 GPU 时间。
- C002 权重 A 的数学布局经 RowMajor 修复后通过 T=1/512/1000 local nominal；C003 统一缩小 token tile 真实配对没有整体改善，不采用。
- C002 的 Nsight Compute 目标 kernel 第一次名称过滤未匹配，第二次实际 `ERR_NVGPUCTRPERM`。没有 counter 数据，也没有无授权修改驱动。因此本候选的权重访问假设是待 GPU 实验检验的假设，不能写成已经检测出 DRAM 浪费。

## 五向假设

| 方向 | 干预 | 需要的证据/竞争解释 |
| --- | --- | --- |
| 调度 | 保持 C002 的 128×128×32 TB、64×64×32 warp、4 stages 和 device-only group visitor。 | 不混同 C003 token tile 变化；若性能不变，可能主要受调度/host 或库 kernel 路径限制。 |
| 计算 | 完整 routed/shared gate-up/down 仍由 CUTLASS BF16 FP32 accumulator 执行。 | 必须同 reference/state_dict nominal 检查才计时，不能通过减少计算获得速度。 |
| 访存 | 原始 raw [E,M,K] 参数只在首次 forward/warmup 生成 raw [E,K,M] packed tensor。A 相应声明为 logical [M,K] ColumnMajor，lda=M；B/C layout 与其他 math 不变。 | 物理转置可能改善/恶化 CUTLASS load patterns；没有 counter 证明，必须看实际配对端到端时间与数值。 |
| 通信 | D2H counts、同步和 descriptor uploads 保持。 | 不能把结果归因于 metadata，因为它不变。 |
| 重叠 | packing 只在第一次 forward 构造并缓存，官方相等 10 warmup 覆盖；正式计时后无缺省异步工作逃逸。 | 后续权重变化必须失效，不能在计时阶段重新打包，也不能保留错误旧权重。 |

## 参数与缓存契约

- `state_dict` 中仍只有原 `[E,M,K]`/shared 参数，接口与权重形状不变；packed tensor 是不注册为参数的普通 Python tuple。
- `load_state_dict` 使用 `finally` 清空 packed tuple 和 key，即使严格加载失败也不会安全地复用旧 packed 权重。
- `_apply` 在 `.cuda()`/dtype/device 转换后清空缓存。
- 每次 forward 检查四个参数的对象身份和 `_version`，变化才重新打包；`torch.no_grad()` 创建 packed 副本。
- 正式数据应记录权重 cache 改动的 correctness，不仅测最好的一次。output 仍每次前向独立分配。
- 输入、router ids/weights、workspace key、SiLU/combine 顺序不修改。

## 局部计划与淘汰条件

- 新目录 `01_glm52_fused_moe_c004_packed`，CUDA 文件改为 `moe_packed.cu`，独立 `glm52_moe_c004_packed` 扩展。
- 首次启动因 baseline 路径笔误，在 candidate 加载前 `FileNotFoundError`，保存在 `paired-c002-c004/compare.log`；这不是候选编译/数值错误，不产生测量。实际 candidate 验证在 `paired-c002-c004-corrected/`。
- 真实 GPU6 UUID mask，baseline C002、candidate C004 共同加载同一个 GPU initialized diagnostic reference；先 T=1/512 nominal，之后 15 samples ×3 rounds、10 warmup、AB/BA、L2 flush/CUDA events。
- 沿用最晚时钟规则：同一 round 所有调用前后 SM/memory/event reason 完全相同才可算 speedup，观测括号不是锁频证明。
- 若为 correctness/compile/runtime 失败，或无有效配对信号，则不进入完整官方 suite。只有有意图正确的稳定改善，才增加 T=1000/较大 shape 局部筛选，再原样跑完整 correctness、独立 route/state audit 与官方 benchmark。局部 speedup 不是官方 peak_fraction。
