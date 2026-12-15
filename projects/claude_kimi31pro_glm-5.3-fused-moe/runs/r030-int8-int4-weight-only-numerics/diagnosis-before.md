# R030：权重 signed INT8 + signed INT4 残差、激活 BF16 的独立数值预检

## 为什么不是继续 8-bit

R029 已证明：每 128 K 元素一个 FP32 scale、仅权重 signed INT8、激活 BF16 时，T=17 九 case 中三个 large_hidden 仍失败（max_abs 3.5/4.0/4.125，atol=1.5），bad_elements 405/418/413。权重 round-trip 最大误差约 4.87e-4 至 5.34e-4。8-bit 的步长上限由每 block 的 amax/127 决定，换更细 block 只能小幅降低 amax，无法补上约 2.3 倍的差距；因此需要提高有效位数，而不是继续调 block。

另一个独立约束来自 roofline 估算：官方分母为 500 dense BF16 TF/s，而本机验收实测 BF16 GEMM 约 413 TFLOP/s，即纯 BF16 在计算受限档的理论上限约 0.826。以 500 分母、2 字节权重、约 1.8 TB/s 有效带宽和 7.17 ms 权重读时间估算，纯 BF16 六档几何平均的上限约 0.139，本身已低于严格目标 0.1440。这不是实测结论，但说明必须降低权重字节，才能谈 0.1440/0.1500。1.5 字节/权重的同类估算上限约 0.20。

## 本任务的显式假设

把每个最后 K 维 128 元素 block 编码为：

- 一个 FP32 scale `s = amax/127`；
- signed INT8 高位 `q_hi = clamp(round(w/s), -127, 127)`；
- 残差 `r = w - q_hi*s`；
- signed INT4 残差 `q_lo = clamp(round(r / (s/14)), -7, 7)`；
- 反量化 `w' = q_hi*s + q_lo*(s/14)`，再 round 到 BF16。

残差步长为 `s/14`，重建最大误差上限约为 `s/28`，相较仅 INT8 的 `s/2` 细约 14 倍。逻辑存储为 8+4=12 bit/权重，加每 128 元素 4 字节 FP32 scale，约 1.53125 字节/权重；本预检不实现 INT4 packing，也未获得任何带宽或速度。

激活保持原始 BF16，不量化。模拟仍用 BF16 可精确表示的 operand 的 FP32 乘积与 FP32 累加，代表 BF16 tensor-core 的输入/累加语义（reduction 顺序未在硬件执行）。reference 路由、top-k 权重、shared expert、gate/up 切分、gate/up 分别 BF16 round-trip、FP32 `SiLU*up`、hidden BF16 round-trip、最终 BF16 输出保持与 R026/R028/R029 相同。

可反驳假设：若 R029 的 large_hidden 失败来自权重 INT8 的量化误差，则把有效位数提高到约 12 bit 后，T=17、seeds 42/123/456 与 nominal/small_hidden/large_hidden 九组合应全部满足原容差。若仍失败，则停止这一具体编码，不通过调容差、删 seed 或筛选 case 绕过。

## 父代与冻结

本任务新建独立脚本，不修改 R026/R028/R029 的脚本与记录。三个父脚本保持冻结 SHA：

- `fp8_numerics.py`：`0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914`
- `int8_numerics.py`：`019d35e788869021feaa413fcee49623be9a8beba362623817976305865323b4`
- `int8_weight_only_numerics.py`：`9368b206653bcc2ddaa170182ed39239f4badc6a0a0df49a54a0ebfc9003be20`

## 硬门禁

- 先通过纯 CPU 测试：INT8/INT4 编码与 FP32 scale 类型、BF16 反量化数学与输入不变性、残差范围、激活路径不调用量化、真实 stress/tolerance 九次迭代的 mock main fixture、部分或错序 seed 拒绝。
- 使用物理 GPU6 UUID `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，同一串行队列。GPU 数值作业固定 tokens=17 和 seeds=[42,123,456]，真实 case 解析必须精确为 nominal/small_hidden/large_hidden；执行后必须恰有九条 case records。
- 原 atol/rtol 不变。任一 case 失败即停止这一具体 INT8+INT4 编码，不启动 native 探针，不创建 C011，不改容差，不筛 case，不将有限输出当成正确性通过。
- 不运行记时对照，不宣称 BF16 tensor core 吞吐、权重带宽或任何加速。没有完整 54 组合、独立 9 项 audit、native memcheck 与官方六 shape benchmark 时，不允许产生候选官方分数或 trajectory 点。
- 不读取其他模型 kernel/solution/trace/transcript，不提权、不锁频、不 commit/push、不向外部服务发布项目数据。

## 若预检通过后的未决技术问题

通过只说明该编码在九 case 上数值可行，不说明可高效实现。native 路线需要在每次 forward 从 packed INT8+INT4 与 per-128 FP32 scale 反量化到 BF16 后再进入 SM80 BF16 MMA；必须证明 nibble 解包、scale 放置、routed/shared/零组 metadata、W1 gate/up 交织布局、每 expert route count、反量化与 MMA 流水线同步、workspace/lifetime 与 memcheck。若反量化 ALU 或额外 SMEM 往返吞掉权重带宽收益，必须停止，而不是把理论字节数当作已获速度。当前完整官方最佳仍为 C010 的 0.0967，未严格超过 0.1440 或 0.1500。
