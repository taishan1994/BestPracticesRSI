# R037：W1 3-bit bit-plane packed 的 native 逐位与流式探针

## 背景与范围

R036 已确认 `w1_rb3_w2_high`（W1 INT8 + 3-bit 残差，W2 INT8-only，shared 精确 BF16）在完整官方 54 组合数值模拟中 54/54 通过：总字节 8,304,721,920 B = 1.284047 B/weight，`bad_official=0`、`bad_ref=0`，large_hidden 最差官方余量 -0.082861。该表示是当前最低可行字节点。

本探针只回答两个 native 问题，不回答 GEMM：

1. R030 的 3-bit 残差能否按 bit-plane 打包后，由 CUDA 反量化逐位复现 `dequantize_int8_int4_blocks_to_bf16(..., residual_bits=3)` 的 BF16 结果；
2. W1 3-bit packed 与 W2 INT8-only 的读取/反量化能否接近 R031 在 4-bit packed 上实测的 1493.6 GB/s 流式带宽，且残差位数从 4 降到 3 不引入新的 ALU 瓶颈。

## 探针的显式假设

**H1（W1 packed 读取带宽）**：整卡规模（128 experts × 4096×4096，约 3.0 GiB packed 数据，超过 L2）按 128×128×128 tile 读取 `hi` INT8、`[K/128,M,48]` bit-plane 残差和 `[K/128,M]` FP32 scale 时，有效读取带宽 ≥1350 GB/s。低于该值说明 3-bit bit-plane 布局本身损失流式效率。

**H2（反量化 ALU 重叠）**：同一 tile 结构下，完整 3-bit 反量化（三 plane 读、逐位拼码、3-bit 二补码符号扩展、FP32 `hi*s + lo*(s/6)`、BF16 舍入）相对只读同一批字节的耗时增加 ≤1.30 倍。若超过 1.30 倍，说明 3-bit unpack 的 ALU/SMEM 路径吞掉字节收益。

**H3（混合字节流）**：W1 3-bit 反量化与 W2 INT8-only 反量化连续执行时，按两者实际字节加权的有效带宽 ≥1350 GB/s。该值只用于诊断，不包含 GEMM、路由、激活、输出写或 T=1 的 9-expert 工作集。

**H4（数值逐位一致）**：CUDA 反量化必须与 R030 `residual_bits=3` 输出 `torch.equal` 逐位相等；同时 packed 参考路径与 R030 直接路径逐位相等。覆盖 `-3..3` 全码值、符号扩展、零 block（`s=1`）、随机 block 和真实 `w1_routed[0]`。必须显式使用 `__fdiv_rn(s,6.0f)` 与 `__fadd_rn(__fmul_rn(hi,s), __fmul_rn(lo,rs))`，并编译 `--fmad=false`。

任一假设失败即停止该 3-bit packed 表示，不进入 fused dequant GEMM，不建 C011，不产生官方分数或 trajectory 点。

## packed 布局

对每个最后 K 维 128 元素 block、每个输出行 m：

- `hi [K,M]`：signed INT8 高位，M 连续。
- `scale [K/128,M]`：FP32，`s=amax/127`；零 block 用 `s=1`。
- 残差 `q_lo ∈ [-3,3]`，按 3-bit 二补码 `c=q_lo & 7` 存为三个 16-byte bit plane，共 48 B：
  - plane 0 的第 j 位是 k=8*byte+j 的 bit0；
  - plane 1、plane 2 同理存 bit1、bit2；
  - 解码 `code = b0 | b1<<1 | b2<<2`，`code>=4 ? code-8 : code`。
- 反量化：`rs=s/6`，`w'=hi*s + lo*rs`，round 到 BF16。
- 字节：W1 `1 + 3/8 + 4/128 = 1.40625 B/weight`；W2 high `1 + 4/128 = 1.03125`；shared BF16 精确。整模型 8,304,721,920 B。

## 门禁与设备

- 纯 CPU 测试先行：pack/unpack 往返、bit-plane 分离、码值范围拒绝、scale 布局、与 R030 `residual_bits=3` 反量化逐位一致。
- 仅物理 GPU6，UUID 必须为 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，只允许一个可见设备。
- 128 MiB L2 flush、CUDA events、5 warmup + 15 measured、median；AB/BA 交错五轮；每轮前后 `(SM clock, memory clock)` 完全一致才计入，不匹配轮次保留但排除。
- 冻结 R030 SHA `a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`、R036 suite SHA `6d1777cd3f168bd487fcb2a7958855322e1ca28aa3be950a9abe1e854088aa38`、reference SHA `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。
- 输出拒绝覆盖；不 native memcheck、不完整 54、不 9 项 audit、不官方六 shape，就不能声称候选或分数。

## 通过后的边界

只有 H1–H4 全部通过，才进入单 expert fused dequant + BF16 MMA 原型：prove SMEM 中转、gate/up 交织、per-128 scale、路由计数与 workspace/lifetime，再测实际 TF/s。1.284047 的纯 roofline 上限（T8192 取 413.246 TF/s 时 0.826）约 0.16754，要达到 0.1440 需要约 86% 效率；若 native 原型无法接近该效率，停止，不产生候选。

当前完整官方最佳仍为 C010 的 0.0967；严格大于 0.1440 与强目标 0.1500 均未达到。
