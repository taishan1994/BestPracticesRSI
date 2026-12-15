# C003 更小 token tile：执行前诊断

## 输入证据与边界

- 当前生产与官方基线仍是 C001，官方六档 `peak_fraction=0.0908`，严格目标 >0.1440，强目标 0.1500，均未达到。
- C001 的 Nsight T=1/T=512 profile 证明两次 grouped GEMM 是主项；T=512 约 8.802 ms / 8.900 ms GPU activity 是 grouped GEMM。不能靠先优化 gather 或 SiLU 实现目标。
- C002 原始全 ColumnMajor A 权重布局错误，没有性能数据。以 A=RowMajor 修复后，T=1/512/1000 已各通过同一 reference/state_dict 的 nominal 数值检查；尚未完成 54 组合或独立 audit。
- C001/C002 的首个 T=1/512/1000、3-round/15-sample 对照按旧工具保存为 0 个 eligible round。旧工具把持续存在的 Reliability `0x400` 也视为不允许事件，比项目规定的“新降频事件”严格；此前 JSON 不回填。
- 新 `compare_moe.py` 要求一个 round 的所有调用前后 `(SM,memory,event_reason)` 状态都相同；持久同一状态允许进入诊断，但任何频率/事件变化仍拒绝。六项 CPU 测试覆盖持续事件、空事件、新事件和频率变化，新结果会保存新工具哈希。

## 因果分解

| 方向 | 现有证据 | 本候选的干预 | 需要反驳的竞争解释 |
| --- | --- | --- | --- |
| 调度 | C002 的 ColumnMajor C 触发 CUTLASS 内部转置，真实 token 是内部 M。128×128×32 TB 在 token<=64 时每组仍有较大 token padding。 | 将内部 TB_M 128→64，保持 N=4096/K 不变；保留 device-only visitor、filtered groups 和同 stream。 | 小 tile 可能生成更多 CTA、重复读取权重、增加调度开销，故不一定更快。 |
| 计算 | 真实全部 routed/shared expert pair 已执行 FP32 accumulation，BF16 tensor-op。 | 仅 tile/work decomposition 变化，不删除 pair、权重或 GEMM。 | 静态 padding 不是实测 Tensor Core 利用率；数值正确不证明硬件效率。 |
| 访存 | C001 profile 下 GEMM 主导；C002 已修正 activations/weight 的物理布局映射。 | Warp 64×64×32 和 stages 4→3，减少名义 mainloop buffering。 | 权重在小 M 情况下的实际 sector、DRAM/L2 reuse 尚未由 C002 NCU 测得；nominal buffer 不等于实际 occupancy。 |
| 通信 | C002 保留 counts D2H + sync 和 host descriptor 上传。 | 不改 host/device metadata 路径。 | device-only visitor 允许零 tile 不等于当前 host offsets/D2H 已消失；不能把该次要项和 tile 效果混在一起。 |
| 重叠 | metadata、gather、gate、SiLU、down、combine 依赖在同一 stream。 | 不增加旁路 stream、异步隐藏工作或不计分工作。 | tiny-shape 的噪声不能靠几次原始 ms 推断调度收益。 |

## 隔离配方

新候选目录 `01_glm52_fused_moe_c003`，与 C002 保持相同的 RowMajor A / ColumnMajor B/C、真实数学、wrapper 和 workspace wrapper 键。

```text
TB:    C002 <128,128,32>  ->  C003 <64,128,32>
Warp:  <64,64,32>                <64,64,32>
Inst:  <16,8,16>                 <16,8,16>
Stage: 4                         3
```

`moe_mma.cu` 的初始冻结 SHA-256 为 `c12a507a36055708054f6e0c9a860f6a59c5f692b467d8823260ab2f9deef1f8`；wrapper 为 `68a46dfad6c1218b4b89fd8b90964ab28514a6b667076857c69c00fbbcb2655f`。实际 compare JSON 再冻结运行时哈希，若源码变化另开运行。

## 局部验证和淘汰条件

1. GPU6 UUID mask，原 `reference.py`/`get_inputs()`；只有 baseline C002 和 candidate C003 都在相同 state_dict 的 nominal correctness 通过后才计时。
2. T=1/512/1000，seed 2026，10 warmup，15 samples，3 rounds，AB/BA，每调用 128 MiB L2 flush 和 CUDA event。
3. 使用了新 clock-fence 规则。持久 Reliability 状态会被明确记录，不把它隐藏成无 throttle；采样括号仍非锁频或连续遥测。
4. 编译/launch/数值失败立即停止；没有兼容 round 不声称配对改善。若有有效轮次，还需观察小 shape 与大 shape 是否出现明显 trade-off。
5. 局部候选即使有正向信号，也必须执行原完整 correctness、独立 audit 和原始六-shape benchmark 后才能作为生产候选。C003 局部 speedup 不能直接换算官方 peak_fraction。
