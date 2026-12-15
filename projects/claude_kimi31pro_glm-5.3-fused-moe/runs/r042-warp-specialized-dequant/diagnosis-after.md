# R042 结论：producer/consumer 实现已修正，但 rb3 decode 仍无法被权重流掩盖

## 摘要与门禁

原 `gemm-probe-v11.json` 的 fused/plain 均出现 NaN，不能回答性能假设。修正
SM120 的 multiplicand fragment 转换路径，并去掉 producer 的额外逐元素临时
fragment 拷贝后，`gemm-probe-v12.json` 在预登记的 G=32、tokens=128、
M_total=131072、K=4096 配置下得到：

- **H11 通过**：`exact_fused_plain=True`，`max_abs_diff=0`；输出均为有限值；
  `packed_reference_equal_r030=True`。本配置中 fused 与 plain 还分别与该次
  torch BF16 matmul 逐位相等；fused 与 FP32 参考最大绝对差为
  `4.6890974044799805e-4`。这不是完整 native 54 正确性套件。
- **H12 失败**：三轮有效 clock 配对的 `fused_ms=2.6398720741271973`，
  `plain_ms=0.8273919820785522`，比值 **3.1905942181061273**，远高于
  预登记的 `≤0.80`，且 `≥1.0`。
- `passed=False`。按预登记关闭 rb3 fused-dequant 的 GEMM 内联路线；不再为本
  方向调整 stage 数、tile 或 producer/consumer 配比。这个结论针对已测的
  rb3 逐元素 decode + CUTLASS 2.x 组件事先声明的架构范围，不外推为所有硬件
  支持的数据类型或所有独立预处理路径都不可行。
- 没有候选、官方六-shape 结果或新增 `peak_fraction` 轨迹点。官方最佳仍为
  C010 `0.0967`，尚未严格超过 `0.1440`。

## 原始 v11 错误到 v12 的修正

- consumer 按 stock `MmaMultistage` 的已加载 fragment → transformed fragment
  数据流，为 A/B 增加 `WarpMma::TransformedFragmentA/B` 和
  `warp_mma.transform(...)`，而不是直接把加载 fragment 交给 SM120 `MmaTensorOp`。
- producer 直接把完整 global-iterator fragment 传给 `SmemIteratorA/B::store()`，
  去除先逐元素复制到另一个临时 fragment 的不必要步骤；保留 fragment 元素数
  `static_assert`。
- 中间小诊断 `build-int8_rb3_ws_gemm_probe-fragment_copy_v1/report.json` 的
  128×128×128 plain 控制为 finite，最大绝对值 `0.047119140625`，与 torch
  最大差 `1.52587890625e-5`，仅在明确标注的 `atol=5e-5,rtol=0` 下通过；
  它并非 bitwise 正确性，也不替代 H11。早先 `plain-fixed-v1.json` 的全零输出
  和 v11 NaN 均原样保留，不能作为性能数据。
- `fragment-copy-v1` 的一次构建在 pybind C++ 标识符处因连字符失败，未运行；
  换用合法 tag 后才完成上述小诊断。命令名拼写错误及编译失败均不是 GPU 实验。

## 性能证据与频率

`gemm-probe-v12.json` 保留全部五轮及每轮 min/median/max；每样本前 flush
128 MiB L2，5 warmup + 15 samples、CUDA event、AB/BA。全体开始稳定后为
`(SM,mem)=(2272,12481) MHz`。R0 由 `(2272,12481)` 变为 `(2317,12481)`，R2
由 `(2317,12481)` 变为 `(2272,12481)`，因此排除；R1/R3/R4 前后相同，达到
预登记的至少 3/5 有效轮。有效绝对 SM clock 为 2317 MHz（一轮）与 2272 MHz
（两轮），NVML 时钟锁定权限不可用，没有宣称锁频。

| 有效轮汇总 | fused | plain BF16 |
| --- | ---: | ---: |
| 中位延迟（ms） | 2.639872 | 0.827392 |
| 有效 BF16 张量核 FLOP/s | 52.063 TF/s | 166.111 TF/s |
| 权重操作数字节（派生，非实测计数器） | 754,974,720 B | 1,073,741,824 B |
| 按上述逻辑字节/延迟推导的带宽 | 0.286 TB/s | 1.298 TB/s |

packed 操作数含 INT8 high、三个 bit plane 的 residual 与每 128-K block 的
FP32 scale，为 `1.40625 B/weight`，是 BF16 权重的 `0.703125`。这个逻辑字节
比没有兑现成时间收益。这里不声称测得了 DRAM 带宽；未采集 DRAM 硬件计数器。

R042 plain 相对 R041b 的 `0.809984 ms` 慢约 2.15%，低于预登记 10% 的警示线，
但这是两个分别测量的时钟窗口，不能用这条差异替代严格的跨-run 同频结论。
本 run 的 fused/plain 门限完全由各自有效配对轮决定。

## 五向瓶颈分析

- **调度**：1024 CTA、每 CTA 256 线程；每 expert 权重只解码一次、只有
  一个 N-tile 的条件成立。fused/plain 共用 consumer、barrier 和 epilogue，
  因而该配对确实隔离了 A 侧 iterator/decode 代价；未测量每阶段等待时间，
  不进一步把 slowdown 精确归因到某个 named barrier。
- **计算**：fused 为 52.063 TF/s，plain 为 166.111 TF/s，官方 500 dense BF16
  TF/s 分母只用于官方分数、这里不套用 `peak_fraction`。H12 反驳了“独立
  producer warp 能把当前逐元素 decode 的代价藏到权重流之下”的假设。
- **访存**：packed 权重为 BF16 的 0.703125 倍；由逻辑权重字节推导的 fused
  有效带宽只有 0.286 TB/s，说明时间没有被更小的权重流决定；不能据此断言
  DRAM 上限或精确 cache 行为。R037 的独立流式读取下限不是本 GEMM 的保证。
- **通信**：单卡单算子，没有卡间通信；CTA 内 8 个 named barrier 已按预登记
  使用，但未对 barrier wait cycles 单独 profile。
- **重叠**：独立 producer/consumer 和 4-stage smem 并没有使当前 fused decode
  比 plain 更快，实测为 3.19×。plain 控制正确，不能把失败写成未定义输出下的
  计时。既没有 dynamic instruction counts，也没有 per-warp issue/等待计数器，
  因此结论只到“该重叠实现未兑现”，不伪造某个 ALU 指令是单一根因。

## 静态资源与实际占用边界

对计时 build 的 `build-v12/int8_rb3_ws_gemm_probe.cuda.o` 执行
`/usr/local/cuda-13.2/bin/cuobjdump -res-usage`，原文见
`resource-usage-v12.txt`。fused 与 plain 两个实例均为：

| REG/thread | STACK | LOCAL | 静态 SHARED | 动态 SHARED（启动） |
| ---: | ---: | ---: | ---: | ---: |
| 220 | 0 | 0 | 1024 B | 65536 B |

按 `floor(65536/(220×256))=1`，寄存器预算给出 1 CTA/SM；65536 B 动态 smem
也限制为 1 CTA/SM（不计额外 runtime 保留）。8 warps/CTA → 最多 8 warps/SM。
这只为资源上限，不是独立 occupancy API 或实际驻留证据。STACK/LOCAL 为零，
没有静态 local spill 迹象；不能由此推断动态 cache stalls。

计时 .so SHA-256 为
`6c7a830dd0709134b326f162da2c06f8cfabe1efc13f758e8ca15abbd4b211ad`；
对应 .o 为 `36c88b2a6c8d72b805664b8c439bf280a1be81af265e706f04f3ba7b9b73fc40`。
driver/CUDA source SHA-256 与冻结数值件 SHA-256 保存在 `gemm-probe-v12.json`。

## 决策、范围与下一步

H11 证明新 WS 数据路径在这个堆叠配置上正确；H12 以 3/5 有效轮明确反驳性能
假设。因此停止此方向，不进入 grouped A 侧候选、路由/W2/SiLU、完整54、
9 audit 或官方六档。本 run 不能为任何 compressed native 候选背书。

下一轮必须换问题或技术路线，不能再按本 run 的 tile/stage/warp 配方微调来绕过
预登记。可选研究范围应基于独立 roofline/硬件支持和端到端门禁重新预登记，
例如无需逐元素拼码的硬件支持类型/块缩放矩阵乘，或不把 decode 内联到 GEMM
的有效数据复用结构；这些仅是待研究选项，不是已验证收益。
