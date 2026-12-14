# R2/R3：从布局错误转为数值闭环（2026-12-11）

## 工具与原始证据

- 如果两次运行使用的同一份 state 已生成，开发用 `measurement/prepare_reference.py`
  保存 `reference_dev_9981.pt`（约 13GB），避免每个候选构造一次 CPU reference。
  它不是正式评分，发布仍走原版 `check.py` / `benchmark.py`。
- `measurement/abi_r3.py`：FP32 auxiliary-kernel ABI 最后打印 `R3 FP32 ABI SMOKE PASS`。
- `measurement/quick_diff.py` / `measurement/cached_diff.py`：完整 forward 在 T=1 分别出现
  `bad=2744`、`bad=2748`，最大绝对误差约 1.152。
- `measurement/per_component.py`：逐 expert 与 shared 公式接近 reference；实际 block pack +
  scatter 在简化单块测试中 `actual packed route diff 0.015625 bad 0`，但与完整 forward 不一致。
- `measurement/full_forward_debug.py`：同进程同种子下 `manual vs ref max=0.015625`，
  `manual vs actual max=1.15234375`。这说明 reference 数学公式明确，R3 完整 forward 仍错，
  不能简单归因成 FP32 accumulate 缺失或 BF16 hidden。
- `measurement/route_probe.py`：补齐实际 active/owners/starts 映射的逐 stage 对账，结果待下一轮
  收尾。它不是正式 check。

## 已证伪的假设

- **“转 FP32 就能修复”被否定**：R3 在两层 expert GEMM、SwiGLU hidden、scatter/merge 全程
  保留 FP32，完整 T=1 仍出现同量级偏差。
- **“gate/up 颠倒”未被支持**：独立静态审阅和逐 expert reference 公式一致；权重方向也一致。
- **“只要 CUDA kernel 能跑就可计时”被拒绝**：已经出现可导致指数级误导的早期计时数据；
  只有在所有形状上的数值和语言门禁成立后才能进入形态计分。

## 下一轮决定

比较实际 `gu[i,0]` 与 `x @ w1[active[i]]`，以及 scatter 累积和显式按 raw expert 的 weighted sum。
若简化 pack 与实际 `Model.forward` 在同一输入上仍有不同，优先找 **测试模型/源码更新、column
strides、active table 或 API 调用权重索引**等外部实际差异，而不是单纯增加精度。没有完整
`check.py PASS` 前，任何 T=1 speed-up 或单 shape TFLOPS 都不能发布。
