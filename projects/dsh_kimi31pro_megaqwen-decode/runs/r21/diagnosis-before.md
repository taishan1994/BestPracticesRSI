# R21 瓶颈诊断：修改前

## 运行与协议

- 项目：`projects/dsh_kimi31pro_megaqwen-decode`；候选：`r21`；直接父来源仅为 `candidates/r19`。镜像 `nvcr.io/nvidia/pytorch:26.03-py3`，`sm_120a`。
- 父 R19 原始完整原始检查 `PASS`，原始四档 `tok_s=[4550.897,2331.764,1708.428,556.531]`，直接几何平均 `1782.242969`（证据：`projects/dsh_kimi31pro_megaqwen-decode/runs/r19-actual-native-final/`）。
- 仅物理 GPU5 指定 UUID；锁 `$R/run-locks/megaqwen-gpu5-sole.lock`。其余 GPU 有无关负载，未接触。先验证目标卡 compute owner 为空，再起本轮容器。
- 原始五种 trial 四档，中位数；fresh prefill；decode-only scored wall。原始检查三个 seed、短形状和 seed 42 长上下文。
- 本诊断不推断候选端到端改善，candidate 结果尚未产生。

## 瓶颈证据与五向分析

主要请求关键路径：每层两个 1024 维 RMS 内核等串行 decode 链。R14 自有非矩阵 profile 的两个 RMS 内核合计明显耗时（绝对微秒与调用数因上下文变化），故选 worker 数与每线程 ILP 作局部实验。

| 方向 | 当前观测与证据路径 | 原因假设及竞争解释 | 是否位于关键路径 | 下一项区分实验 / 不适用原因 |
| --- | --- | --- | --- | --- |
| 调度 | R19 两 RMS launch 每 token 各四层共八次，均为单 block 256 thread | 八 warp 归约尾段加低并行工作可能增加固定开销；但归约 shuffle 也可能非主要项 | 是 | 原始四档实际吞吐；本轮不 profile |
| 计算 | 每 128 维 Q/K norm 在另一 256-thread 内核；本轮不涉及 | 1024 维 RMS 每线程工作偏少；平方和可适量 ILP | 是 | 两 1024-dim RMS 改为 128 thread、每线程八维 |
| 访存 | BF16 输入权重、FP32 中间小向量；覆盖全部 H=1024 | 减小线程不减少真实读写；coalescing 与缓存延迟竞争 | 是 | 同权重与真实 KV，端到端判定 |
| 通信 | 单 GPU，无卡间通信 | 不适用 | 否 | 不适用 |
| 重叠 | 全局 RMS barrier 本身需要归约，不能删除 | warp shuffle + 4-slot shared tree 保留归约，不能绕开完整 1024 sum | 是 | 原 checker 拒收线程／槽错误 |

MFU/MBU 与内核效率：本轮没有资源计数器，不填比值。R14 的 profiler 为已有瓶颈依据，不能将 profiler 绝对时间当作 R21 原生运行加速证据。

## 优化假设与局部验证

- 假设：所有 1024 维、FP32 求和、BF16 gamma 与 EPS 继续完整参与 RMS 数学计算；将两启动单独降为 128 thread、per-thread 8 dims，`red[4]` 可减少微内核开销／改善寄存器内 ILP。
- `input_norm_kernel` 保留四项 chunk `t*4+tile*512+j`，两个 tile；原 FP32 `0.5*previous + 0.5*noise` 一遍 BF16 舍入后归一化仍逐项使用。
- `norm_kernel` 改为 `t*8+j`。归约树命中 4 个有效 warp，按 `NORM_W` 读取；没有未初始化 slot。
- 预期：原 checker 通过、四档直接几何平均高于父候选。反驳条件：任何原检查 FAIL 或几何平均不高于 `1782.242969`，本轮不晋级；不以 in-run 宣称代替原始测量。
- 局部覆盖验证：`runs/r21/validate_mapping.py` 为两个 map 检查 `[0,1023]` exactly once，确认所有矩阵/GQA launch 未变，`W=8` 未扩散变更。实际 CUDA 数学只由原始 checker 验收。

## 端到端确认

待原始检查与 benchmark 完成。不提前选择 trial 最大值。

## 重新定位与下一步

待 `diagnosis-after.md` 关联本轮日志后填写。若候选收益不达预期，将如实保留为独立实验，不改父 R19 基线。
