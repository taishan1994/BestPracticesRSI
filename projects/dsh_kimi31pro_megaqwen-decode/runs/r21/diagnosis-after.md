# R21 瓶颈诊断：原 CUDA 与原四档实测后

## 运行与协议

- 独立候选：`kernels/megaqwen_decode/candidates/r21`；module `rsi_mqa_r27_norm_higher_block_width_v1`。
- 只从 R19 复制；两个 1024 维 RMSNorm 的启动改为 `1,128`，每线程 8 维。NORM_W=4，每 warp slot 初始化；输入的 chunk 排列为 `t*4 + tile*512 + j`，t<128，j∈[0,3]，tile∈{0,1}。全局 W=8 仍用于矩阵/GQA 256 线程启动。
- `norm_kernel` 每线程 `t*8+j`；FP32 平方和归约及 `rsqrtf(sum/1024 + 1e-6)`，然后 BF16 gamma/F32输出。入口原 FP32 half mix -> BF16 round -> FP32 数学逐元素存在。全部四层真实 cache 与残差路径未修改。
- 原 `check.py`、原 `benchmark.py` 依次在同一容器同一锁运行；五个 trial 每 shape 取第三排序值。没有修改 `reference.py/check.py/shapes.py/problem.yaml/benchmark.py`，hash 全部与本地原始一致。

## 实际质量与四档结果

**原 checker PASS**（raw `check-benchmark.log:64`，含全部 seed/形状与长 C8192 检查不出现 FAIL）。

| ctx/decode | R19 tok/s | R21 tok/s | 相对变化 | R21 raw decode wall |
| ---:| ---:| ---:| ---:| ---:|
| 2048/64 | 4550.897 | 4592.208 | +0.907755% | 0.0139s |
| 8192/64 | 2331.764 | 2340.852 | +0.389748% | 0.0273s |
| 32768/32 | 1708.428 | 1699.505 | −0.522293% | 0.0188s |
| 131072/16 | 556.531 | 554.961 | −0.282105% | 0.0288s |

- 四档直接几何平均：**1784.41187386165 tok/s**；peak_fraction **0.035688237477233**。
- R19 原始行直接几何平均：`1782.242968706456`；差 **+2.168905155194 tok/s = +0.121695239%**。
- 原始官方显示 `peak_fraction: 0.0357`、`RESULT: OK`，最终 `FIN_RC=0`。这并非超过 `>4000 tok/s` 或 `>0.0800` 的证据，两个目标均未达成。
- 全运行 UTC `2026-12-12T06:45:01Z`–`2026-12-12T07:04:52Z`；主要等待是原始不计时 128k prefill 五 trial + warmup + clean。不删除这工作量。

## 瓶颈证据与五向分析

| 方向 | 观测与结果 | 结论/竞争解释 | 下一步（未授权执行） |
| --- | --- | --- | --- |
| 调度 | 两个 RMS 共8 launch/token；减少 warp 并未使净吞吐大幅上升 | launch/调度可能不是这一改动的独立控制瓶颈，GQA/GEMV仍是主要 compete | 分别可变 RMS kernel microbenchmark 才有局部因果证据 |
| 计算 | 两 RMS 均八维ILP且原数学 PASS；四档有正有负 | 一半 ILP 与更少 worker 的收益不抵寄存器/取指/归约代价，净效应接近持平 | 不以另一处 q/k norm 改动解释本轮，未获得明确正证据 |
| 访存 | RMS 仍读写完整数据；无新精度或复用 | 本轮 worker 数只改变调度分布，不减少整网权重/KV流量 | 原主要瓶颈仍需完整资源计数而定 |
| 通信 | 单卡无卡间通信 | 不适用 | 不适用 |
| 重叠 | 严格串行 stream 原样保留 | 没有引入多流证明 RMS 能与矩阵重叠；新 SM schedule 效果很小 | 不能把本实验当 overlap 优化 |

原始 R14 profile：两个 RMS 单独调用微秒与总 device 微秒列表，C128/C512/C1025 占比分别约 14.7505%、11.4380%、10.6512%。这是支持做局部假设的证据而非本轮收益率；R21 没有单独 profiler，不可声称其每 kernel 微秒如何变化。

## 运行环境与资源

- GPU5 物理 UUID：`GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`，容器名 `mqa-r21-rms-width-v1`。
- `$R/run-locks/megaqwen-gpu5-sole.lock` 覆盖 check + benchmark + telemetry 启停。before/after 的 GPU5 均无 compute PID；进行中核验 GPU5 owner `3793193` 为本容器的 `python -u benchmark.py`。
- 1000ms NVML 共1123样本（包含 prefill/idle/清理），SM **180–2430MHz**，power **35.08–405.71W**，平均 SM2408.251MHz / power315.363W。加载高峰 SM约2422MHz / power380W；空闲会降至180MHz，非锁频。
- 没有 root clock 或 power 修改、没有替代 GPU、没有读取其他模型 solutions/outputs/runs，也没有停止其他任务。GPU0–3 的 PID 按实际 nvidia-smi 记录保留，不解释为本轮过程。

## 晋升决策与瓶颈重定位

- **不晋级；目标未实现。** 原数学门通过、原始计分完成，但单个独立运行 net geomean 差仅约0.12%，且两长形状下降，不能证实稳定收益。
- R21 保留为自有可复核候选，R19仍是本轮的有效 parent。没有拿 R20 负数或任何其他目录输出改变基线。
- 纯 worker 映射不能给需要的2倍+总几何提升；关注点回到整个 decode 的实际内存/attention/矩阵路径及可证等价优化，而非把局部 RMS 加速宣称翻倍转译成服务吞吐。
- 若未来评估净效果，需要相同源码 hash 与隔离 GPU5 上独立 A/A 和至少三轮 A/B/B/A，分别记录动态频率范围。该后续未由本单候选任务执行，不给确定优化路线。

## 证据完整性

原始 `source-hashes.log` 的 solution 和 CUDA sha 与本地完全相同。`local-evidence-sha256.log` 为 archived 证据计算值；`result.json` 取自四行原始 tok_s 直接重算几何平均，不用官方四位小数 peak 反推得到高精度 benchmark。所有单体 source 与 raw logs 保留在 `runs/r21/`。
