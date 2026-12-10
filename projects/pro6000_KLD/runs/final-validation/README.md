# Kimi-Linear Decode 最终复测

RTX PRO 6000 Blackwell Server Edition GPU 0 上，两个冻结候选各与优化版 PyTorch baseline 独立配对 5 次。按每轮倍率的算术平均，R184 得分最高。

## 每轮配对加速比

| 轮次 | R184 | R223 |
| --- | ---: | ---: |
| 1 | [28.5354×](../r239/benchmark.log) | [28.6350×](../r240/benchmark.log) |
| 2 | [34.1696×](../r242/benchmark.log) | [27.0125×](../r241/benchmark.log) |
| 3 | [34.6427×](../r243/benchmark.log) | [35.0977×](../r244/benchmark.log) |
| 4 | [33.5772×](../r246/benchmark.log) | [26.8506×](../r245/benchmark.log) |
| 5 | [33.5524×](../r247/benchmark.log) | [27.2463×](../r248/benchmark.log) |
| **平均** | 32.8955× | 28.9684× |
| **样本标准差** | 2.4790× | 3.4984× |

## 五轮平均绝对延迟

| 实现 | 2k (ms/步) | 8k (ms/步) | 16k (ms/步) |
| --- | ---: | ---: | ---: |
| R184 | 0.316 | 0.375 | 0.400 |
| R184 同轮 PyTorch baseline | 11.924 | 11.901 | 11.930 |
| R223 | 0.316 | 0.374 | 0.398 |
| R223 同轮 PyTorch baseline | 10.438 | 10.427 | 10.473 |

R184 五轮平均配对倍率领先，主要因为它所配对的 PyTorch baseline 平均较慢。两版的绝对延迟接近，R223 的 16k 均值仅低约 0.65%。

## GPU 频率核对

驱动报告 GPU 0 最高 SM 频率为 2430 MHz。R246–R248 期间，30 个 GPU 利用率至少 20% 的采样点均为 2415–2422 MHz，显存频率均为 12481 MHz，采样未观察到功耗或温度节流。该采样范围内的频率波动较小，缺乏证据支持它是倍率波动的主因。空闲后尝试将 GPU 0 锁到 2430 MHz，驱动拒绝当前用户更改频率，锁频对照未运行。 [频率采样](final-clock-telemetry.csv) · [采样汇总](clock-observations.json) · [锁频命令输出](stock-clock-attempt.txt)

随后仅使用进程环境变量做复核。`CUDA_AUTO_BOOST` 的默认值、`0` 和 `1` 各跑两次短负载，三组 SM 频率范围均为 2332–2355 MHz。R250 用 `CUDA_VISIBLE_DEVICES` 限定同一张空闲卡，两侧继续执行计时窗前 512 MiB 扫描。R184 对 PyTorch baseline 为 34.3424×，正确性通过。时钟样本与计时窗对齐，候选为 2340–2355 MHz，baseline 为 2302–2355 MHz。8k 的两次 baseline 试次分别用时 399.88 和 196.18 ms，对应 SM 样本中位数为 2340 和 2332 MHz。较慢试次的 SM 频率还略高，频率差无法解释这次约两倍的耗时差。该轮为实测频率对照，五轮汇总仍使用上表原始的五个配对。 [R250 日志](../r250/benchmark.log) · [频率与计时窗口汇总](process-clock-summary.json) · [NVIDIA CUDA 环境变量](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)

## 计时与正确性

- 交替执行 R184 与 R223 的先后顺序。每次配对都使用新容器，候选与 baseline 在独立 Python 进程中运行，使用同一版 fixture、GPU UUID、镜像与线程配置。候选二进制以只读方式挂载，运行时核对 SHA-256。
- 每个计时试次前，两侧都读写 512 MiB 的独立设备缓冲区并同步。GPU 报告 L2 为 128 MiB。扫描不计入耗时；计时仍包含原评分器的状态初始化与连续解码，保留步间正常的状态和缓存复用。
- 上下文为 2,048 / 8,192 / 16,384 token，依次解码 32 / 16 / 16 步。每档保留 3 次计时中的最快值。每轮计算三档加速比的几何平均，表中最终倍率取 5 轮的算术平均。绝对时间从评分器 0.001 ms 精度的打印值汇总。
- 两版独立的 check.py 均通过。10 轮评分均通过包括 16k 在内的正常与 attention-sensitive 初始状态正确性检查。两个计时二进制都核验了 64 个解码步，每步一次 CUDA kernel 启动。 [R184 检查](../r239/check.log) · [R223 检查](../r240/check.log) · [R184 Nsight](../r249/launch-audit.json) · [R223 Nsight](../r222/launch-audit.json)

## 原版单轮最高分

R184 的原版评分是 36.9546×，当轮 PyTorch baseline 为 14.014 / 12.742 / 12.681 ms/步，候选为 0.308 / 0.369 / 0.394 ms/步。最终复测首轮的 baseline 为 10.128 / 10.152 / 10.117 ms/步，候选为 0.310 / 0.368 / 0.392 ms/步。两轮候选延迟接近，倍率主要随同轮 baseline 变化。在相同 L2 扫描协议下也观察到 baseline 波动，因此未能从数据归因原版与复测差异各由哪些因素造成。官方同榜环境复测仍待完成。 [R184 原版评分](../r184/benchmark.log)

[原始索引与汇总数据](summary.json) · [运行脚本](run_final.sh) · [计时副本生成](prepare_cache_control.py) · [汇总脚本](summarize.py)
