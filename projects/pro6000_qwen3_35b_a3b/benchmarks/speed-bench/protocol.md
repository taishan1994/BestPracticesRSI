# Qwen4 官方测试口径的本机验证

- 配方：官方 RTX Pro 6000 单卡配置，FP8、TP=1、NVFP4 KV、FP8 indexer、MTP=3。
- 负载：NVIDIA SPEED-Bench v1.1 qualitative 完整 880 条，数据 revision fa4e669bee2a4393c56aa8ed05a7c667897f9590。使用 NVIDIA-NeMo/Gym 的 prepare.py（04108c253178cf348b2d939f6a8c5dc481626cfd）还原数据，保存版本和 SHA256。
- 并发：1、4。采样参数：temperature 1.0、top-p 0.95、top-k 20。自然结束，vLLM CLI 默认上限 4,096 token。使用官方 CLI 的 speed_bench 数据适配器。
- 目标节点：RTX PRO 6000 Server Edition，GPU 0。保存有效请求数、错误、输出长度、整机输出吞吐、每请求输出速度、TTFT/TPOT 与 MTP 接受统计。
- 公开文章使用 B300，未披露 prompt 抽样数量、随机种子、预热和输出上限。本地使用完整集、seed 0 和 CLI 默认值，注明这些选择以及指标计算方法。
- 数据准备任务 PID 1222427；测试任务 PID 1225349 等待数据校验和 GPU 锁。原合成 MTP2 筛选在 GPU 切换前撤下。合成 MTP3 矩阵由原任务跑完。

来源：vLLM Day-0 https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b#small-model-exposed-overhead
来源：vLLM Benchmark CLI https://docs.vllm.ai/en/stable/benchmarking/cli/#speed-bench-benchmark-with-speculative-decoding
来源：NVIDIA SPEED-Bench https://huggingface.co/datasets/nvidia/SPEED-Bench

## 数据准备下载范围

NVIDIA 脚本只读取固定版本 CodeContests 的 test 分区，通用下载器却下载 39 个 train 分片，合计 7,509,753,086 字节。已启动 test-only 还原任务，在隔离目录使用同 revision 中唯一的 test parquet（63,077,400 字节）读取原样记录。选题、提示词模板、占位符还原和 880 条 qualitative 输出仍由原 NVIDIA 脚本处理。该方式在 10:32 UTC 已读入 165 条 CodeContests test 记录，并推进 qualitative 还原到 37/880。正式压测等待完整文件、条目数与 SHA256。

## 访问受限的 HLE 来源

固定 qualitative 版本的 880 条中，494 条需要从原来源还原，其中 208 条来自 cais/hle。数据集元数据公开，但固定 HLE revision 021a3d71f516a7ac28ceb8d284969902edf1edeb 的 parquet 文件请求从目标机返回 HTTP 401 GatedRepo。目标账号需要先通过 Hugging Face 授权并在节点登录。在节点的实验目录中运行 bash configs/login-speedbench-hf.sh 可进行交互式登录，凭据保存在用户的 HF 缓存目录，项目文件不保存凭据。公开来源的预取继续进行。

2026-12-07 10:38 UTC 服务器接续任务 PID 1237294 已启动。它在用户通过登录脚本授权后验证固定 HLE 文件 HEAD 响应，复用公开数据缓存并恢复还原，通过全量校验后交给压测。登录凭据仅从用户的 HF token 文件只读挂载。此前公开数据准备和 LiveCodeBench 预取仍在运行。

The unauthenticated NVIDIA reconstruction reached HLE and stopped with DatasetNotFoundError identifying gated access. Metadata checks on all nine referenced Hugging Face datasets found HLE as the only gated repository. The 58 remaining placeholder rows attributed to raw.githubusercontent.com are outside that Hub metadata check. Public source cache job 1239151 reuses NVIDIA's resolvers for the other pending rows, without publishing a reduced benchmark. The authorized resume task 1237294 remains in place.

The public prefetch first reported an ImportError for the pinned MT-Bench-101 JSONL. The NVIDIA loader uses fsspec HTTP, which requires aiohttp. Added the package to the preparation environment and recorded the new dependency list. Replayed one MT-Bench-101 row with the original NVIDIA resolver and verified a two-turn raw record was produced. This corrects the dependency without adjusting the dataset.

## 本机 CLI 预检

2026-12-07 10:50 UTC：固定镜像的客户端缺少 pandas，已安装到独立 Python 3.14 client-deps 目录。正式脚本仅将该目录挂载给压测客户端。使用 /v1/chat/completions，由 Qwen4 服务端处理模型聊天模板。以原版 NVIDIA 脚本还原的一条 MT-Bench-101 题目做预检，官方采样和 SPEED-Bench 数据适配器均通过：1/1 完成、零错误、16 输出 token。该限长请求只证明测试链路可用。证据文件在目标机 runs/speedbench-cli-preflight-5Xbjx5/result-preflight.json。

公开来源预取已完成，修复 HTTP 依赖后，58 条 GitHub 原始源题目均通过还原检查。自动续跑仍等待访问受限的 HLE 来源。

2026-12-07 10:57 UTC 授权后，对固定 HLE parquet 的 HEAD 验证返回 HTTP 302，已通过访问控制。10:58 UTC，后台任务确认权限并启动授权还原容器。完整文件和正式性能结果均未生成。

11:03 UTC 使用授权 HTTP 下载了固定 HLE parquet。文件实际大小为 274,276,147 字节，SHA256 和 Hugging Face 固定 revision 的 Git LFS 指针一致。Tree API 对受限文件的 LFS OID 显示为星号掩码，本次通过登录后的 raw Git LFS pointer 与 resolve 响应头交叉核验。已启动本地副本还原任务 1262922。它仅替换 NVIDIA 原脚本的 cais/hle test 源读取位置，其他还原逻辑与题目均沿用上游。

11:08 UTC：本地 HLE 副本还原成功。完整 qualitative 文件通过 880 个唯一题号、11 类各 80 条、无未解决占位符、SHA256 校验。GPU 0 的正式 C1 样本已启动，vLLM 日志确认使用 880 条。运行 ID 为 speedbench-mtp3-20261207T110804Z-BHN2fJ，接续 PID 1262922。C4 将在 C1 后顺序执行。

## 优化候选的同口径筛选

benchmarks/speed-bench/compare.py 核对同一题集 SHA256、镜像、GPU 0、除 MTP 深度外的服务命令，以及两档负载的采样参数、有效输入长度和成功请求数。自然结束的输出长度保留为观测量。比较报告同时列出两个配置的总输出 token、整卡吞吐和每请求速度。任何筛选观察仍需单独复测。使用基线的实际客户端日志及 880 条构造结果，验证了同条件输入可比较，并能拒绝 top-k 变更。

### MTP2 筛选已排队

11:14 UTC，MTP2 筛选进程 1272934 在等待同一 GPU 锁。它要求官方 MTP3 的 C1/C4 两档均完成且有效，并且至少一档第三个草稿位置的接受率低于 15%。这一阈值用于决定是否开展筛选。候选复用同一权重、镜像、题集、采样与请求口径，只改草稿深度。测试完成后写入比较结果并恢复原 MTP3 容器。筛选任务尚未接手 GPU。

11:44:23 UTC 检查点：C1 客户端记录 234/880，已运行约 35 分钟。两个后台任务仍在运行，服务累计 abort 与 error 计数均为 0。当前尚无 C1/C4 的完整结果。

12:19:47 UTC 半程检查点：C1 已完成 442/880，请求错误和中止计数均为 0。累计正式运行时间约 71 分钟。C4 与 MTP2 筛选仍待上一阶段完成。

## 优化对照改用固定 100 题

2026-12-07 14:17 UTC，按用户要求撤下等待 GPU 的全量 MTP2 筛选。正式 MTP3 全量基准继续完成。优化对照作为独立运行，MTP3 和 MTP2 在 C1 与 C4 各执行同一份 100 题；四个测试单元共执行 400 次计时请求。

`select-screen100.py` 先核验原始 880 题的 SHA256，再按题号的固定哈希排序。从 11 类各选 9 题，并从各类的下一题中选择哈希最小的一题。选中题目保留原始顺序。重复生成的题集与清单逐字节相同。样本统计和摘要保存在 `reports/speedbench/screen100-selection.json`，题目正文留在服务器。

对照从重启原 MTP3 容器开始，两套配置均通过 API 就绪检查和相同冒烟用例后再测 C1、C4。两套配置保持镜像、权重、GPU、采样、输出上限和请求顺序一致。全量 MTP3 结果仅用于验证原基准和筛选假设。100 题结果报告两套配置的实际输出长度、请求级速度、整卡吞吐和延迟，并作为本轮优化筛选观测。

14:19 UTC，100 题对照进程 1390558 接续等待 GPU 0 的锁。证据目录为 `runs/speedbench-mtp2-pair100-20261207T141933Z-C8JZf4`。
