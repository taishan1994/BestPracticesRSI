# FA4 PR #3109 WeaveProfiler 验收归档

2026-12-10 结项。冻结原版为 Dao-AILab/flash-attention 提交 `064643897f27c3d7b2058743d9e4dbdbf0d66325`，候选为已完成全量验证的 R15。历史记录中的 PR3901 指同一提交。本次同频复测通过数值验收，**两阶段等权加速 1.1221×，低于 1.20× 性能目标**。测试完成后时钟设置已恢复，GPU 1 已释放。

| 阶段 | 场景数 | 输出和 LSE 通过 | 逐点加速比几何平均 | 提升 |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 165 | 165 | 1.0406× | 4.06% |
| Decode | 120 | 120 | 1.2100× | 21.00% |
| 两阶段等权 | 285 | 285 | **1.1221×** | **12.21%** |

每个场景分别取原版和候选各 5 次计时的算术平均，再以原版均值除以候选均值。阶段指标按场景取几何平均，总体等权合并两个阶段。两份源码分别在独立 Python 进程加载，每场景由同一随机种子构造输入。先预热 5 次，随后交替计时，每次在 CUDA Event 窗口之外冲刷 256 MiB L2 缓冲区。用容差比较全部输出和 LSE。

测试采用物理 GPU 1 的 NVIDIA RTX PRO 6000 Blackwell Server Edition。请求核心锁频 2430 MHz，每份被接纳的计时样本前后均读到 **2422 MHz SM、12481 MHz 显存**。频率不符的 30 次尝试已排除。最初以同一锁频设置完成 70 点，下探至 2415 MHz 时续跑余下 215 点。采用相同频率与校验规则合并，没有遗漏或重复场景。

## 已验证的代表性收益

- Prefill 的有效改动包括 D96 折叠搬运 warp、D256 滑窗 64×32 分块，以及短 Prefill 首块 K 预取。本次 D96 MHA 2K 滑窗从 **386.67 µs 降到 295.40 µs**，为 Prefill 中最高加速比 **1.31×**。
- Decode 的收益主要来自按实际长度调度的动态分片、小头维固定块分片、连续 KV 原生转置，以及短场景 N8 分派。本次 D256 B128 分页 KV 单长尾从 **636.99 µs 降到 117.15 µs**，为 Decode 中最高加速比 **5.44×**。
- R16 只完成 Prefill 首轮与候选各 165 点和末轮基线 46 点，未开始 Decode。R16 以及排队候选均已停止，未计入本次全量结果。Dashboard 的 R15 历史点沿用原 A1/B/A2 计时口径，同频复测使用本归档的独立口径。

## 验证与复现

- [逐场景 CSV](attention-compare-r15-2422mhz.csv) 包含原始计时、算术平均、速比、核心和显存频率以及数值误差。
- [验收摘要](acceptance.json) 由 [验收核验脚本](verify_acceptance.py) 从 CSV 计算。脚本校验全部场景 ID、每臂 5 次样本、频率、均值和数值通过情况。
- [R15 源码补丁](r15-vs-pr3109.patch.gz) 以 gzip 保留源码原始行结尾。对冻结基线应用补丁后，全部 73 个候选 Python 源文件的 SHA-256 与 [源码清单](source-manifest.json) 一致。
- [对照程序](../2026-11-23/reproduce/compare_attention.py) 使用现有 [Prefill](../2026-11-23/cases/forward.json) 和 [Decode](../2026-11-23/cases/decode.json) 清单。[锁频复现入口](run_locked.sh) 需要一张独占且起始时钟为默认设置的 GPU。

在本目录可直接复算验收：

```bash
python3 verify_acceptance.py
```

用冻结源码和补丁重建并验证候选：

```bash
python3 ../2026-11-23/reproduce/fetch_sources.py --revision pr3109 --destination /tmp/fa4-pr3109
cp -a /tmp/fa4-pr3109 /tmp/fa4-r15
gzip -dc r15-vs-pr3109.patch.gz | git -C /tmp/fa4-r15 apply --whitespace=nowarn -
python3 verify_acceptance.py --baseline-source /tmp/fa4-pr3109 --candidate-source /tmp/fa4-r15
```

在 Linux 主机用 Docker 复跑：

```bash
bash run_locked.sh GPU-实际UUID /tmp/fa4-pr3109 /tmp/fa4-r15 /tmp/fa4-r15-results
```

测试镜像为 `local/fa4-sm120:1.0.0`，镜像 ID 为 `sha256:99adb5ffbb5bead2dd590e108bac7f3ffd727aa0f45b9a1375d587a56f37adbf`。实测运行时为 PyTorch 2.11.0a0 NVIDIA 26.03、CUDA 13.2、CUTLASS DSL 4.8.1。可通过 `FA4_IMAGE` 指定兼容镜像。运行结束会恢复时钟和脚本改动的持久化模式。若进程被强制杀死，需用 `nvidia-smi` 核对并恢复指定 GPU 的时钟。
