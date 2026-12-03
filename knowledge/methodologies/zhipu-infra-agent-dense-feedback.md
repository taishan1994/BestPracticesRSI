# 智谱 Infra Agent：用密集反馈驱动推理系统优化

状态：外部实践提炼与本框架工作流设计，2026-12-03。没有在本仓库目标 GPU 上复现其性能结果。

## 来源、范围与可信度

主来源是智谱官方文章 [Toward Recursive Self-Improvement: How GLM Built Its Own Inference Infrastructure](https://z.ai/blog/glm-built-its-inference-infrastructure)，发布日期 2026-09-17。本轮阅读正文及三个案例；网页正文通过浏览器渲染读取。数值精度案例另外核对 [FLA PR #1180](https://github.com/fla-org/flash-linear-attention/pull/1180)。

文章描述 GLM-5.3 驱动 Infra Agent，参与 GLM-5.3-Flash 推理基础设施优化；作者报告两周内相对初始基线约三倍端到端吞吐，部署规模十万加速器。这是作者的系统实践报告，缺少可由本项目直接重跑的完整集群与负载。不能作为 B300、GB300 或其他模型的收益承诺。原文也明确目标、边界和关键风险仍由工程师承担，尚未实现完整递归自我改进。

## 方法的核心：让每次反馈能够改变下一步行动

原文把反馈分为正确性、系统行为、性能三类，强调可定位、及时、可检验。工程师定义目标与约束、建设反馈环境，并审查架构、数值语义及异步并发等关键变化。Agent 提出假设、修改实现、运行实验，再依据证据修订判断。以下流程和字段是本仓库的落地设计，不是智谱公开工具的接口。

| 要回答的问题 | 本框架选择的最小实验 | 何时返回完整服务路径 |
|---|---|---|
| 结果是否正确，偏差从哪里开始 | 同前缀张量/状态差分，固定 shape、dtype 和 reference | 数值或缓存语义发生变化时，检查真实生成及质量矩阵 |
| 哪个环节阻止并发或造成等待 | 阶段隔离、跨线程 CPU/GPU 时间线及调用边界 | 局部修复后确认重叠实际出现、端到端 SLA 改善 |
| 改动在哪些条件下更快 | 代表 shape 的 microbenchmark、资源占用和消融 | 候选进入晋升时，以配对端到端测量确认 |

不规定每个问题都经过同一条测试阶梯。先写清当前判断需要什么证据，再选择成本最低且足够的实验；局部证据只能支持局部结论。

## 三个案例如何转成可复用诊断

### 1. 分布式正确性必须覆盖新增的计算路径

文章的 KDA Context Parallelism 案例通过 CP/非 CP 对照发现状态传播误差。FP32 输入并不保证 `tl.dot` 使用完整 FP32 乘法精度，跨分片变换反复合并会积累误差。

[PR #1180 的历史实现](https://github.com/fla-org/flash-linear-attention/pull/1180) 为 affine chain 增加显式 `tf32x3` 选择及 CP 回归测试，2026-08-27 已合并；该 PR 的开关当时为 opt-in，并包含不支持 TF32 平台的 IEEE fallback。不能据此假定当前版本的默认值，也不能直接把参数迁移到其他硬件。

本框架据此要求：CP/TP/EP 等改变状态合并方式的候选，保存分片边界前后误差、长短序列与不同切分的对照；核对实际 kernel 精度和后端支持。误差修复后重新测服务性能，不把精度修复本身记成加速收益。

### 2. 通信机制异步，不代表提交路径没有串行化

原文使用 Prefill-only、Prefill+KV Transfer、Decode-only 隔离场景；约束是同负载下加入传输的 Prefill 性能损失不超过 5%，部分观测超过 20%。分析发现所用 DeepEP v1.2.1 的部分 intra-node C++ 调用未释放 GIL，阻塞同进程 Mooncake Transfer Python 线程提交。修复后原场景损失降至 1% 以下。以上是该部署的报告值，不是本项目验收阈值或当前上游状态。

迁移到 PD 实验时，先对齐 request ID、rank、线程、CPU 提交与 GPU 活动；分别检查 enqueue、等待元数据、collective、copy 和完成通知。只有时间线与代码边界共同支持时才归因。释放 GIL 的修改仍要核对对象生命周期、线程安全与同步顺序，并在目标版本复测；不要仅凭 CPU 空闲或带宽不足认定网络故障。

### 3. 把 kernel 技巧沉淀为有条件的优化骨架

文章让 Agent 从已有 kernel 提炼适用条件、变换、资源约束与验证证据。其 KDA Decode 案例中，沿 V 分块造成归一化和 gating 重复计算；合并分块、寄存器复用后，相对上一版本得到 1.71× kernel 加速。该比值不是端到端吞吐，更多计算资源也可能挤占 KV Transfer。

本仓库的经验卡建议包含：瓶颈特征、输入形状范围、dtype/后端、前置实现、可复用变换、寄存器/共享内存代价、负例、局部证据、端到端证据以及失效条件。先保存为候选经验；跨场景确认后再进入 `knowledge/confirmed/`。仅保留成功代码片段会丢失适用边界。

## 接入本仓库的单轮闭环

1. 先完成硬件验收，锁定配方、请求协议、质量/SLA 与预算；不因阅读外部案例而启动未经准备的 GPU 实验。
2. 在 `reports/optimization-plan.md` 写一个可反驳假设、预期信号及反例，指出本轮要辨别正确性、行为还是性能问题。
3. 在当前轮次的 `runs/<运行ID>/` 保存最小复现、差分或时间线。记录命令、环境、代码哈希、原始观测和分析，不用一段日志替代归因。
4. 依据结果保留、修订或否定假设。需要联动修改时说明依赖并做消融；局部 kernel 更快但端到端更慢时保留负例。
5. 对晋升候选执行框架既有配对确认、质量、稳定性与干净实例复现；失败不改写成成功经验。
6. 通过 Dashboard 轮次记录引用上述证据和经验路径；若反馈契约或技能发生变化，另建框架变更记录。项目收尾先核验归档再清理临时文件。

建议在运行目录增加 `feedback.json`。这是文档约定，当前 Dashboard 不会自动解释其中字段：

```json
{
  "hypothesis": "填写可被实验否定的原因",
  "code_revision": "填写实际提交或内容哈希",
  "reference_run": "填写对照运行ID",
  "question_class": "system_behavior",
  "conditions_ref": "填写冻结协议路径",
  "observation_refs": [],
  "counterevidence_refs": [],
  "supported_conclusion": null,
  "remaining_uncertainty": "尚不能解释的部分",
  "next_discriminating_experiment": "下一项能区分竞争解释的实验"
}
```

## 与其他方法论的关系

[常驻引擎与热替换](persistent-engine-forward-hot-reload.md) 缩短兼容候选的执行等待，本方法提高每次反馈的诊断价值；两者均不能跳过端到端确认。[SEIS](seis-self-evolving-inference-systems.md) 则补充跨轮继承与评估审计。对 B300 Kimi 项目，优先把阶段隔离和提交路径时间线用于 PD 假设验证，不能直接照搬 KDA kernel 或历史 DeepEP 补丁。
