# Forward 热替换：SGLang #53817 与 Together Compiler

信息截止：2026-12-03（Asia/Shanghai）。本轮补齐前一轮上游调研遗漏的常驻引擎线索；未执行部署、GPU 测试或替换服务 forward。

## 已核实的两条来源

| 来源 | 核实结果 | 使用边界 |
|---|---|---|
| [SGLang #53817](https://github.com/sgl-project/sglang/pull/53817) | `[WIP][RSI] Fast forward hot-reload for self-improving kernel agents`；Draft，未合并；明确引用 TKCC | 当前是插件提案，不是现有正式镜像的通用能力 |
| [Together Compiler，arXiv 2611.14681v1](https://arxiv.org/html/2611.14681v1) | §4.2、Figure 3 描述保留权重、替换 `model.forward`、重捕 CUDA/HIP graph、测量与恢复 | 论文实验系统；不等于给 vLLM/SGLang 标准发行版提供了通用公开接口 |
| [插件固定版本 README](https://github.com/Monstertail/sglang/blob/2fb7104f28f057ac3216ea7dcfd9781d651f0ea0/examples/plugins/forward_hot_reload/README.md) | 新实现只修改 `examples/plugins/forward_hot_reload/`，经 HookRegistry 拦截两个控制 RPC | 同机 TP、idle、eager prefill；当前仅 CPU adapter 测试，新版 GPU 集成待验证 |

PR 当前 API 为 `sglang_forward_hot_reload.hot_reload_forward(engine, path, sha256=None)` 与 `restore_forward(engine)`；候选提供 `make_forward(original_forward)`。它复用 decode graph recapture，没有公共 HTTP 上传接口，也没有覆盖 prefill/draft graphs。旧 Core 原型的实验速度不能直接归到新插件。[PR](https://github.com/sgl-project/sglang/pull/53817)、[固定版本说明](https://github.com/Monstertail/sglang/blob/2fb7104f28f057ac3216ea7dcfd9781d651f0ea0/examples/plugins/forward_hot_reload/README.md)

TKCC 还用不同测量层筛选/确认、保留可复用编译产物；其 252× 是实验吞吐指标，非输出 TPS。论文 Table 1 的热替换仍有 17/45 秒开销，Figure 3 的恢复也需重捕图。Kimi 实验对象为 K3，不能直接转为 K3.1-Pro 的性能承诺。[论文](https://arxiv.org/html/2611.14681v1)

## 对本项目的结论

可以借鉴“引擎启动一次，兼容的 forward 候选反复替换”的优化执行方式。它更适合算子/融合路径探索；改变 allocator、connector、并行布局或模型结构仍需独立部署。当前插件不应未经验证就接入 Kimi 的完整 1P1D+DCP+DSpark 路径。

完整 loop、适用修改分类、切换事务、测量与基线恢复要求已加入[常驻引擎方法论](../../../../knowledge/methodologies/persistent-engine-forward-hot-reload.md)，并作为框架的可选执行方式。

## 取证与缺口

`sources.csv` / `documents.csv` / `evidence.csv` / `claims.csv` 留存 3 个一手来源及短摘录。`patch-audit.json` 记录下载的三提交邮件补丁序列：早期 Core 原型、process guard、最终 plugin-first refactor。不能只看第一个 commit 的 Core diff 就将它当作当前净变更。

没有验证当前上游 RPC/HookRegistry 的实际兼容性、Kimi 参数与状态签名、DCP/PD/草稿图、反复重捕的显存生命周期或故障恢复。参考实现和方法论尚未成为本项目已验证能力。
