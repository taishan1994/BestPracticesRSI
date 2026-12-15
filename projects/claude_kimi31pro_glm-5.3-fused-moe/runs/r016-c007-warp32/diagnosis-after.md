# R016：C007 warp shape 32×64×32——不晋级

任务exit 0，C007 CUDA hash为`c92e352a1e1c958ff9af61f9c5151069438ef39cd939524fdbce23bf7a485c9b`。C004/C007均通过四档seed 2026 nominal。T=1双方max_abs=0.015625，其余三档双方均为0.03125。完整原始样本、调用前后时钟及工具/source hash保存在该目录。

| T | 合格轮/总轮 | 合格轮C004/C007 speedup | 严格合格轮的SM/memory/event |
| ---: | ---: | --- | --- |
| 1 | 3/3 | 0.9782597796 / 1.0310633400 / 1.0215511223 | 2272/12481/0x400 |
| 8192 | 0/3 | 无 | 三轮均含不同SM/event状态 |
| 1000 | 2/3 | 0.9994674952 / 1.0009644916 | 2272/12481/0x400 |
| 512 | 2/3 | 0.9994183760 / 1.0003248534 | 2272/12481/0x400 |

另外独立按原始telemetry核对每个call前后`(SM,memory,event reasons)`的集合，结果与工具记录的整轮fence项一致。T=8192三轮均不合格；不能把它们的原始median相除后当成正式speedup。T=1000和T=512各有一个不合格轮，T=1三轮合格，但一慢两快且变动较大，两档中shape基本围绕1持平。这里没有足够的同频证据支持初算更大的grid为收益。

## 五向与决策

- 调度：只将warp M由64改为32，TB和instruction不变；没有建立混合tile，也不沿用C005/C006。
- 计算：四档实算nominal通过，K reduction、精度与真实专家集合均保持。
- 访存：前两段GEMM之外的kernel与权重cache未变，无counter证明寄存器、occupancy或DRAM变化。
- 通信：同样保留route-count D2H、metadata H2D和同步。
- 重叠/融合：仍未实施第一GEMM的激活融合或metadata异步化。

决定：C007 `not_promoted`，不执行完整54组合、9项audit和原始六档官评，不增加官方分数点。最佳官方候选仍为C004的0.0939。下一轮回到C004实施持久gate/up通道交织及第一GEMM专用SiLU-mul epilogue，保持gate/up各一次BF16中间舍入，不混入该warp变更。

更正前一轮叙述：R015原始`compare.json`中T=1000和T=512均为2/3个合格轮，不是after正文所写的3/3；R013报告中列出的三行speedup值不变。本轮保留该更正说明，不覆盖旧dashboard记录。R013最新check仅报告core既有权限问题和其他项目change引用warning，dashboard export已成功。
