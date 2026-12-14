# NSA 历史决策摘录

原项目 runs/r37/diagnosis-after.md

R36 explicit fast exponential emits exactly same SASS as expf under fast-math flags and got negligible change;

原项目 observability/trajectory.json

R38 packing mean here not improve under near-clock context, R39多dim/lane掩门真实速度严重回退，R40 lane0 softmax与广播非优选，R41 K‑prefetch虽变换memory scheduling可合法但全测也变慢，R42 independent block mean ILP边界 tie，以上均not_promoted or not material。

原备份 observability 下的 r8r10r12-negative.json

R8 key‑pair correctness pass but 4.143525ms regression

reject regression, retain parentR6 selection, reuse only corrected slots invariants; don't rehash alternative WMMA as already faster

原备份 observability 下的 r8r10r12-negative.json

R10 shared‑mask WMMA correct basic but16.82278ms rejected

reject R10 &use R6 selectionparent; mask ownership numerical lesson valid wi

R19 历史观察稿与复测

保留为观察到的8row均值材料共享候选。第一次1.5050078346ms、第二次1.5025435502ms，比R18 1.5665/1.6288ms更明显且较稳定；未得正式原canonical全shapePASS之前，父亲仍是已合法R18，不把跑原benchmark成功当全shape验证。

观察稿记载的 1.502544 ms 缺少匹配的独立原始日志。当前主测采用 benchmark-repeat.log 可复算的 1.499171 ms。
