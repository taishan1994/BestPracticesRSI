# R005：C004完整官方评测（执行前）

## 选择和冻结

- R004 的 C003 uniform smaller tile 在可判定的大形状仍退化，T=8192无有效同频轮；不建立 mixed-tile。
- C004 到目前只有有限局部信号：T=1方向不稳，T=512约0.4%–1.0%改善，T=1000一致约2.1%–2.6%改善。三种shape都有双方nominal及九轮有效直接C001/C004配对。该信号支持**继续验证**，不预先承诺生产晋级。
- 新增 packed-cache 五种动态场景都通过重新计算的diagnostic reference检查，但不把它替代完整54组合。
- 冻结 C004 CUDA `ce526950d55fb54a16212c5b19dfbd8ea0d21b7b86f93a449159e1b05551c826`，solution `1fb8b5ba9f1e417947b37ff0d5f94f70864164008b60c4b95acb0c0ee0283511`。官方reference/check/benchmark/shapes/metadata不修改。R005 result/headers保存全部源hash。
- 官方六档仍T=4096,4127,1,8192,512,1000，10 warmup、15 measured samples、128MiB L2 flush、CUDA event median及TFLOP/s/500原始几何平均。目标严格 >0.1440，强目标0.1500。

## 独立执行阶段

1. `check.py`：6 shapes ×3 seeds ×3 variants，共54组合。失败即停，不把局部nominal扩写为完整通过。
2. `audit_moe.py`：独立 route/state/parameter audit。失败即停。
3. `benchmark.py`：只有前两步成功后才计时；解析器原样读取显示TFLOP/s，除以500重建几何平均，保留event median并与官方显示四位总分核对。
4. 保存telemetry每秒一行，物理GPU6 UUID，观察而非设置时钟。不锁频、不绕过NVML或ncu counter权限。没有另外并发CUDA实验。
5. 旧C001 score不因这个任务重跑或改变；C004官评raw score可独立登记为轨迹点，但严格A/B判断仍来自实际同频的局部配对。若C004官方成绩更好，也须检查其适用边界，不能忽略T=1不稳定或未完成硬件验收。
6. 若完整阶段失败，保留原log/result，C001继续生产；如果成功但未超过严格目标，只记录真实分数并继续下一轮优化，绝不把`RESULT: OK`说成达标。

## 工具与证据边界

`run_eval_pipeline.py`的candidate source discovery保留实际moe_packed.cu。运行期guard在每个阶段前后验证冻结源，源代码修改一律停止晋级。旧C001的benchmark resume曾耗时1071.577秒但pipeline解析失败，已单独修正总分重建并只读恢复官方0.0908；这次不混用旧parser或旧输出。

没有查看或使用其他模型在网站上的kernel、trace、solution或transcript。无外部数据发布、push、commit。完整硬件压力/稳态验收仍未完成。
