# R024：冻结C008完整官方门禁结果

## 实测结果与判定

冻结源码为R022/R023的同一C008：CUDA `741d2bd737a855741c5edf072c58032020b5432becfc6df8343de8924d6a36ae`，solution `245c02e128a70929003584698d1fd34066e3964723d27cdd90d3d9e2e06d2aa9`。完整原始check返回PASS，覆盖其固定6 shapes×3 seeds×3 numeric stress combinations；独立audit 9项全部passed、finite，最大abs误差0.03125。

原始官方六档分数和精确保存的CUDA-event median为：

| 官方shape | T | median event (ms) | TFLOP/s | 显示fraction |
|---:|---:|---:|---:|---:|
| 0 | 4096 | 10.447488 | 177.595 | 0.3552 |
| 1 | 4127 | 10.366496 | 180.338 | 0.3607 |
| 2 | 1 | 0.445504 | 1.017 | 0.0020 |
| 3 | 8192 | 13.660000 | 271.658 | 0.5433 |
| 4 | 512 | 8.826080 | 26.278 | 0.0526 |
| 5 | 1000 | 8.974464 | 50.475 | 0.1009 |

官方完整精度几何平均的**显示值0.0953**，不是`RESULT: OK`的门槛判断。它高于C004另一个官方进程的0.0939，严格大于0.1440及强目标0.1500均未达到。按显示官方分数比值为1.014909倍，但该跨进程比值不是同频A/B确认。检查/审核/计时launcher阶段分别耗时1146.757/186.046/1076.457秒，完整pipeline真实exit 0。

用保存的六位小数event中位数重算，诊断几何平均为0.0953386396123；它验证官方显示量级，不声称获得了原脚本未输出的额外总分精度。文件`event-derived-score.json`保留公式与逐shape值。

## 五方向闭环

- 计算：C008保留两段BF16 tensor-op和FP32 accumulator，gate/up先做BF16 round-trip，再以FP32计算SiLU*up，最终输出BF16。54组与9项audit已实际通过。半宽hidden输出相对于C004没有改变问题尺寸或路由。
- 计算/访存布局：持久交织W1使相邻gate/up accumulator可直接消费，reduce为hidden；没有改变有效专家数量或上游精确门控。中档T=512官方gbps 1466.520接近本机copy中位数1462.086，但gbps来自官方bytes公式，不等于NCU DRAM counter、实际MBU或崖值证明。R026只据此提出FP8数值预检，不把它当作既成收益。
- host调度/launch：R007的T=1 host空隙与R024 T=1的0.445504ms共同指向host/metadata方向；当前C009只真实测试设备端参数生成以及其sufficient()调度变化，尚无结果。R023的T=4127零合格同频轮不在这里填补，C009也不能预先获得speedup。
- overlap：本轮仍为同stream依赖链，没有隐藏异步工作或交叉流。gate/up pair epilogue与两段GEMM依赖未改变。
- 通信：单GPU，无NCCL/NVLink/RDMA和跨卡通信；现有counts D2H、同步及metadata H2D是C009单独处理的对象，而非本轮新增优化。

## 晋级与限制

C008成为**已通过完整官方门禁且拥有真实官方分数的当前最佳候选**，状态仍是目标未达成，不是结项。R023已给出大部分shape的局部配对收益，但T=1方向宽且跨1、T=4127无合格同频轮。本次官方进程观测动态时钟，不能与C004另一个进程直接给出严格同频百分比；不能混合不同run的baseline和candidate。

没有NCU occupancy、DRAM bytes、sector efficiency或连续窗口频率认证。硬件单尺寸copy/GEMM记录不能替代多档负载、稳态和counter验收。R025先以C008为父候选做六shape四至五轮严格频率配对；候选若无一致收益则不晋级官评。中档权重流量只作为可证伪假设，R026在编写新FP8 grouped kernel前先做实际数值模拟。
