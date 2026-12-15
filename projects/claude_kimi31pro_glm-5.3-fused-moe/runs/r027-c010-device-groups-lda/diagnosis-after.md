# R027：C010设备侧lda修复的完整门禁后诊断

## 实际完成状态

C010的完整check、独立route/state audit和官方benchmark已经结束。三个阶段真实exit_status依次为`[0,0,0]`，外层launcher `pipeline.log.launcher.json`为exit_code=0、started_at=2026-12-13T14:49:09.142112+00:00、finished_at=15:29:11.703367+00:00。`official/check.log`最后一行是`PASS`；官方`check.py`在六个原始T、三个seed（42/123/456）及nominal/small_hidden/large_hidden下共完成54次组合，不把`RESULT: OK`当作用户目标完成。

独立`official/audit/audit.json`为passed=true、kind=independent_route_state_audit，九项全部通过：`covered_tail`、`single_token_single_expert`、`skew_all_routes_one_expert`、`empty_expert_255`、`same_address_changed_values`、`new_address_same_values`、`new_request_preserves_old_output`、`same_address_changed_weight`、`new_address_new_weight`。这些名称已按原始JSON核对，具体输入、地址和权重断言由audit脚本及保存结果共同界定。audit阶段本身也返回零并保存日志。

## 官方六-shape结果

| T | event median (ms) | 官方TFLOP/s | 官方单档peak_fraction |
|---:|---:|---:|---:|
|4096|10.334880|179.530|0.3591|
|4127|10.340640|180.788|0.3616|
|1|0.415424|1.090|0.0022|
|8192|13.702080|270.824|0.5416|
|512|8.807968|26.332|0.0527|
|1000|8.934176|50.702|0.1014|

官方六档显示几何平均`peak_fraction: 0.0967`，随后打印`RESULT: OK`。严格成功判据为`**0.0967 > 0.1440 = false**`；强目标`0.0967 > 0.1500 = false`。因此C010通过正确性/audit且高于此前C008的0.0953显示总分，但没有满足结项条件。这里比较的是两个独立官方进程的总分，不声称它们是同频A/B。

`official/diagnostic-event-recompute.json`用日志中六位小数event median、明确的FLOP工作量和500 TF/s分母计算到0.09672658333952001；它与显示0.0967一致，但不是增加官方输出精度的来源，也不用于批准达到阈值。重新读取候选当前SHA，结果与本次冻结的CUDA、solution、reference和官方check/benchmark等七项哈希完全一致。

官方测量固定GPU6 UUID，原样benchmark使用10 warmup、15 measured samples、每样本128 MiB L2 flush，CUDA event median，顺序T=4096/4127/1/8192/512/1000。每个模型初始化不占CUDA-event计时，不能把相邻几档间约三分钟间隔改写成kernel运行时间。

## 单变量修复及边界

C010相对于失败C009只修复权重A的`workspace.lda[e]`：由不正确的`route_count`改为固定4096。packed权重矩阵`[K,4096]`，`K`是第一段H=4096或第二段I=2048，A的leading dimension应为固定4096；route count属于problem N。C009的16-byte misaligned global read不是某个M不受支持，也没有被重新解释为空组违法。

C010继承C008的SM80 tensor-op grouped GEMM、128x128x32 tile、交织gate/up、pair-reduced epilogue、BF16 gate/up round-trip、FP32 SiLU乘法和半宽hidden。它不等同于FP8或tcgen05新方案，也没有通过候选复制改变官方reference、容差或shape。

冻结C010的三项关键SHA为：CUDA=`e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296`，solution=`2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2`，reference=`5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。C008/C009已冻结候选未被本轮修复覆盖或改写。

## 局部诊断与正式分数的隔离

正式晋级前的独立candidate/baseline extension目录、相同state_dict和inputs、等价warmup/L2 flush、AB/BA五轮诊断中，T4096/4127/8192各有4/5轮频率括号及event状态相同，T1/512/1000为5/5。合格轮逐shape speedup几何平均为1.004803、1.006302、1.210634、1.005262、1.013265、1.010325，六shape再平均1.0392361564277015。原始不合格轮因频率/event状态不同而保留，但不能贡献speedup比值。

这些数字是合格配对诊断，不是官方TFLOP/s或peak_fraction；不补写到官方六档，不拿它们计算官方总分。没有锁频权限，NVML（以及其他诊断工具）的括号既不锁定GPU，也不能证明整个CUDA-event窗口连续同频。本轮没有提权、没有Ncu性能计数、没有完整微架构利用率或连续每调用时钟曲线，不得据此断言roofline瓶颈被完全识别。

## 五方向再定位

- **计算**：C010恢复权重逐行物理寻址，官方54组合及同址变值/权重更新等audit支持候选在其覆盖范围内的正确路由与缓存更新。MMA和算术精度没有发生新变化；FP8是否可行仍由R026独立九模拟/原生真值决定，不由本次BF16通过推导。
- **访存/布局**：128-bit权重加载的对齐缺陷已修复；官方六档说明正确性恢复没有消除middle/large shape性能需求。已有GB/s是官方roofline报告的估算输出，不是Ncu DRAM计数。没有把他们改写成实际测得的DRAM tick或带宽效率。
- **调度**：device-only group schedule及动态route metadata已在正确候选上完成完整check。T1局部合格轮1.165608–1.229876改善支持减少host等待的假设；但metadata生成、GEMM、epilogue的具体分项收益没有被本轮单独测量。不能把局部倍率外推为同幅度官方T1或全几何平均改善。
- **重叠**：仍有同一stream执行的依赖链，没有宣称新增multi-stream GEMM重叠。去掉C008 forward中的route counts D2H等待与metadata H2D是host/GPU间隔变化，不等于tensor core和scatter并发覆盖已经验证。
- **通信**：没有跨卡通信。减少host/device元数据往返属于本地host-device边界；其价值由局部合格计时支持和限制所界定，不用调用数或内存字节数取代事件时间。

## 决定与下一步

C010按真实0.0967加入官方轨迹，不能标记为最终达标候选。下一轮差距仍按严格阈值大于0.1440/0.1500判断。FP8路线使用本项目自有SM120接口原型和本地CUTLASS源码，不读取或复用其他模型/项目的性能trace：先完成真实两个operand的128块E4M3模拟，再验证原生小规模异构N（含N=0）的两个host-shape分支和memcheck；任何一个模拟case失败即停止这一具体方案。编译、CPU mock、入口通过都不是FP8 MoE官方正确性或速度。

同一时期的`run_eval_pipeline.py`版本现在额外冻结官方辅助源码并保存原子阶段状态；它由`tests/test_eval_pipeline_progress.py`的3项纯CPU mock测试验证。R027官方进程启动时已加载旧工具，result中的evaluation_pipeline_sha256=`afcbcf220e821a140e2242f4dc598875587c950c47dd3f730176f57f58c5c1de`，不能把后期新增能力追溯计入本次运行，也不因`beat_strong_0_1500`字段在旧result中缺失而隐去强目标未达事实。新记录`glm-kernel-official-evaluator-provenance`明确区分该工具验证与R027实测。
