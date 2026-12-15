# R028：128-block signed INT8数值预检失败与停止

## 最终实际结果

`simulation-v1.json`为`kind=int8_numeric_simulation_only`、`status=completed`、`passed=false`、`native_status=not_run`。`stress_problem_name=01_glm52_fused_moe`，case list严格为nominal/small_hidden/large_hidden。物理GPU6 UUID为`GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，T=17，seed为42/123/456。实际脚本SHA为`019d35e788869021feaa413fcee49623be9a8beba362623817976305865323b4`，父script SHA仍为`0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914`，stress module SHA为`82be003ea4b2d1a9f4386038098687cabbd9a8ff689d82d67f4f2a50cf5aff27`，reference SHA为`5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。两个operand都编码为实际`torch.int8`，每行/每token的最后K维每128元素一个FP32 scale，整数码乘积在FP32中组合，`torch.set_float32_matmul_precision("highest")`保持。没有改变官方case、输入缩放、atol/rtol或seed。

九次case全部真实执行并保存。按原`check_correctness`返回，六个通过、三个失败；失败全部是三个large_hidden。即使nominal通过，其最大绝对误差也已接近0.08的atol，余量很薄。

|seed|case|实测max_abs|bad_elements|真实passed|
|---:|---|---:|---:|:---:|
|42|nominal|0.0859375|0|true|
|42|small_hidden|6.4373016357421875e-06|0|true|
|42|large_hidden|5.5|2063|false|
|123|nominal|0.08343505859375|1|true|
|123|small_hidden|5.9604644775390625e-06|0|true|
|123|large_hidden|5.1875|2043|false|
|456|nominal|0.0859375|0|true|
|456|small_hidden|6.198883056640625e-06|0|true|
|456|large_hidden|5.5|1982|false|

容差为nominal `atol=0.08/rtol=0.08`、small_hidden `atol=0.0005/rtol=0.05`、large_hidden `atol=1.5/rtol=0.05`。large_hidden的`max_excess`依次为3.526562452316284、2.962890625、3.346874952316284，超容差不是临界舍入。

seed123 nominal需要单独说明：`check_correctness`返回`passed=true`及`ok`消息，但helper额外计算的逐元素计数为`bad_elements=1`、`max_excess=+0.0022973651066422462`。两个原始值并列保留，不人为统一或选择较好看的一个；这些helper消息不是官方官评输出。无论采用哪一个口径，三个large_hidden失败都已独立触发停止条件。

权重诊断实际完成。w1包含4,311,744,512个元素、33,685,504个scale block，round-trip max_abs在三个seed为0.0004873201251029968、0.0005178377032279968、0.000528410542756319；w2包含2,155,872,256个元素、16,842,752个block，round-trip max_abs为0.0005017369985580444、0.0004887618124485016、0.0005065435543656349。三个seed的zero_blocks均为0，encoded dtype为`torch.int8`，scale dtype为`torch.float32`。每block整数域点积的数学绝对值上界`127*127*128=2,064,512`已写入JSON，但只是界检查，不是INT32 tensor-core执行。

## 工具与数值失败必须分开登记

1. **CPU预检真实通过。** `cpu-tests-v5.log`为`Ran 13 tests in 0.119s`、`OK`，launcher exit_code=0。其中5项属于INT8：两operand类型、逐行scale、精确整数码与scale位置、zero block与输入不变性、真实main对原三case及原容差的九次连线；其余8项复用FP8入口/内存测试。日志中`Refusing partial or permuted seeds; require exactly (42, 123, 456)`是测试刻意触发的拒绝路径，随后该测试仍记为ok。
2. **GPU作业真实执行到完整九case。** `simulation-v1.log.launcher.json`为started_at `2026-12-13T16:09:41.174227+00:00`、finished_at `2026-12-13T16:09:53.239098+00:00`、exit_code=1。这次没有CUDA traceback，exit 1来自`passed=false`的数值拒绝，不是入口名错、OOM或超时。
3. **预检不是聚合门禁。** 本次只有T=17的九case，没有完整54组合、独立9项audit、native memcheck或官方六shape benchmark。

## 五向诊断闭环

- **计算**：signed INT8的127级正负编码在同一128元素block scale下仍无法在×8输入与完整G EM M/SiLU组合下满足large_hidden。nominal已经贴近atol，说明不是只在极端case才出现的问题。是否具体由gate/up、activation或weight量化各自贡献，没有本轮分离实验，不能把根因过度缩成单一算子。
- **访存/布局**：weight与activation都实际量化；per-row/per-token的128元素独立FP32 scale已执行。INT8轮询只为数值门禁，没有native kernel weight bandwidth、sector counter或DRAM利用率。
- **调度**：真实作业按固定seed顺序、三case顺序执行，所有case均保存，没有因第一个失败删除后续case。T17是预检规模，不声称六个官方shape上也得到同尺度量化输出。
- **重叠**：没有把任何INT8 kernel或reference与实际kernel并发计时，不存在可报告的overlap收益。
- **通信/生命周期**：无跨卡；simulation同进程顺序使用reference与quantized weight，没有native device metadata、workspace或descriptor生命周期证据。

## 停止决定

按`diagnosis-before.md`的硬门禁，**停止这个128-block signed INT8方案**。不执行native INT8探针，不执行其memcheck，不建立C011，不测量官方分数，也不在trajectory添加INT8点。保留全部九case与失败seed，不调整atol/rtol，不单独选用nominal/small_hidden成功项。

此前无结论的BF16只读源码调查已停止，没有返回可用的API、tile或性能证据；等待时长不计为进展，本次也不把它登记为结果。任何新的数值格式或未量化BF16路线必须重新给出显式假设和独立预检，不能继承本次九case作为通过证据。

当前完整官方最佳仍为C010的0.0967，严格大于0.1440和强目标大于0.1500均未达到。
