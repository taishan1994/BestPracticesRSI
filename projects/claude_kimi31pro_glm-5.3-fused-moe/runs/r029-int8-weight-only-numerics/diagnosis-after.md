# R029：仅权重 signed INT8、激活 BF16 预检失败与停止

## 最终实际结果

`simulation-v1.json`为`kind=int8_weight_only_numeric_simulation_only`、`status=completed`、`passed=false`、`activation_quantized=false`、`native_status=not_run`。物理GPU6 UUID为`GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，T=17，seed为42/123/456，真实case严格为nominal/small_hidden/large_hidden。权重两个operand（W1/W2，routed/shared）都实际编码为`torch.int8`并带每128 K元素的FP32 scale，再反量化到`torch.bfloat16`；激活保持原始BF16，没有再次量化。脚本SHA为`9368b206653bcc2ddaa170182ed39239f4badc6a0a0df49a54a0ebfc9003be20`，父INT8脚本SHA `019d35e788869021feaa413fcee49623be9a8beba362623817976305865323b4`，FP8父脚本SHA `0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914`，reference SHA `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`，stress module SHA `82be003ea4b2d1a9f4386038098687cabbd9a8ff689d82d67f4f2a50cf5aff27`。没有改变官方case、输入缩放、atol/rtol或seed。

九次case全部真实执行并保存。六个通过、三个失败；失败仍是三个large_hidden。

|seed|case|input_scale|实测max_abs|bad_elements|真实passed|
|---:|---|---:|---:|---:|:---:|
|42|nominal|1.0|0.048828125|0|true|
|42|small_hidden|0.01|4.0531158447265625e-06|0|true|
|42|large_hidden|8.0|3.5|405|false|
|123|nominal|1.0|0.0625|0|true|
|123|small_hidden|0.01|4.455447196960449e-06|0|true|
|123|large_hidden|8.0|4.0|418|false|
|456|nominal|1.0|0.0546875|0|true|
|456|small_hidden|0.01|4.291534423828125e-06|0|true|
|456|large_hidden|8.0|4.125|413|false|

容差为nominal `atol=0.08/rtol=0.08`、small_hidden `atol=0.0005/rtol=0.05`、large_hidden `atol=1.5/rtol=0.05`。三个large_hidden的`max_excess`为1.470312476158142、1.7585937976837158、2.0078125，不是临界舍入。

与R028双operand INT8相比，误差确实下降：nominal max_abs由约0.083–0.086降至0.049–0.063；large_hidden由5.1875–5.5降至3.5–4.125；large_hidden bad_elements由约1982–2063降至405–418。这说明激活量化贡献了相当一部分误差，但**权重本身的INT8误差仍足以使三个large_hidden失败**。R029的可反驳假设被拒绝。

权重诊断实际完成。W1 routed的FP32 round-trip max_abs在三个seed为0.0004873201251029968、0.0005178377032279968、0.000528410542756319，反量化到BF16后的最大误差为0.00048828125、0.000518798828125、0.0005340576171875；W2 routed的FP32 round-trip为0.0005017369985580444、0.0004887618124485016、0.0005065435543656349，BF16反量化误差为0.00048828125、0.00048828125、0.00048828125。三个seed的routed zero_blocks均为0。routed/shared分别量化，没有用拼接副本覆盖全部权重诊断。

## 工具与数值失败必须分开登记

1. **CPU v1 是工具自身错误，不是数值失败。** 第一次`cpu-tests-v1.log`的3个ERROR来自新`dequantize_int8_blocks_to_bf16`错误地把已按block展开的编码张量`[..., K/128, 128]`当成`[..., K]`校验scale形状。修正为按`encoded.shape[:-1]`校验并在反量化时合并最后两维后，`cpu-tests-v2.log`为`Ran 4 tests in 0.081s`、`OK`，launcher exit_code=0。两份原始日志都保留。
2. **v2 CPU测试覆盖的是控制流，不是GPU数值。** 4项测试验证INT8编码/FP32 scale类型、BF16反量化数学与输入不变性、模拟期间不调用激活量化、真实main对三seed×三case及原容差的九次连线、部分/错序seed拒绝。测试中的模型和输出仍是mock/cpu fixture。
3. **GPU作业真实执行到完整九case。** `simulation-v1.log.launcher.json`为started_at `2026-12-13T16:24:58.511733+00:00`、finished_at `2026-12-13T16:25:06.790638+00:00`、exit_code=1。没有CUDA traceback；exit 1是`passed=false`的数值拒绝。
4. **预检不是聚合门禁。** 没有完整54组合、9项audit、native memcheck或官方六shape benchmark。

## 五向诊断闭环

- **计算**：在权重每128元素独立FP32 scale、激活不量化的条件下，signed INT8反量化到BF16仍在三个large_hidden超容差。激活量化被移除后误差只改善约1.3–1.5倍，不足以弥补与atol=1.5之间约2.3倍的差距。没有做W1/W2或gate/up分项的误差隔离，不能把剩余误差归为某一个矩阵。
- **访存/布局**：INT8权重存储理论上可降低权重DRAM字节，但本轮没有native kernel、没有实际带宽、sector counter或DRAM利用率；反量化到BF16的SMEM/寄存器路径未实现，不能把理论字节数当成已获速度。
- **调度**：真实作业按固定seed顺序、三case顺序执行，所有case均保存，未因第一个失败删除后续case。T17是预检规模，不声称六个官方shape上也得到同尺度量化输出。
- **重叠**：没有把任何反量化、MMA或reference与实际kernel并发计时，不存在可报告的overlap收益。
- **通信/生命周期**：无跨卡；simulation同进程顺序使用reference与反量化权重，没有native device metadata、workspace或descriptor生命周期证据。

## 停止决定

按`diagnosis-before.md`的硬门禁，**停止这个权重INT8、激活BF16、反量化到BF16的128-block方案**。不执行native探针，不执行其memcheck，不建立C011，不测量官方分数，也不在trajectory添加该方案的点。保留全部九case与失败seed，不调整atol/rtol，不删除seed，不单独选用nominal/small_hidden成功项。

这个结果不自动否认所有更细block或其他编码的研究；任何新变体必须以新的显式假设和独立预检开始，不能复用本次九case的部分通过作为证据。当前完整官方最佳仍为C010的0.0967，严格大于0.1440和强目标大于0.1500均未达到。
