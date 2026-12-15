# R026：128-block E4M3数值预检失败与停止

## 最终实际结果

`simulation-v3.json`为`kind=numeric_simulation_only`、`stress_problem_name=01_glm52_fused_moe`、case list严格为nominal/small_hidden/large_hidden。T=17，reference与实际simulation使用GPU6 UUID；三份seed为42/123/456，source/reference SHA已保存。两处operand先转换到实际`torch.float8_e4m3fn`，然后在FP32 block matmul中反量化/组合每个128元素块的FP32 scale。`torch.set_float32_matmul_precision("highest")`保持。没有改变官方容差、输入缩放或seed，没有把模拟性能当成kernel性能。

九次case全部真实执行并保存，三个small_hidden通过；三个nominal与三个large_hidden均失败。至少一个预定义case失败已经触发停止条件，不只是差一点指标。`simulation-v3.log`包含每条真实case记录，`simulation-v3.log.launcher.json`为exit_code=1；这次exit 1没有CUDA traceback，是`passed=false`程序返回的数值拒绝结果。

|seed|case|实测max_abs|真实passed|
|---:|---|---:|:---:|
|42|nominal|0.28662109375|false|
|42|small_hidden|0.000020503997802734375|true|
|42|large_hidden|20.0|false|
|123|nominal|0.265625|false|
|123|small_hidden|0.0000221729278564453125|true|
|123|large_hidden|19.5|false|
|456|nominal|0.2734375|false|
|456|small_hidden|0.00002002716064453125|true|
|456|large_hidden|21.0|false|

nominal的容差为atol=0.08/rtol=0.08，small_hidden为atol=0.0005/rtol=0.05，large_hidden为atol=1.5/rtol=0.05。失败case不仅最大abs超阈值，JSON还保存了bad_elements及逐元素容差max_excess。`check_correctness`返回消息与该helper额外计算的逐元素计数存在差异，均按原始值并列保留，不人为统一或选择较好看的一个；这些helper消息不是官方官评输出。

权重诊断也实际完成。以seed42为例，w1包含4,311,744,512个元素、33,685,504个scale block，round-trip max_abs=0.003836497664451599；w2包含2,155,872,256个元素、16,842,752个block，round-trip max_abs=0.0037667378783226013。三个seed的quantization zero_blocks均为0。其余seed对应的weight round-trip误差保存在同一JSON，不以某个seed覆盖全部权重。

## 故障与修复必须分开登记

1. **第一次`simulation.log`是入口故障，不是FP8精度失败。** `required_stress_cases`引用了只在`main()`局部导入的`numeric_stress_cases`，因此NameError且九case尚未运行。此前测试在模块上替换了这个全局函数，掩盖了真实入口的依赖作用域。
2. **新增真实入口CPU fixture。** helper现在按本项目benchmarks根加载真实`src/eval/numeric_stress.py`；main保持local tolerance/check导入，另增加可选argv，默认CLI行为不变。测试使用真实metadata、真实case discovery及真实tolerance/check连通，置CPU小模型并替换量化、模拟输出和CUDA props，不执行实际GPU数值。由此验证三seed×三case都到达比较调用，small/large的原容差确实传到`check_correctness`。错误目录名仍因只有nominal而fail-closed。
3. **入口测试继续暴露的是测试自身问题，而不是放宽容差。** `simulation-unit-tests-v6.log`中的argv TypeError，`v7.log`中访问嵌套容差字典的KeyError都保留；对应工具和断言修复后，`v9.log`为Ran8 tests in 0.070s、OK，launcher exit_code=0。
4. **第二次`simulation-v2`是权重量化阶段的CUDA OOM，仍没有数值case。** 日志明确Tried to allocate16.06 GiB，同时保留两个权重拼接副本及反量化/差值的额外FP32临时张量。
5. **只为诊断降低瞬时内存。** w1/w2现在分开拼接、量化、及时释放拼接副本；decoded先创建独立FP32副本，再做原位multiply/subtract/abs。`torch.equal(input,original)`的CPU fixture确认不修改调用方tensor，且decoded roundtrip max error与原计算一致。FP8编码和scale语义没有改成仅单operand或跳过量化的假实现。
6. **第三次作业真正执行到完整九case。** 原脚本SHA是`0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914`，reference SHA是`5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`。它解决了前两种工具/资源问题，但真实结论是该E4M3方案数值不合格。不能用前两种故障冲淡后一种失败。

## 五向诊断闭环

- **计算**：FP8 E4M3的3-bit mantissa在这种128 reduction block、两层G EM M与SiLU/权重组合下，未满足目标九组合的数值要求。输出finite不等于通过精度；通过的三项small_hidden不能替代nominal/large_hidden。是否具体由gate/up、activation或weight量化各自贡献，没有本轮分离实验，不能把根因过度缩成单一算子。
- **访存/布局**：权重量化为每行每128个K元素独立FP32 scale已真实执行；两operand都有E4M3数据。内存优化针对simulation临时张量，不是native DRAM收益，也没有声称大模型量化后显存性能上限已经测量。当前没有真实kernel weight bandwidth或sector counter。
- **调度**：真实作业按固定seed顺序、三case顺序执行，所有case均保存，未因第一个失败就删除后续case。T17是预检规模，不声称六个官方shape上也有同尺度量化输出结果。
- **重叠**：该预检没有把任何FP8 kernel或reference与实际kernel并发计时；不存在可报告的overlap速度收益。后台串行通知未被当作人工确认。
- **通信/生命周期**：无跨卡。simulation同一进程顺序使用reference与quantized weight，且没有候选device-metadata生命周期可以据此认定通过。native tensor与workspace生命周期仍只在源码review范围。

## 停止决定

按`diagnosis-before.md`的硬规则，**停止这个128-block E4M3方案**。不执行native FP8 probe的provided/omitted两个分支，不执行其memcheck，不把编译对象解释为native通过；不建立C011，不测量其官方分数，也不在trajectory添加FP8点。此前尝试保留失败实验，不删除seed、不单独选用small_hidden、不调整atol/rtol来掩盖。

`probe-review-v1.md`保留只读源码审查和双include修复。它只意味着旧原生接口代码可留作研究记录；没有充分理由把“源码未发现必然错误”改写成“native正确性可确认”。`probe-compile-after.md`和v5对象同样只证明编译，不是运行证据。

这条方案的失败不自动否认所有BF16或其他不同数值表示的研究；任何新路线必须以独立的显式假设和数值预检开始，不能复用这九个case作为新方案通过的证据。当前完整官方最佳仍为C010的0.0967，严格目标大于0.1440和强目标大于0.1500均未达到。
