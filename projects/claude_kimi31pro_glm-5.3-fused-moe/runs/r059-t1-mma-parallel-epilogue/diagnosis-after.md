# R059 / H31 实测后诊断：并行 epilogue 数值正确，联合 T=1 门限失败

## 实际改变与静态/数值证据

以 R058 为直接父实现，两套真实 BF16 m16n8k16 GEMM helper、W1 pair128/unroll2、W2 unroll4、两个 W1/W2 virtual grids、1128×256 cooperative launch、三条真实 `this_grid().sync()`、626688 B workspace、动态 routes/weights、FP32 accumulation 和 BF16 rounding 不改。W1 finish 改为 72 CTA×256 threads，每线程一个 `(route,col)`；最终 combine 改为 16 CTA×256 threads，每线程一个输出。host 穷举了 18432 个 finish 元素和 4096 个 combine 输出，完整唯一覆盖，无漏写或重复写。

实际 SM120 对象为 40 registers、CUDA API 理论 6 CTA/SM、1128 grid fit、stack/local=0、declared shared=32 B、reserved-inclusive shared=1056 B。8 条 BF16 HMMA 构成 W1/W2 各一条 closed FP32 accumulator chain，W1 有两条 128-bit B loads。独立实际 SASS 审核覆盖三条 grid membar/arrival/strong-wait/cache-invalidate/yield、五个 compiler DIV paths 的精确 opcode/operand/return 和两个合法 EXIT。它们是静态/API 与协议证据，不是 active occupancy、DRAM、cache、stall 或 MFU 实测量。

无 skip unit 实际 `Ran 1 test in 1.166s / OK`。覆盖 packed fragment 非原点和半区边界、真实 W1/W2 两半 FP32 partial、hidden/down/output、动态/重复专家、workspace poison 后 16 次 deterministic bitwise、fresh input/route、独立输出和 misalignment rejection。

## 冻结 H20 的真实结果

- seeds 42/123/456 × nominal/small_hidden/large_hidden × C010/candidate：18/18 数值通过，全部 finite，bad_elements=0。没有修改官方 reference、stress、correctness 或 tolerance。
- seed2026 五轮 AB/BA；每实现每轮 10 warmup+15 CUDA-event samples，每 sample 前 128 MiB L2 flush。150 samples、五轮 clock 边界和无效轮全部保留；4/5 同频轮有效。
- C010 median-of-valid-round-medians：**0.4065280109643936 ms**。
- R059 同口径 median：**0.3901439905166626 ms**。
- candidate/C010：**0.959697683786011**。原始 driver 中 `H16_*` 只是继承的 shared-runner key，本结果是 H20，不是旧 H16。
- `0.959697683786011 > 0.90`，且 `0.3901439905166626 > 0.350 ms`，联合准入两项失败，进程 exit 1 来自完整测量后的 speed gate，而不是数值错误。
- 独立 verifier 重新计算全部 rounds/samples/medians/clocks，重新 dump 实际 timed `.o/.so`；完整 SASS 与已审核 unit object 相同，资源为 40 registers/6 CTA/SM/stack=local=0/shared=1056 B，8 条 HMMA 和两条 128-bit W1 loads 保持。实际 timed object SHA256：`c3adcb7cd8802ab9a102765b4c75d6c6aa3f8cbd687526bf8cf181c7b6a4b866`。

没有 production candidate、native54、memcheck、9 audits、官方六 shape、C011 或新 `peak_fraction`。官方真实轨迹仍只有 C001 0.0908、C004 0.0939、C008 0.0953、C010 0.0967，没有严格超过 0.1440/0.1500。

## 失败边界与修正

预登记把父 finish 描述成“每线程循环 8 个”；父 R058 实际代码是每个被选中 CTA 的 `threadIdx.x==0` 串行循环 8 个，其他线程不做该段 finish。此处以冻结源码和独立映射检查为准，不把旧描述当成实测 phase 证据。H31 一次性检查了改动后的真实数值和所有映射，未因此删除或改写任何正式样本。

R058 的另一 timing window 是 C010=0.4193280041217804、candidate=0.3962880074977875、ratio=0.9450549536460205。不能把这些数和 R059 当前配对窗口拼成严格的 H30→H31 增益或退化。只在本窗口报告 R059 对同轮 C010 的失败。

没有 phase-local 时间或硬件 counter。R054 的独立 NSYS 只证明当时四 kernel 对象的过滤后 timeline，不可用于宣称本 cooperative 对象内部 W1/W2/epilogue 的时间。不能由 H31 没有过门限推出哪一行 GEMM 指令造成了多少微秒。

## 后续方向

不再仅扩大 finish/combine 的 CTA 数，也不重复已被实际静态拒绝的 W1 unroll4/44-reg、强制寄存器溢出、单纯 launch-bound 开关或双 accumulator 旧路线。下一步必须以实际对象和真实测量选择新的 GEMM 工作/访存关系；若增加内部 profile，必须把 profile 观察与 H20 全端到端配对计时严格分开。任何新 T=1 通过仍只获得 production/native54/memcheck/audits/独立官方六 shape 的准入，不是官方点。

本轮保留了所有准备脚本的宿主语法、写文件与旧路径/参数问题；它们在真实编译/前向前修复。修复后的无 skip unit 没有失败，不把 host helper error 冒充 CUDA numeric failure。源、实际对象/SASS、SHA256、原始日志、150 samples 与独立 verifier 均保留。

`knowledge_uses=[]`；未使用知识卡、其他模型或网站的优化 trace；未 commit/push。
