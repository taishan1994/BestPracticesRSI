# R026：128块E4M3数值模拟，先做否证再做接口

## 入口与已有证据

这是与C009/C010设备metadata修复独立的数值预检，不是native FP8 kernel，不借用其他模型或项目的trace。此前只读核对本机CUTLASS 4.3.5的SM120 BF16 grouped builder限制和FP8 blockwise pointer-array接口，未由此推断实际可行性或性能。

五个CPU辅助fixture（`simulation-unit-tests-v3.log`）覆盖两个operand都真实量化、零块scale、scale布局、shape错误，以及E=2/top_k=1/shared1/H=I=128的路由、shared、gate/up和BF16 roundtrip。另一个是独立扩展build目录的mock fixture。它们没有用GPU初始化真实E256模型，不是FP8精度证书。

## 可证伪的精度假设

保留E=256、top_k=8、n_shared=1、H=4096、I=2048及完整reference routing。T=17；seeds 42/123/456；使用`numeric_stress_cases`生成的nominal、small_hidden（input[0]×1e-2）、large_hidden（input[0]×8）。仅缩放input，不缩放int64 expert IDs或softmax expert weights。

- 每个operand最后维每128元素独立absmax/448；全零块scale=1，其他quantized代码限制于[-448,448]；`torch.float8_e4m3fn`编码；保留FP32 scale。
- 对encode后的两个FP8 operand分别`.float()`，逐128块FP32 matmul，随后乘各自scale并累加。不是未量化activation再乘scale，也不是只量化weight。
- 第一段gate/up各自BF16 round-trip，FP32 SiLU*up，再写BF16等价hidden；第二段只量化这一BF16等价hidden。
- 使用实际`check_correctness`和各case的atol/rtol，记录max_abs、max_excess、bad_elements、finite和原始message。
- 任一case失败即淘汰这一特定“128块、E4M3、该模拟语义”的路线，不改变容差、不删除重精度case、不改选seed，也不宣称另一个量化格式可行。
- GPU模拟开始时间与C010 memcheck/配对错开，避免同设备工作交叠；但这不是性能实验，即使串行也不提供频率或speedup证书。

## 晋级边界

全部9个模拟case通过，才足以另开native FP8 descriptor/layout/空组/异构组/生命周期验证。仍需独立小规模接口真值、完整原始54组合、9项route/state audit、冻结_sha配对和官方六档评测。模拟的FP32 block matmul没有CUTLASS blockwise accumulation尺度布局、tensor core吞吐或权重一次量化成本，因此不能估计native kernel速度。

C008 full-official 0.0953仍是已验证最佳；几何平均目标严格大于0.1440、强目标严格大于0.1500。没有官方FP8结果时，不向官方轨迹添加FP8点。未获取锁频、Nsight Compute或sanitizer特权；本次可运行的memcheck只是相应用户态工具结果，不外推为NCU counters或连续频率验收。
