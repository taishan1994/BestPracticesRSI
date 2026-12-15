# R027：C010单变量lda修复的局部闭环

## 候选与源码冻结

C010从失败C009复制，唯一算法变化在`moe_fused_silu.cu:323`：权重A的leading dimension由`route_count`修正为固定4096。route_count仍位于problem N，M仍为4096；第二段reduction K=2048。MMA、交织权重、epliogue中的逐gate/up BF16 round-trip、FP32 SiLU*up、输入gather和hidden逻辑继承父候选。冻结C008及C009未修改。

C010 CUDA sha256=`e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296`；solution sha256=`2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2`。C008冻结CUDA sha256仍为`741d2bd737a855741c5edf072c58032020b5432becfc6df8343de8924d6a36ae`。`source-verification.log`保存工具及两份冻结哈希。

## 从故障到单独的参数修复

R025独立调试副本的memcheck在第一段grouped GEMM中报告16-byte misaligned global read。错误lda每route改变，权重`[K,4096]`二维矩阵的行/leading dimension却不能随route改变，C008则明确传入4096。C010只检验这一项；零组行为没有被假定是先前故障根因，而是通过后续shape与memcheck单独检查。

## 预检结果

- 首次`nominal.json`真实完成T=1第一次forward：max_abs=0.015625、max_excess=-0.0741906687617302、finite=true、passed=true。之后诊断脚本因为`json.dumps(record, flush=True)`类型错误exit 1，不能把它解释为kernel失败，也不能称为六shape通过。
- 只修正诊断工具的print调用，compiled C010源码不变。`nominal-v2.json`在seed2026、T=1/17/512/1000/4096/8192上每shape三次forward共18次全部通过，max_abs依次为0.015625、0.0234375及四个0.03125，全部finite=true。launcher exit 0。
- 同一C010在memcheck下对每个shape各做一次forward：所有数值记录通过，原文`ERROR SUMMARY: 0 errors`，launcher exit 0。memcheck不做race/leak或性能证明。
- 局部预检不包含small_hidden/large_hidden，不包含全部official seeds，不替代完整54组合及独立9项route/state audit。

## 独立构建的严格诊断配对

基线C008与C010分别使用`build-paired/baseline`和`build-paired/candidate`，不是R025的共享leaf object build。比较JSON保存两个目录、脚本sha及双份source hashes。物理GPU6 UUID mask；同一reference初始化及严格state_dict，每个shape相同inputs；每模型10 warmup，15 samples，每样本128 MiB L2 flush；AB/BA交错，五轮。CUDA events逐调用计时，前后查询SM clock、memory clock、event reasons。整轮所有括号状态完全一致才允许speedup；没有锁频权限，括号也不证明整个计时窗口内频率连续不变。

| T | 有效轮/5 | 合格轮speedup范围 | 合格轮几何平均 |
|---:|---:|---:|---:|
|4096|4|1.003837–1.005596|1.004803|
|4127|4|1.005512–1.006939|1.006302|
|1|5|1.165608–1.229876|1.210634|
|8192|4|1.004701–1.005682|1.005262|
|512|5|1.010037–1.017723|1.013265|
|1000|5|1.007638–1.012455|1.010325|

六shape的`eligible_rounds`均为4或5，所有有效轮speedup都大于1。`paired-summary.json`重算这些有效轮的逐shape几何平均及六shape平均1.0392361564277015，前者/后者都是诊断比值，不是官方TFLOP/s几何平均，也不用于宣称达到0.1440/0.1500。三个大shape各有一轮频率/event state不一致而保留原始数据但排除speedup；不是通过剔除慢样本改善结果。

## 五方向闭环

- **计算**：继承C008两段tensor-op和fused pair epilogue，本轮未改变计算精度或MMA。之前C009的错误不是低精度或不支持SM120，而是权重leading dimension不正确。局部六shape nominal及18次重复forward证明需要继续完整门禁，而非重新发明MMA。
- **访存/布局**：device `lda=4096`物理对齐16-byte权重访问；route_count继续作为N。memcheck六个shape报告0 errors。packed权重、输入隐式column-major方向以及hidden shape没有被新算法更改。尚无DRAM/sector counters，不能画硬件流量上界。
- **调度/launch**：metadata在device生成，`sufficient()`给出无参占用波次上界；T=1合格轮1.1656–1.2299，支持减少host间隔的可证伪假设。但device metadata和grid选择仍是一个组合候选，这组数据不能分配components贡献或大shape occupancy收益。
- **重叠**：依旧同一stream依赖链；没有宣称多stream overlap。去掉forward中的counts D2H及stream同步使host不必等待，不证明GEMM/kernel重叠。
- **通信**：无跨卡通信。相比C008每forward的counts D2H及两段共18次metadata数组H2D被device生成取代。收益必须以合格配对为证，不以launch数量或减少调用计数代替执行时间。

## 决策边界

C010局部结果足以进入同一sha的完整官方54组合、9项audit、六档benchmark；当前正式启动，尚未产生result.json或新的官方分数。C008官方0.0953仍是完整门禁最佳，C010官方轨迹点需等真实结果。即使完整门禁通过，仍须分别检查严格大于0.1440与强目标0.1500。

FP8的数值模拟和小型native接口探针为独立工作，不改这轮冻结C010。没有NCU、连续时钟窗口、锁频或多档稳态硬件验收，不能过度解释配对幅度。
