# R025：C009设备端grouped参数

## 证据与假设

C004在R007、seed42时间线的T=1 span为0.467785ms，两段GEMM合计约0.369895ms，另有约75–79us host/launch空隙。现有C008虽然采用device-only CUTLASS调度，但仍先把256个counts D2H并同步，再把每段GEMM的9组metadata H2D，共18次array H2D。该分析来自本项目同硬件时间线，不假定CPU wall-clock或GPU span等于官方event。

C009从R022/R023的同一C008复制，只改变路由到grouped参数的生成：新的`prepare_groups<Second>`设备kernel在prefix scan后，对每个expert写其count/weights/input/output/strides。全量257组保留，零count的routed group产生零tile；末尾shared group显式使用`m=T`、`offset=T*8`。CUTLASS device-only visitor在本机公开源码中直接读取device problem_sizes，且零tile不进工作量。启动块数由`sufficient()`的占用波次上界确定，原来则按D2H后的实际tiles取小，这是不可避免的调度变化，可能让很小的shape出现无益空块，必须实测。

两段MMA、C008 weight interleave、pair epilogue的BF16 round-trip和FP32 SiLU*up、gather/scatter及combine不变。没有减少真实FLOP或改变精度，没有CUDA graph、额外异步或锁频。

## 预检与待完成门禁

独立C009 nvcc预编译以物理GPU6的SM120 flags成功，未执行设备代码。CPU契约把新设备记录过滤零count后，与旧host地址逐项比较，覆盖首尾空专家、共享专家以及第二段不同K/输出宽度；该检查的错误与修复保留原始日志。C009将在新的paired build目录重新构建和真实nominal后，才以冻结source hash归属完整编译结果。

必须等R024官方C008门禁完整结束且通过，再以C008为父候选进行同reference state_dict、10 warmup、15 samples、128MiB L2 flush、AB/BA、至少三轮严格时钟配对的局部比较。不能与其他C008实验共用GPU6计时。若C009 correctness失败或无一致收益，不晋级54组合/audit/官方分数；不自动成为C008或C004的后继。

五个方向中，本轮只涉及host调度、launch与数据搬运，主计算/访存布局不变；通信、交叉流overlap不适用。没有NCU counters，故不声称已测occupancy、DRAM traffic、MBU或latency降低量。新launcher可能在child启动前写未完成metadata，结束再原子更新，不影响计时协议。

## 流程边界

没有读取或使用其他模型trace、同名其他项目候选或结果；代码依据为本机CUTLASS公开接口及本项目C004/C008实测。R020曾因为链接了正在运行、尚未生成的launcher metadata而被dashboard拒绝，已改为实际存在的pipeline.log并登记。启动时间与最终退出码分别如实保留。
