# 协作 Decode 的实际启动核验

验收窗口可以直接从固定题目的 `shapes.py` 读取长度和步数，再从实际发射轨迹按窗口核对入口与次数。R183 复用已评分二进制，依次记录 32、16、16 步，三档均为每步一次启动。 [冻结窗口核验](../../projects/pro6000_KLD/runs/r183/launch-audit.json)

比较驻留设置时，可同时核对每个窗口的实际网格和线程块尺寸。同一编译产物可以改变请求值进行独立配对。对比编译选项时，再固定到两个版本都能使用的实际网格。R229 的 64 步单核回放在短中档为 376 块，长档为 564 块。 [实际发射几何](../../projects/pro6000_KLD/runs/r229/launch-audit.json)

需要证明整步只启动一次 kernel 时，先完成权重预打包和预热，再用 CUDA Profiler API 限定捕获区间。记录上下文、每档步数、kernel 名和实际数目，并保留原版核对和计时结果。GPU 工具窗口独立于正式性能测量。全流程的源码约束与运行时计数都要验证。

按上下文选择不同 CUDA 入口时，用有序 GPU 事件逐个核对复放窗口。KLD R135 的 2k 与 8k 窗口各 16 次完整 Decode，16k 窗口 16 次 BF16 分片专用完整 Decode。同一条请求跨过切换阈值时，另外核对连续步骤的状态与暂存约定。[R135 设备发射](../../projects/pro6000_KLD/runs/r135/profile.log) · [跨阈值三步](../../projects/pro6000_KLD/runs/r135/transition.json)

在无法按 kernel 名分解单次协作启动时，可用独立构建记录设备时间戳。把分派、同步、访存和跨阶段依赖保留在计时解释里。插桩用来排序热点，正式结果使用无插桩二进制。

KLD 的[启动证据](../../projects/pro6000_KLD/runs/r16/launch-count.csv)覆盖三档各 16 步，[阶段时间](../../projects/pro6000_KLD/runs/r18/phases.json)展示各段的独立诊断结果。

KLD R39 优化了路由共享内存路径，在实际候选二进制上重复核验。三个缓存长度各增长 16 个位置，Nsight 在捕获区间只记录 48 次同名整步 kernel。[R39 发射记录](../../projects/pro6000_KLD/runs/r39/profile.log)
