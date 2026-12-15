# R025：C009配对与独立前向失败，尚无速度结论

## 原始失败与隔离证据

冻结C008 CUDA哈希`741d2bd737a855741c5edf072c58032020b5432becfc6df8343de8924d6a36ae`、C009 CUDA哈希`759675949dee6e892d6a2c36aed740d51b70a8651d54450a96acf835157c4274`。本报告写时两份冻结源码未被修改。

- 原六档配对在第一个shape T=4096的baseline调用处报告`CUDA error: misaligned address`，launcher真实exit 1，未生成`compare.json`。CUDA错误可能异步上报，不能由该栈判断故障内核。日志与退出记录原样保留。
- 首次独立C009 smoke没有执行CUDA：`KERNELBENCH_BUILD_DIR`指向尚未创建的目录，PyTorch在创建`lock`时exit 1。这个预检错误不能算作正确性或性能结果。
- 使用已创建的独立构建目录、`CUDA_LAUNCH_BLOCKING=1`重试，C009在**第一次前向**返回`RuntimeError: CUTLASS grouped GEMM failed with status 7`。公开`base_grouped.h`表明该路径的run在`cudaGetLastError()`非成功时统一返回这一`kErrorInternal`，不是某种合法M校验结论。
- C008在另一独立进程、独立构建目录、同样T=4096、seed2026、同步模式下通过原始`smoke_moe.py` nominal，max_abs=0.03125、mean_abs=0.002641919534653425、finite=true。它的完整官方54组合与9项audit证据在R024，独立smoke不代替完整门禁。

## 同进程构建诊断

两个Python模块名称不同，但原配对共享`build/moe_fused_silu.cuda.o`，`.ninja_log`明确记录同一中间文件名先链接C008，随后被C009覆盖。两个已加载`.so`仍分别存在，因此不能据此宣称二进制错误已经发生；但是共享中间文件让来源追溯与同进程交互更复杂。

`compare_moe.py`已改为在两个显式子目录构建并临时设置/恢复环境，各次导入的目录保存在将来的比较JSON中。`isolate_forward.py`自动创建独立build，记录每份源码哈希和带序号的forward/synchronize结果，不做计时。4项CPU单元测试覆盖独立目录/环境恢复、两个operand真实量化、scale布局、零块和shape错误，真实日志4项通过，不等价于CUDA运行验证。

原型`prototypes/c009-device-groups-debug`是带逐kernel synchronize检查的新调试副本，有自己的扩展名，不修改C008或C009，不晋级为候选。`debug-t1.log`显示count_routes、prepare_metadata、gather_scatter及prepare_groups_first均通过同步检查；进入第一段grouped GEMM后返回status 7。

`compute-sanitizer --tool memcheck --error-exitcode=99`的真实exit 99日志直接报告`grouped_gemm<false>`内16-byte `Invalid __global__ read`，地址以`...22`、`...32`、`...42`结尾并落在8 GiB权重allocation内；这是已测到的misaligned读取，不是对status 7的猜测。C009在`moe_fused_silu.cu:321`令`lda=route_count`；C008在`:442`及`:450`都把`GemmCoord`的首维4096作为权重leading dimension传入，而不把route count作为权重lda。packed `[K,4096]`权重需要的A leading dimension固定为4096；route_count是problem N。这个参数错误与BF16元素地址和16-byte vector load要求一致。

为了单独检验这一矛盾，另建C010，只将上述权重`lda`改为4096，C009保持不变；验证记录单独归入R027。不得由此追溯宣称C009曾经可运行或获得速度收益。

## 五方向闭环与晋级

- 计算：两段MMA及C008 pair epilogue无变化。C009独立nominal没有通过，没有54组合或9项audit结果，不得据C008通过推断C009正确。
- 访存/布局：计划只将group problem/weights/input/output/strides从host生成改为设备生成。保存所有257组包含零count，实际剪枝、空组调度与有效指针行为仍未验证。
- 调度/launch：`sufficient()`无参占用波次是C009不可分离的变化；本轮没有合格速度测量，也没有NCU counter或连续时钟证明，不能声称降低host gap或提升occupancy。
- overlap：仍为同一stream依赖链，逐kernel调试是故障定位，没有隐藏工作。
- 通信：没有跨卡通信，原18次H2D及D2H移除尚不构成性能或正确性证据。

**不晋级C009，不执行完整官评。** `misaligned address`与`status 7`之间可能包含启动同步差异的异步报告关系；在独立调试副本给出明确故障点前，二者不能互换解释。C008仍是仅用其R024真实官方0.0953描述的、已通过完整门禁但未达标的最佳候选。
