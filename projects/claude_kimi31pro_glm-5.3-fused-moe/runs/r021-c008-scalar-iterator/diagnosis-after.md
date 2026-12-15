# R021 after：编译成功，T=1 nominal失败，未计时

这次候选扩展真正编译成功，运行到了reference输出判断。`paired-c004-c008/compare.json`保留baseline与candidate的同一T=1输入：C004 max_abs=0.015625通过，C008 `solution contains NaN`、max_abs/max_excess=NaN。没有official score、候选速度或完整四档配对结果。launcher退出1是nominal失败，不是nvcc失败。

## 定位

核对本机`predicated_tile_iterator.h`的公开`store()`后，发现pair epilogue只把初始channel地址除以2，却仍让iterator内部列迭代以源`ThreadMap::Delta::kColumn=8`前进；半宽输出实际应每跨8个源channel前进4个hidden元素。该确定的坐标错误让部分hidden未写，后面的second GEMM可读取未初始化值；它有产生NaN的机制，但本轮不据此宣称所有NaN的唯一原因已经排除。

下一轮把iterator的列iteration设为一（8完整rows/predicates不变），每次写8行的一列后显式`add_pointer_offset(4)`。这一修复不改变tensor core accumulator或权重布局。新增CPU tile覆盖测试要求128×128 pair输入tile恰好转成128×64半宽输出，旧8步长不能覆盖；仍需真实T=1与长shape验证输出和边界。失败源、compare.json及hash均已保留。
