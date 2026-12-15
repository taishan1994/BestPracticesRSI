# R021：补齐fragment iterator一元BF16访问并验证C008

R020已真实nvcc失败，唯一新但不是级联的概念性错误为内部`FragmentMap`缺少`kElementsPerAccess`；后续错误类型中的`error-constant`与此对应。本run唯一计算源改动是在这个thread map添加`kElementsPerAccess=1`，即每两个完整gate/up输入的一对相邻浮点accumulator变成一个BF16 hidden store。不改变pair packing、SiLU数值链、mainloop shape或任何官方入口。

相同协议：GPU6 UUID、T=1/8192/1000/512、seed2026、共享reference state_dict、双方10 warmup、每轮15 samples、3轮AB/BA、每样本128MiB L2 flush、逐call前后SM/memory/event reasons。全整轮clock state一致才计算speedup；不能从不合格轮或当前构建时间推断性能。

为减少未改C004的构建等待，复用R020的比较build目录进行torch/CUDA增量构建；双方source hash和当前C008源码另行记录。原始R020 compare.log与.failed-source完整保留。该优化仅降低开发迭代开销，不是kernel优化或正式测试豁免。若Compiler/Nominal继续失败仍单独分类；首个真实四档配对结果之前不说C008通过或有分数。
