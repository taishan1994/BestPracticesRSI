# R028：128-block signed INT8数值预检（独立新假设）

## 范围与父代

R026已拒绝128-block E4M3，在完成真实九case后发现3个small_hidden通过、另外6个case失败，native E4M3探针没有运行。本任务不是重跑或修改那一结论，而是换成不同编码：`torch.int8`的有符号整数域[-127,127]，每行/每token的最后K维每128元素一个FP32 scale。新的driver重用R026冻结helper的block matmul、case解析和官方tolerance/check连接，父脚本哈希必须仍为`0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914`。weight/activation两处都必须实际量化为INT8，native实现没有被本预检实现或证实。

保留R026模拟的显式同一算法父代：reference路由、top-k权重、shared expert、W1的gate/up切分、分别对gate/up做BF16 round-trip、FP32 SiLU*up、hidden的BF16 round-trip及最终输出BF16 round-trip。除量化的编码格式、rounding及INT8输入类型检查外，不改变stress输入、seed、tolerance或参考模型。父source/reference SHA与实际输入都会保存，输出防覆盖并原子落盘。

## 可反驳假设

在相同的128 reduction元素独立scale粒度下，signed INT8的最多127级正值编码可能改善E4M3在低尾数精度下的端值误差，使T=17、seeds 42/123/456与nominal/small_hidden/large_hidden九组合全部满足原容差。

这只是数值假设，不是结论。每block两个整数域乘积的数学绝对值上界为`127*127*128 = 2,064,512`，该整数和适合INT32 accumulator，也在FP32完全精确整数和的范围内；但这里实际执行的是`torch.int8 -> float32 -> FP32 mm -> FP32 scale组合`，不是INT32 tensor-core实例。即使九case全部通过，之后仍需从本机CUTLASS源码找到真正可实现per-block FP32 scale的grouped INT8 tensor-op构造，另做编译、真值、生命周期、memcheck和频率配对。若只能做整块K尺度的普通INT8 GEMM或需要大得不可接受的中间partial-K，不得沿用它当成本预清的原生实现。

## 硬门禁

- 先通过纯CPU测试：零块scale、两operand类型、逐行scale、输入不变性、真实stress/tolerance九次迭代的mock main fixture、以及小MoE路由/SiLU数值真值。
- 使用物理GPU6 UUID，同一串行队列。GPU数值作业固定tokens=17和seeds=[42,123,456]，拒绝任意缩减的seed列表；真实case解析必须精确为三个名字。执行后必须恰有九条case records。
- 原atol/rtol不变。任一case失败即停止这一具体128-block signed INT8方案，不启动native探针，不创建C011，不改容差，不筛case，不将有限输出当成正确性通过。
- 不运行记时对照，不宣称INT8 tensor核心可用或加速。没有完整54组合、独立9项audit、native memcheck与官方六shape benchmark时，不允许产生候选官方分数或trajectory点。
- 不读取其他模型kernel/solution/trace/transcript，不提权、不锁频、不commit/push、不向外部服务发布项目数据。源码审查和编译均不得冒充运行证据。

## 若预检通过后的未决技术问题

真实grouped实现必须考虑G约257、异构每expert route count（包括零组）、固定W1 M=4096,K=4096及W2 M=4096,K=2048、A row-major B column-major的物理对应、每token/每weight-row独立scale、device侧问题描述与workspace生命周期、以及INT32 block accumulator如何转换为FP32并累加。INT8不是把既有FP8模板中两个dtype字符串替换掉；若本机模板不支持这一缩放组合，就需要明确停止，而不是借一个不同算法的分数冒充本预检结果。

当前完整官方最佳仍为C010的0.0967；未严格超过0.1440或0.1500。本任务的模拟通过与否不改变这个分数。
