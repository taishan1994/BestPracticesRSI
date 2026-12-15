# R029：仅权重 signed INT8、激活 BF16 的独立数值预检

## 范围与父代

R026已拒绝128-block E4M3双operand方案，R028已拒绝128-block signed INT8双operand方案。本任务不重跑、不改写这两项结论，而是提出不同假设：**只把权重存为signed INT8并反量化到BF16，激活保持原始BF16**，再以BF16乘积/FP32累加模拟。两个父脚本必须保持冻结SHA：`fp8_numerics.py`为`0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914`，`int8_numerics.py`为`019d35e788869021feaa413fcee49623be9a8beba362623817976305865323b4`。

权重存储粒度仍是每行/每token最后K维每128元素一个FP32 scale。W1/W2、routed/shared都实际量化为`torch.int8`，再由`int8 -> FP32 -> BF16`反量化；激活不量化。模拟的matmul为BF16可精确表示operand的FP32乘积与FP32累加，代表BF16 tensor-core的输入/累加语义（reduction顺序未在硬件执行）。reference路由、top-k权重、shared expert、gate/up切分、gate/up分别BF16 round-trip、FP32 `SiLU*up`、hidden BF16 round-trip、最终输出BF16保持与R026/R028相同。

## 可反驳假设

R028双operand INT8的大误差可能主要由激活量化贡献，而非权重编码本身；毕竟其权重round-trip最大误差仅约`4.88e-4`至`5.28e-4`。若该判断成立，则仅权重量化、激活保持BF16时，T=17、seeds 42/123/456与nominal/small_hidden/large_hidden九组合应全部满足原容差。

这是数值假设，不是结论。它不声称native kernel可高效实现，也不声称权重流量减半会转化为性能；这些都需要后续独立证据。若九case仍失败，则停止这一具体“权重INT8+BF16激活”方案，不通过调容差、删除seed或只保留成功case绕过。

## 硬门禁

- 先通过纯CPU测试：INT8编码/FP32 scale类型、BF16反量化数学、输入不变性、激活路径不调用量化、真实stress/tolerance九次迭代的mock main fixture、部分或错序seed拒绝。
- 使用物理GPU6 UUID，同一串行队列。GPU数值作业固定tokens=17和seeds=[42,123,456]，真实case解析必须精确为三个名字；执行后必须恰有九条case records。
- 原atol/rtol不变。任一case失败即停止这一具体权重INT8方案，不启动native探针，不创建C011，不改容差，不筛case，不将有限输出当成正确性通过。
- 不运行记时对照，不宣称BF16 tensor核心吞吐、权重带宽或任何加速。没有完整54组合、独立9项audit、native memcheck与官方六shape benchmark时，不允许产生候选官方分数或trajectory点。
- 不读取其他模型kernel/solution/trace/transcript，不提权、不锁频、不commit/push、不向外部服务发布项目数据。

## 若预检通过后的未决技术问题

native路线必须在每次forward把INT8权重反量化到BF16后才能用BF16 MMA，而不是把INT8直接送入tensor core。需要证明：K维128 block的FP32 scale在SMEM/寄存器中的放置、routed/shared与零组的device metadata、W1固定`[2I,H]`与W2固定`[H,I]`的物理布局、W1 gate/up交织、每expert route count、反量化与MMA流水线的正确同步、workspace/lifetime与memcheck。若反量化开销吞掉权重带宽收益，或无法在现有SM80 BF16 MMA路径中保持正确布局，必须停止，而不是把理论字节数当作已获速度。

当前完整官方最佳仍为C010的0.0967；未严格超过0.1440或0.1500。本任务的模拟通过与否不改变这个分数。
