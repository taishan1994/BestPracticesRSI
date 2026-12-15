# R046 shape-contract失败及修正

`unit-v2.log` 的真实结果为exit 1，53.481s完成1项测试，但断言在第53行pack shape处失败：
实际 `(256,512,256,8,4,2,2)`，接口要求 `(256,512,256,32,4)`。
完整permute/contiguous的**物理值顺序**已做，但返回仍是7-dim tensor。测试在forward前退出，
所以没有运行MMA数值、完整stress、5轮配对或任何速度样本，不能登记H18失败/通过。

修正不改变坐标或数值：先按 `[n,p,half,inner]` contiguous，再reshape `[E/1,M/8,K/16,32,4]`
返回。该reshape是在连续buffer上的view，无额外逻辑work或dtype转换。forward validator需要
这个5-dim contract，单元测试随后会逐lane对比B fragment并检查hidden/down/combine。

版本2对象及原始log已原样保留，参见 `unit-v2-result.json`。资源只有编译范围事实：
W1 REG38、W2 REG40、combine REG37/SHARED1056，STACK/LOCAL均0；没有数值或性能含义。
版本2未真正launch MMA，故其resource record不能标为有效kernel执行证明。
版本3用独立extension/build/log，不得覆盖这些证据。本轮没有改官方容差、输入或晋級门限。
