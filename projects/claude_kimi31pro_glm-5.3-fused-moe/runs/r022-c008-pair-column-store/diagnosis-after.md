# R022 after：四档nominal与pair/cache检查通过，局部长shape获益

## 实际产物与判定

本run使用source-and-tool-sha256.txt所列精确源码：candidate CUDA为`741d2bd737a855741c5edf072c58032020b5432becfc6df8343de8924d6a36ae`，solution为`245c02e128a70929003584698d1fd34066e3964723d27cdd90d3d9e2e06d2aa9`。C004父CUDA和solution hash保持`ce526950d55fb54a16212c5b19dfbd8ea0d21b7b86f93a449159e1b05551c826`与`1fb8b5ba9f1e417947b37ff0d5f94f70864164008b60c4b95acb0c0ee0283511`。

T=1/8192/1000/512真实nominal全部通过，候选与基线的max_abs/max_excess各自完全相同，T=1均为0.015625，其余三档均为0.03125。前一个run的NaN不再出现；对半宽输出地址的修复得到真实GPU输出支持。这里是四档diagnostic GPU reference，不替代54组合official CPU reference。

每档3轮均有2轮满足完整clock bracket。T=1 speedup为0.986299×、0.949658×；T=8192为1.036528×、1.037155×；T=1000为1.011988×、1.010572×；T=512为1.003835×、1.001480×。对应有效轮的baseline/candidate median（ms）：
- T=1：0.619680/0.628288；0.639872/0.673792。
- T=8192：14.223552/13.722304；14.259168/13.748352。
- T=1000：9.224768/9.115488；9.216064/9.119648。
- T=512：9.080000/9.045312；9.029792/9.016448。

不合格轮保留在compare.json。T=1的无效轮含2272/2280 MHz混合；T=8192混入2265 MHz/0x400与2287 MHz/0x4、0x400；T=1000混入2302 MHz；T=512混入2310 MHz及0x0。有效轮的所有pre/post状态仅为T=1/1000/512的2272/12481/0x400，T=8192的2265/12481/0x400。此筛选不证明计时窗口内频率连续不变。T=1原始samples分布较宽，不对退化给出精确定因。

## packed layout与state cache

`--interleaved-w1`检查通过，仍然没有计时：initial pack、in-place weight change、successful/failed load及_apply共5项correctness行为检查通过，并验证cache invalidation/clear标记。routed/shared的interleaved W1物理地址检查共150例，覆盖首尾expert、gate/up pair、K边界。CPU 7项测试包含地址覆盖、旧步长反例及launcher，全部OK。这不是完整route audit、54组合或官方成绩。

## 后续闭环

融合假设具备长shape局部正收益证据，但未知T=4096/4127，小shape也需更多样本。沿用同一精确候选启动R023的六档5轮严格配对。没有在本轮宣称官方peak_fraction、DRAM字节节省或完整稳态。尚无NCU counter，通信不适用；不能从逻辑中间张量流量推导实际occupancy或MFU。只有真实完整门禁与原始benchmark能决定是否产生新官方点。
