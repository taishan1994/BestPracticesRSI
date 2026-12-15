# R022：修正半宽输出列步长并重新验证C008

上一run已编译通过，但真实T=1 nominal为NaN，未计时。公开iterator保留完整源channel delta，不能通过只调整初始地址完成2:1 pair reduction。本run保持fragment映射与数值链不变，iterator每次只遍历8行的一列，8个源channel的每一次跨列改为显式4个hidden元素的公开pointer offset。这样不牺牲row/pair-column边界predicate，也不需要private字段。

独立CPU覆盖按本机公开ThreadMap/iterator公式枚举四个warp、32 lanes、8 rows和8 pair columns，要求128×128原始输出对应128×64 hidden、全部位置恰好覆盖一次；反例是用未减半的8步长不能完整覆盖。CPU通过不等于GPU correctness，也不改变真实reference tolerance。

本轮沿用上一次的C004未改变增量build并重新编译C008。配对命令、GPU6 UUID、T=1/8192/1000/512、seed2026、10 warmup、15 samples×3 rounds、AB/BA、L2 flush和逐call clock brackets不变。首个T=1成功仍不是full gate，先用真实四档nominal与合格轮speedup决定是否值得54组合、audit、packed-cache及原始六档官评；只有后者产生新官方轨迹点。总目标严格大于0.1440，内部目标严格大于0.1500；C004目前官方分数为0.0939。
