# R034 结论：1.201 B/weight 的 W1 半残差分配

## 结果

`scaling-screen-v1.json`（3 modes × 3 seeds × 4 tokens = 36 条，`status=completed`，exit 1）：

| 模式 | W1 | W2 | 字节 | 通过 | 失败 case | 总 bad | 最大 max_excess |
|---|---|---|---|---|---|---|---|
| control C | high | full | 7,767,851,008（1.201038） | 5/12 | 7 | 14 | +0.14219 |
| gate8/up12 | gate 8-bit, up 12-bit | high | 7,767,851,008（1.201038） | 3/12 | 9 | 18 | +0.38184 |
| gate12/up8 | gate 12-bit, up 8-bit | high | 7,767,851,008（1.201038） | 4/12 | 8 | 22 | +0.23438 |

- control C 精确复现 R033：7 失败、14 bad、`max_excess=+0.14219`，环境一致。
- 两种半残差分配都比 C 更差：失败 8–9 条，`max_excess` 最高 +0.382。把 W2 从 full 降到 high 的损失大于把 W1 一半升到 12-bit 的收益。
- 所有记录 `finite=true`；失败是真实容差超限。

## 判定

- 按 R034 预声明，H1/H2 均否证。固定 gate/up 半残差在 1.201038 B/weight 不足。
- W1 的 8-bit 误差不能靠“只给一半 gate 或 up 加残差、同时把 W2 降为 high”来抵消；W2 的精度对 large_hidden 尾部更关键。
- 下一步不再测试固定半残差；改为在 1.28–1.45 B/weight 区间直接扫描残余位数：W1 3-bit、W2 2-bit 等整矩阵均匀分配。若连 W1 4-bit + W2 2-bit 都失败，则低字节残差方案整体停止。
