# C004：packed weights 局部结果与缓存检查

## 结论

C004 保持隔离候选，**没有替代生产 C001，也没有新官方分数**。生产/官方最佳仍为 C001 的六档几何平均 `peak_fraction=0.0908`。严格目标 >0.1440，强目标 0.1500；局部结果不是达标或完整验证。

## 启动和编译修复

1. 第一次 `paired-c002-c004/compare.log` 中 baseline 路径写成 `...GLM-5.3-Fused-MoE1/solution.py`，候选加载前 FileNotFoundError。没有测量数据。
2. 修正路径后的 `paired-c002-c004-corrected/compare.log` 中，唯一明确的 CUDA 编译错误是 `expert_dims is undefined`。该断言实际应比较 `expert_ids.sizes()`。修复这一标识符，不改动权重 math、tile 或计时。
3. `compile-fixed.log` 证明修复版扩展完成构建和加载，该阶段特意没有实例化 Model。最终 source hash 不能误用编译失败前的 a351b967。
4. 最终 CUDA SHA-256：`ce526950d55fb54a16212c5b19dfbd8ea0d21b7b86f93a449159e1b05551c826`；solution SHA-256：`1fb8b5ba9f1e417947b37ff0d5f94f70864164008b60c4b95acb0c0ee0283511`。实际 frozen hash 在 `fixed-source-sha256.txt` 和配对 JSON。

## C002 → C004（同 tile/schedule，只改变打包和 A 布局）

文件：`paired-c002-c004-corrected/compare-fixed.json` / `.log`。

两边都通过每个 T 的 shared diagnostic reference nominal 检查（atol=rtol=0.08）；两边实际 max_abs 相同。六轮全部 eligible，所有调用前后均为 SM 2422MHz、memory 12481MHz、event `0x0`，10 warmup、15 samples、3 rounds、交错 AB/BA、调用前 L2 flush，使用 CUDA event。

| T | C004 数值 max_abs | 三轮 speedup = C002 / C004 | 解释 |
| --- | ---: | --- | --- |
| 1 | 0.015625 | 0.993090, 0.964493, 0.975980 | 三轮均退化 |
| 512 | 0.03125 | 1.013770, 1.013606, 1.014019 | 一致约1.4%改善 |

这个比较不融合 C003 的 tile 改动，未预先假设 counter 已证明访存瓶颈。

## C001 → C004（直接生产基线）

文件：`paired-c001-c004/compare.json` / `summary.json`。

三 shape nominal 双方均通过；九轮全部 eligible，均为 SM 2422MHz、memory 12481MHz、event `0x0`，同样的 warmup/交错/flush/protocol。工具 SHA-256 `48e1cce0a696f44497279950b0e39f38f1358f28aa68169973ddce56ea4abff9`。

| T | 三轮 C001 ms（每轮 median） | 三轮 C004 ms（每轮 median） | speedup = C001 / C004 |
| --- | --- | --- | --- |
| 1 | 0.608832, 0.630816, 0.650240 | 0.622880, 0.655616, 0.628352 | 0.977447, 0.962173, 1.034834 |
| 512 | 9.051552, 9.142176, 9.128288 | 9.013248, 9.047776, 9.070144 | 1.004250, 1.010433, 1.006411 |
| 1000 | 9.473664, 9.456032, 9.430272 | 9.233088, 9.256800, 9.236672 | 1.026056, 1.021523, 1.020960 |

T=1 方向不稳定；T=512 仅小幅改善；T=1000 为一致约2%改善。因此只获得有限局部正信号，不能将两组 speedup 相乘，不推演三个未测大 shape 或官方六档几何平均。

## Packed-cache 正确性

新增 `benchmarks/tools/check_packed_cache.py`，实际 SHA-256 `f1550a664d37326f8ea6a89c9f76b1d833202106b81659147899c41cba0829d3`。

运行：`cache-contract/check.json` / `.log`，GPU6 UUID、T=1、无性能计时。每次都重新计算 GPU diagnostic reference：

- `initial_pack` 通过；
- 对原参数做原地修改后 repack，通过，且 key 确实改变；
- `load_state_dict` 成功后立即清空 cache，重新打包通过；
- 带错误 w1 shape 和缺失参数的 checkpoint 抛出预期 RuntimeError，`finally` 仍清空 cache，随后重打包通过；
- 同设备 `.cuda()` 触发 `_apply` 后清空 cache，重新打包通过。

五个 case 的 `max_abs` 都是 0.015625，`status=passed`。这不是完整54组合，也不证明绕过 PyTorch version counter 的外部裸指针修改会被发现。`_apply` 实测为同设备 CUDA 调用，不扩展为任意 dtype/device 场景。

## 决策和边界

- C004 预处理只在第一次 forward/warmup 执行；原始 `state_dict` 参数形状不改变，每次输出独立分配，后续 forward 保留完整路由、gather、两次 GEMM、SiLU/down/combine。
- 新增缓存正确性是必要条件，不替代未修改的官方完整 correctness、独立 audit 和原始六档 benchmark。
- 在另开 R004 检验 large-token tile 后，再决定值得官评的候选。若选择 packing 与 tile 的组合，必须另行隔离实现并重新做 correctness 与同频配对，不能假设收益相乘。
- 时钟括号是取样观测，不是锁频或连续频率认证。未修改 NVML 权限。pending 的硬件稳态/压力验收仍然存在。
