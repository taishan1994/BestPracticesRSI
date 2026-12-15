# R030：权重 INT8 + INT4 残差、激活 BF16 预检通过

## 最终实际结果

`simulation-v2.json` 为 `kind=int8_int4_weight_only_numeric_simulation_only`、`status=completed`、`passed=true`、`activation_quantized=false`、`native_status=not_run`。物理 GPU6 UUID 为 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，T=17，seeds 42/123/456，真实 case 严格为 nominal/small_hidden/large_hidden，共九条记录。脚本 SHA 为 `a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4`；父脚本 SHA：FP8 `0fb241dc1c535d3b6a1175a742450b03185e20ecea70815ab351cc9675ea8914`、INT8 `019d35e788869021feaa413fcee49623be9a8beba362623817976305865323b4`、weight-only `9368b206653bcc2ddaa170182ed39239f4badc6a0a0df49a54a0ebfc9003be20`；reference SHA `5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9`；stress module SHA `82be003ea4b2d1a9f4386038098687cabbd9a8ff689d82d67f4f2a50cf5aff27`。没有改变官方 case、输入缩放、atol/rtol 或 seed。

| seed | case | input_scale | 实测 max_abs | max_excess | bad_elements | 真实 passed |
|---:|---|---:|---:|---:|---:|:---:|
| 42 | nominal | 1.0 | 0.015625 | -0.0709302 | 0 | true |
| 42 | small_hidden | 0.01 | 1.90734863e-06 | -0.000499245 | 0 | true |
| 42 | large_hidden | 8.0 | 2.0 | -0.785547 | 0 | true |
| 123 | nominal | 1.0 | 0.015625 | -0.0712543 | 0 | true |
| 123 | small_hidden | 0.01 | 1.90734863e-06 | -0.000499019 | 0 | true |
| 123 | large_hidden | 8.0 | 1.0 | -0.814453 | 0 | true |
| 456 | nominal | 1.0 | 0.015625 | -0.0704199 | 0 | true |
| 456 | small_hidden | 0.01 | 1.90734863e-06 | -0.000499279 | 0 | true |
| 456 | large_hidden | 8.0 | 2.0 | -0.597656 | 0 | true |

容差保持 nominal `atol=0.08/rtol=0.08`、small_hidden `atol=0.0005/rtol=0.05`、large_hidden `atol=1.5/rtol=0.05`。large_hidden 的 max_abs 2.0 大于 atol 1.5，但对应元素同时受 rtol=0.05 覆盖；`max_excess` 为负值，说明按逐元素 atol+rtol 判定仍有约 0.60–0.81 的余量，不是临界舍入。九条 `finite` 均为 true，`check_correctness` 九次均返回 pass。

权重诊断在三个 seed 上的 W1 routed FP32 round-trip 最大误差为 3.50145e-05、3.70741e-05、3.77595e-05，BF16 反量化后最大误差均为 6.10352e-05；这是设计的 `scale/28` 步长，比 R029 的约 5e-4 小约 14 倍。W2 routed 与 shared 同样分别量化，诊断已保存；routed zero_blocks 与 shared zero_blocks 均为 0。

## 通过只覆盖九 case 数值可行性

1. 本预检没有实现 INT4 packing。`low` 在模拟中仍用 `torch.int8` 容器，`logical_bytes_per_weight=1.53125` 只是 8+4 bit 加每 128 元素 FP32 scale 的算术值，不是实测流量。
2. 没有 native kernel、没有反量化到 BF16 的 SMEM/寄存器路径、没有 memcheck。不能用本结果声称权重带宽或速度收益。
3. 模拟仍以 FP32 精确乘积代表 BF16 tensor-core 输入/累加语义，reduction 顺序未在硬件执行。reference 的 FP32 计算与候选的 BF16 round-trip 差异仍在；additional 12-bit 权重量化只是把新增误差压到 BF16 舍入量级。
4. 没有完整 54 组合、9 项 audit、独立构建或官方六 shape；因此没有候选分数，也没有 trajectory 点。

## CPU 与 GPU 两次工具问题的区分

- `cpu-tests-v1.log` 的一个失败来自测试断言错误：样例 block 的最大元素 2.0 使 BF16 舍入误差（0.0015625）同时主导 INT8 与 INT8+INT4 的反量化结果，直接比较 BF16 后误差无法区分两种编码。改为比较 FP32 域 `max_abs_roundtrip_error` 后通过；原日志保留。
- `simulation-v1` 是整张量 FP32 临时副本导致的 CUDA OOM，不是数值失败。把量化改为 8192 block 一块的分块写预分配输出后，`cpu-tests-v4.log` 为 `Ran 4 tests in 0.090s`、`OK`，`simulation-v2.log.launcher.json` 为 started_at `2026-12-13T16:34:29.471131+00:00`、finished_at `2026-12-13T16:34:42.107703+00:00`、exit_code=0。
- CPU fixture 验证控制流：类型/shape/残差范围、BF16 反量化数学与输入不变性、模拟期间不调用激活量化、真实 main 的九次 case/tolerance 连线、部分/错序 seed 拒绝。它不是 GPU 数值或性能证据。

## 五向诊断闭环

- **计算**：12-bit 级权重编码的九 case 全部通过，且 large_hidden 仍有负 excess。没有做 W1/W2 或 gate/up 分项隔离，不能把余量归因于单一矩阵。
- **访存/布局**：逻辑字节从 2.0 降至约 1.531 B/weight，但未实现 nibble 解包，也没有任何 DRAM、sector、L2 或 SMEM 测量。不能把理论下降当成已获带宽。
- **调度**：T=17 只是固定预检规模；九个官方 shape 上量化误差、路由分布和分组粒度都会不同，必须重新做 54 组合 correctness。
- **重叠**：没有反量化与 MMA 的并发计时，不存在可报告的 overlap 收益。native 必须在每次 forward 内完成反量化，不能预先把全量 BF16 权重写回 DRAM。
- **通信/生命周期**：无跨卡；模拟同进程顺序使用 reference 与反量化权重，没有 native device metadata、workspace、descriptor 生命周期或 memcheck 证据。

## 下一步的边界

R030 通过只把一个具体编码从“数值不可行”提升为“九 case 数值可行”。它不授权官方分数。下一阶段若进入 native，必须先做一个可独立验证的原型：packed INT8+INT4 + per-128 FP32 scale 在每次 forward 内反量化到 BF16，再进入 BF16 MMA；同时证明 nibble 解包、scale 放置、W1 gate/up 交织布局、routed/shared/零组 metadata、路由计数、workspace/lifetime。native 原型还必须通过完整 54 组合 correctness、9 项 audit、独立构建、频率匹配诊断和六个官方 shape；若反量化 ALU 或额外 SMEM 往返吞掉带宽收益，必须停止并保留失败证据。

当前完整官方最佳仍为 C010 的 0.0967，严格大于 0.1440 与强目标 0.1500 均未达到。
