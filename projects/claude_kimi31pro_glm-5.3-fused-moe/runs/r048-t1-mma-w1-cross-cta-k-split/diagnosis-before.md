# R048 / H20：W1 跨 CTA 分 K 与固定顺序 FP32 finish

## 边界与上一轮状态

- 本轮只针对 T=1、H=4096、I=2048 的 BF16 Fused MoE shape-isolated probe；不是候选 C011，不是 native54，也不是官方六-shape 成绩。
- 实际设备必须仍为 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，通过 CUDA import 前的 UUID mask 暴露唯一设备，再在进程内验证 UUID。不能仅凭 ordinal 推断设备。
- 上一 R047 已完成并登记失败：18 条数值通过，H19b 相对门限通过、绝对 0.350 ms 门限失败；`peak_fraction=null`。它不能冒充官方分数。
- 现有官方轨迹仍只有 C001=0.0908、C004=0.0939、C008=0.0953、C010=0.0967；最终仍需真实严格超过 0.1440，强目标严格超过 0.1500。
- 不使用网站或其他模型的优化 trace。本轮生成源只从本地 R047 源码和 unit 演化；没有使用新的外部知识卡时，Dashboard `knowledge_uses=[]`，不虚构使用记录。

## H20a：真实跨 CTA 分 K、数据映射与数值

W1 不再增加 warp 内的独立 accumulator。对同一路由和输出列组，启动两个 CTA：

1. `blockIdx.y=0` 处理 `K=[0,2048)`；`blockIdx.y=1` 处理 `K=[2048,4096)`。
2. `blockIdx.x=0..575` 保持原来的 9 个 route × `4096/64=64` 列；因此 W1 grid 为 `[576,2,1]`，每 CTA 256 threads / 8 warps，每 warp 仍沿 `m16n8k16` 每步处理 16-wide K tile。
3. 每 CTA 使用一条 FP32 accumulator 链；两个 CTA 分别输出完整 route/column range 的 FP32 `[2,9,4096]` partial，逻辑大小 `2*9*4096*4=294912 B`。其余 15 个 padding A 行仍为零，不能计为真实 token。
4. fragment pack 保持数值不变的 BF16 `[E/1,H/8,K/16,32,4]`；专家内仍用 `local_m/8`，不以含 route 的 `global_m/8` 错寻址。第二个 CTA 对 fragment 和 activation 都偏移 128 个 K tile/2048 个 BF16。两半并集正好覆盖原 K，两次访问不重不漏。
5. 新 `w1_finish` 用 9 blocks × 256 threads 完成全部 `9*2048` 个 SiLU·up 输出。对每列按 `low_half + high_half` 的固定顺序作 FP32 相加，然后执行 gate/up 各自的 BF16 round-trip，再执行 FP32 SiLU·up 和 BF16 hidden。不会改变官方 tolerance。
6. W2 仍为 K=2048 的逐 16-wide、单链、576 blocks；hidden 仍写入 workspace 的 BF16 half 区域；down 和九路 combine 的原有算式与路由加权顺序保留。额外 partial/finish 不能被省略或由旧结果替代。
7. 总 workspace 至少 `294912+36864+73728=405504 B`。partial、hidden、down offset 都以该布局明确计算，输出仍由每次调用独立分配。真实 expert IDs、route weights、动态输入和所有选中 BF16 权重均从实际参与计算的数据源读取。
8. 该 FP32 求和顺序与单 CTA 串行及 R047 的偶/奇双链不同，不承诺 bitwise equality。数值判断使用原 reference / tolerance，不能因 near-miss 放宽。

执行顺序：

- 先创建源码与 unit，检查独立 source/build/module，保存精确源码和对象 SHA256、resource 和完整 SASS；unit 必须实际运行且没有 skip，验证 fragment 坐标、动态路由、输入重算、输出 storage 和两半 partial 的真实边界。
- unit/静态对象检查通过后，seed 42、123、456 × nominal、small_hidden、large_hidden 各执行 C010/reference 和 R048/reference，共 **18 条**完整 T=1 probe 数值记录。必须全部 `passed && finite`，并保留实际误差、bad_elements 和 tolerance。
- 工程 `<0.002` unit 阈值只服务小输入诊断，不是官方 tolerance；unit 也不是 H20a 或任何官方分数。上述 18 条不是 native54。

## H20b：固定协议的计时与联合门槛

- 数值 18 条全部通过之后才启动正式计时。使用 seed 2026、同一实际 C010 packed BF16 数值来源、每实现每轮 10 warmup + 15 samples、每 sample 前 128 MiB L2 flush、CUDA event median，AB/BA 五轮。
- 每轮记录起止 SM/MEM clocks，只有边界完全相同才算有效配对；至少三组有效配对。记录全部配对和 **150 个原始 timing samples**，无效轮次也保留，不删除、不重采挑选。
- R048 time 必须包括 W1 两半、partial 读写、finish、W2、九路 combine 以及四次 kernel launch 的 forward 路径，不得只测 W1 或从局部 kernel 时间外推官方分数。
- 只有以下两项**同时**满足才通过：

  ```
  median(R048 time / baseline time) <= 0.90
  median(R048 time)                 <= 0.350 ms
  ```

- 不从实际 R047 median 或本轮先前样本重算 baseline 来放行，不把不同频率窗口拼接为收益。C010 仍是每个配对轮次的同进程基线。
- 逻辑选中权重字节仍 `452,984,832 B`；它除以时间不是 DRAM counter。NCU 未证明可用，不伪造带宽、stall、cache hit、occupancy utilization 或 MFU。

## 失败处理与晋级边界

- 任一真实执行 case 失败即 fail-fast，保留已生成的错误和数值记录；数值未通过不得做正式计时。
- H20b 任一门槛失败即本轮失败，不降低 0.350/0.90 门槛，不创建 C011，不添加官方轨迹点，仍完整保留源码、对象、原始 JSON/log、五向 diagnosis 和 evidence manifest。
- 即使 H20a/H20b 均通过，也必须另行实现可提升的生产候选、权重 identity/version mutation 与 stream/workspace 正确语义，再完成 native54、memcheck、9 audit 和独立官方六-shape 测量。probe gate 通过本身不产生官方分数。
- 若采用 NSYS，使用独立源/输出路径、NVTX/correlation 关联所有实际 kernel，并区分诊断频率窗口与正式配对。它不是 H20b 的替代品。

启动前源码审查修正：`source-audit-v1.json` 对应的生成草稿遗漏了 workspace 总量中的 partial 区域，但该版本没有编译、unit、forward 或 timing，原快照 `cuda-source-v1.cu` 保持不变。`repair-source-v2.py` 另行保存了 `source-audit-v2.json` 和 `cuda-source-v2.cu`，补入 `W1_PARTIAL_BYTES + GEMV_HIDDEN_BYTES + GEMV_DOWN_BYTES`，并添加总大小等于 405504 B 的编译期断言。后续 unit 和正式 probe 的 launcher 必须同时校验 canonical CUDA 与 v2 冻结副本，不能使用未修正的 v1。这是 GPU 执行前的源码纠错，不是 H20a/H20b 数值或性能失败。

本轮执行前没有实际的 R048 median、SASS 资源数值、硬件 counter 或官方 peak_fraction；这些只能由后续原始实验产生。
