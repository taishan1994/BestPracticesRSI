# R056 / H28 预登记：保留原 W1 并行的 cooperative 四阶段映射

## 直接证据与区别

R055 已完成真实 unit、18/18 H20 数值和 150 个 timing samples；4/5 同频轮有效，median C010=0.417279988527298 ms，R055=0.3778560012578964 ms，时间比 0.9055215003035726。两个速度门限均失败。其静态 fused 对象 44 registers、理论 5 CTA/SM、576 physical CTAs，且每个 CTA 串行做两个 W1 virtual tile。不是把不同 timing 窗口的数字当成 R054→R055 的严格收益。

H28 不使用 R055 的“576 CTA × 两 half 串行”映射。使用 **1128 physical CTAs × 256 threads**，W1 仍覆盖原 `[576,2,1]` 共 1152 个 virtual tiles：`tile = blockIdx.x; tile < 1152; tile += 1128`，其中仅 24 个 CTA 再做第二个 tile。`block_x=tile%576`、`block_y=tile/576` 保存原 tile 坐标、内存布局、K32 pair128 和单 FP32 accumulator 链。第一条真实 grid.sync 后 9 个 route 做 fixed-order finish；第二条后 block 0..575 各做一个原 W2 tile；第三条后仅 block 0 做 shared-first、随后 8 routed 的 combine。

目标是保持原 W1 并行 CTA 资源条件，再测量在单个真实 cooperative kernel 中减少三次独立 launch 的结果。不把“更大的 grid”或“少三个 launch”当成先验微秒收益。

## 独立预登记门限

- 新 canonical、driver 和 unit；R055 source/object/raw timing 不改。W1 pair128 `[E,K/32,N/8,32,2,4]`、W2 `[E,N/8,K/16,32,4]`、405504 B workspace、pack/host validation 及动态 routing 不变，不增加 counter、atomic reduction、memset、量化或缓存。
- **必须**真实 `cudaLaunchCooperativeKernel` 和当前 stream，三处真实 `grid.sync()`，不能提前 return 或退回旧四 kernel 伪作 H28。没有分支能绕过全局依赖。
- 编译目标 SM120，fused **<=40 registers**，CUDA API 理论 **>=6 CTA/SM**，device cooperative=1，`SM_count * theoretical_blocks_per_sm >=1128`。理论资源不是实测 active occupancy。全 kernel stack/local=0。
- 真实 fused SASS 必须只有一个 W1 loop body 和一个 W2 body，合计八条 BF16 HMMA，W1 是四条原序单 FP32 链并有两条 128-bit B loads，W2 四条原序单链 HMMA。必须检测 uniform 和普通 predicate 回边，不能重复 R055 首版 parser 错误。
- 必须保留 partial/hidden/down/output store 与三条 grid-wide memory/execution 边界。cobjdump 的 SHARED 为 reserved-inclusive；runtime 的显式 route-weight shared 应为 32 B，二者不混为同一个数。若存在实际额外 spill 或局部对象，停止而不修改门限。
- 若资源/cooperative/SASS 门限失败，0 unit、0 正式数值、0 timing；保留对象和日志。不能为了通过改写 reference、correctness、stress、tolerance 或 timing。

## unit、正式 protocol 与晋级

沿用成功 R055 unit 的全部 true partial、hidden/down/output、动态及重复 expert、K2032/K2048、non-origin、packed layout、16 B 对齐拒绝、workspace poison、16 次 deterministic bitwise equal 和独立返回 storage；改 input、改 expert-id 后重新与独立 reference 比较。一个 test、无 skip；先检查新 resource probe，不应执行旧对象。

unit 通过后用独立 build-probe/build-c010 和新的输出文件执行原 H20：seeds 42/123/456，nominal/small_hidden/large_hidden，两实现 18 条，全 finite、bad_elements=0；seed 2026 五轮 AB/BA，每实现每轮 10 warmup+15 samples，每 sample 前 128 MiB L2 flush，CUDA event median，至少 3 个有效同频配对轮。保存所有 150 samples，不挑样本、不删无效轮。晋级仍要求 **median(R056/C010)<=0.90 且 median(R056)<=0.350 ms**。

即使通过仍只是 T=1 diagnostic。必须完成生产 identity/version/`_apply`/`load_state_dict`/workspace/stream、native54、memcheck、9 audits 和独立官方六 shape，才能评估是否增加官方点。官方真实轨迹仍只有 C001=0.0908、C004=0.0939、C008=0.0953、C010=0.0967；目标严格 `>0.1440`，强目标严格 `>0.1500`。

`knowledge_uses=[]`，不使用其他模型或网站上的优化 trace。没有硬件 counter 就不写 DRAM、stall、cache hit、MFU 或 active occupancy utilization；逻辑权重 bytes/s 不是实测带宽。不 commit、不 push，不覆盖原始失败证据。
