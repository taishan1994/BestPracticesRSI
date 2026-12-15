# R057 / H29 预登记：W2 双 half-K 的 1128-CTA cooperative 映射

## R056 实际边界

R056 真实 1128-CTA、256-thread、三处 `grid.sync()` 对象数值 18/18 通过，150 samples、4 个同频有效轮；C010=0.41625599563121796 ms，R056=0.40140800178050995 ms，时间比 0.9643296576949186，预注册 `<=0.90 && <=0.350 ms` 联合门限失败。对象 40 registers、理论 6 CTA/SM、stack/local=0，但不冒充实测 active occupancy utilization 或硬件 DRAM 带宽。

R056 W2 在第二条 grid.sync 后由 `blockIdx.x<576` 各做一个 K=2048、64-output CTA tile，余 CTA 仅等待第三条 barrier。没有局部 phase 时间，不能据此把整个差距归因于 W2 或 assert 某批 SM 一定闲置。先以独立 placement microkernel 观察 576/1128 cooperative CTA 的实际 `%smid` 分布；该 microkernel 不含 GEMM，也不是正式 timing、硬件 counter 或生产对象。

## 新映射和必须保持的数学

1. 保留 R056 W1 `[576,2]`、pair128、unroll2、fixed-order finish、真实 `cudaLaunchCooperativeKernel`、1128×256、三处完整 grid.sync 和 pack/host validation。
2. W2 仍保留原 `[E,N/8,K/16,32,4]` BF16 权重布局和原 m16n8k16 BF16→FP32 MMA。保留 576 个 64-output route tile，各 tile 的 K=2048 **全部执行**。
3. 每个 W2 tile 改成 low `[0,1024)` 和 high `[1024,2048)` 两半。virtual tile 共 1152，physical CTA 按 `tile=blockIdx.x; tile<1152; tile+=1128` 映射；1104 个一块、24 个两块，必须完整唯一双射。
4. 两半分别产生真实 FP32 output pairs。workspace 从 W1 FP32 partial + BF16 hidden + BF16 down 改成 W1 partial + BF16 hidden + `[2,9,4096]` FP32 W2 partial：**626688 B**，没有任何额外初始化或 atomic reduction。
5. 第三条 barrier 后只由 CTA0 执行：每个 route 先 low FP32，再加 high FP32，再 BF16 round-trip 得到原 down slot；shared-first，然后按原 0..7 routed 顺序用 FP32 route weights 累加，最终 BF16 output。相对完整单 K 链的 rounding 点改变必须被完整官方 stress 检验，不修改 tolerance。
6. x、expert IDs、weights 和中间值不缓存；15 行 A zero padding 不计作真实 token。K top-k、E、shared 专家及真实权重读取均不减少。不使用其他模型或网站上的优化 trace。

## microprobe 和新对象预注册门限

- microprobe 独立 canonical、build 和原始 JSON；mask 固定 UUID，CUDA imports 前绑定。报告 576/1128 每组每个 physical CTA 的一次 `%smid`，以及实际 thread/block resources、每 SMID CTA 数直方图。它只证明这个 microkernel 的采样 placement，不是 hardware active-occupancy utilization。若 1128 不符合 launch capacity 或出现不合法 SMID，停止并分析，不启动正式 probe。
- 新 canonical CUDA、driver、unit 和 frozen 源；不修改 R056 源、对象、raw samples、manifest 或注册记录。真实 target SM120。
- 新 fused **<=40 registers**、理论 **>=6 CTA/SM**、stack/local=0、1128 cooperative grid fit=1；三处真实 grid membar/arrival/wait 协议，不能以普通 launch/repeat initialization/atomic tripwire 代替。
- 实际对象保留 W1 unroll2 四条、W2 unroll4 四条共八条 BF16 HMMA、各自完整单 FP32 accumulator 链、两条 W1 128-bit loads；W2 loop 起点/边界由 K half 决定，不能截短 K、删 MMA 或跳过 route。必须保留 W1 partial、hidden、两半 FP32 down partial、最终 output 的真实 store。
- 检查实际 W2 B pointer high-half 的 `64*128` BF16 偏移，input high-half 的 1024 BF16 偏移，以及 partial `[2,9,4096]` 坐标；source assertions 不能代替 SASS/unit/numerics。
- unit 一个 test、0 skip；增加两个 W2 K half 的真实 partial 坐标/非原点/边界、独立 reference、poison 后 16 次 deterministic bitwise 和 input/route 变化输出对比。不是只跑 packer 或 matrix alias。
- 门限失败不执行后续正式数值/计时；辅助脚本、对象、Kinematics source 和失败日志全部保留。

## 正式测量与晋级

沿用原 H20 driver 的正式 measurement/reference AST：seed 42/123/456，nominal/small_hidden/large_hidden，两实现完整 18 条，全 finite、bad_elements=0；seed 2026 五轮 AB/BA，每实现每轮 10 warmup+15 CUDA-event samples，每 sample 前 128 MiB L2 flush，至少三轮有效同频，保留全部 150 samples 和无效轮。

**H29 必须 median(R057/C010)<=0.90 且 median(R057)<=0.350 ms**，与 R056 完全相同，不降低任何门限。不能以逻辑 bytes/s、局部 microkernel、resource inspection 或 unit 推算官方 peak fraction。即使 H20 通过，T=1 仍不是晋级成绩；后续 production/native54/memcheck/9 audits/独立官方六 shape 缺一不可。

R057 `knowledge_uses=[]`。本轮采用自有 CUDA 结构改动，不调用知识库、不使用其他模型或网站优化 trace。不 commit、不 push、不删旧失败证据、不重跑 R056 选好窗口。
