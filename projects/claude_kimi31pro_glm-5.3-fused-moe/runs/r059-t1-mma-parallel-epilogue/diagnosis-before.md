# R059 / H31 预登记：保持 GEMM，并行化两个 epilogue

父 R058 的完整 H20 结果为：18/18 数值通过，150 samples、4/5 同频轮；C010=0.4193280041217804 ms、candidate=0.3962880074977875 ms、ratio=0.9450549536460205，未达到 0.90/0.350 ms 双门限。父轮不作生产候选，且无 phase-local timing/counter。

## 瓶颈证据与边界

只使用源码可直接证明的映射：R058 的 W1 finish 仅 `blockIdx.x<9`，每线程循环 8 个 INTER 元素；combine 仅 `blockIdx.x==0`，每线程循环 16 个 HIDDEN 元素。其余 1128 个 resident CTAs 在相应 barrier 后不做这些输出。无法由此单独推断 phase 时间、stall、DRAM 或 active occupancy utilization；不拼接其他 timing 窗口来构造增益。

## 新假设 c

将 9×2048=18432 个独立 finish 元素映射到 **72 CTAs ×256 threads**，每线程恰好一个元素：`route=blockIdx.x/8`、`slice=blockIdx.x%8`、`col=slice*256+threadIdx.x`。将 4096 个独立 combine 元素映射到 **16 CTAs ×256 threads**，每线程恰好一个元素：`col=blockIdx.x*256+threadIdx.x`。各输出无写冲突，不改变任何算术数量。

保持 R058 两套完整 W1/W2、W1/W2 virtual grids、1128×256 cooperative launch、三条真实 grid.sync、临时 grid handle、partial/hidden/down workspace 626688 B、FP32 accum、BF16 rounding、SiLU×up、shared-first/routed 0..7 fixed route order、动态 IDs/weights、output storage 和所有输入校验不变。无减少真实计算、cache answer、量化、普通 launch fallback 或隐式 counter 初始化。

## 先决门限

冻结独立 canonical CUDA/driver/unit。host 审计穷举证明 finish 的 `(route,col)` 与 combine 的 `col` 完整唯一覆盖；原 GEMM/helper 数学和 H20 correctness/timing 执行区保持一致。真实 SM120 编译要求 fused <=40 registers、理论 >=6 CTA/SM、1128 grid fit、stack/local=0、declared shared 32 B/reserved-inclusive 1056 B、8 条 BF16 HMMA（W1/W2 各一个 closed FP32 chain）、两条 W1 128-bit load；独立核验 3 条 grid 协议、compiler DIV return、无 hidden grid op/early exit。

无 skip unit 除保留父轮 W1/W2 half partial、packed fragment 边界、动态 route、workspace poison 后 16 次 bitwise、fresh input/route 和独立 output storage 外，完整检查新映射的 finish/hidden/down/output 数值。任何失败原样保留，不把 host helper error 当 CUDA numeric failure，也不绕过静态门限运行 H20。

正式 H20：固定 UUID，在 CUDA import 前经 `run_logged.py --env` 绑定；seed42/123/456 三 stress、C010/candidate 共18条，全 finite/bad_elements=0；seed2026 五轮 AB/BA，每实现每轮10 warmup+15 CUDA-event samples，每 sample 前128 MiB flush。保留全部150 samples和所有clock边界，>=3有效同频轮，晋级仍为 **median(candidate/C010)<=0.90 且 median(candidate)<=0.350 ms**。

即使 H20 通过，也只是进入 production/native54/memcheck/9 audits/独立官方六shape的许可，不是官方点。`knowledge_uses=[]`；不使用其他模型或网站的优化 trace，不 commit/push，不删旧失败证据。
