# R048 / H20 闭环诊断：跨 CTA 分 K 数值通过，联合速度门限失败

## 结论与证据范围

本轮执行的是 **T=1、H=4096、I=2048 的 shape-isolated probe**，不是 C011、native54、memcheck、9 audit 或官方六-shape 测量。实际设备固定为 `GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36`，SM120 / 188 SM。

- 最终 CUDA `cuda-source-v3.cu` SHA256 `823d117555f7d0b041426ffdfa957f8bb029538f66d86a3564322061eef2a67e`；driver `driver-source-v2.py` SHA256 `9812010f0669071a8acfd7d69b110f2988ac73bafb340f43354610cda3f2e567`。
- unit-v4 `.o` SHA256 `32b5bd8797601a2492c3041b42dc963bbb4ff0bc042d3f53119f374df976b86c`，正式 probe `.o` SHA256 `7a0c8b5b9b85cf95490980576cf132917132111d874f9b5c15a3de7d27a06442`。二者完整 SASS dump SHA256 同为 `003c7959aef268a5f6413b7262ec500c4ec55f055e000a5e129578845ed847ae`；只能说完整指令一致，不能说整个 `.o/.so` 逐字节相同。
- workspace 为 `405504 B`，包括 FP32 partial `294912 B`、BF16 hidden `36864 B`、BF16 down `73728 B`。所有选中权重、真实动态 expert IDs、shared expert、W1/W2、SiLU·up、down 和九路 route-weighted combine 均保留；15 行 zero padding 没有算作真实 token。
- H20a 的 **18/18** 条 C010/R048 对 Torch reference 数值记录全部 passed、finite、`bad_elements=0`。原 case tolerance 未改。R048 最大绝对误差分别为 nominal `0.015625`、small_hidden `1.9073486328125e-06`、large_hidden `2.0`。
- H20b **联合失败**：五组配对全部有效，边界时钟均为 `[2272,12481] MHz`，150 个 timing samples 全保留。C010 median `0.4065279960632324 ms`，R048 median `0.37068799138069153 ms`，时间比 `0.911838778559875`，speedup `1.0966850977530958`。相对条件 `0.911838778559875 > 0.90` 失败；绝对条件 `0.37068799138069153 > 0.350` 失败，超过门限 `0.02068799138069153 ms`。
- 不创建 C011，不产生新的 `peak_fraction`，不增加官方轨迹点，不把失败的 T=1 probe 当作项目结项。本轮没有使用网站或其他模型的优化 trace，没有实际使用新知识卡，`knowledge_uses=[]`。

## 调度

W1 实际 CUDA/N-SYS grid 均为 `[576,2,1]`，每 CTA 256 threads / 8 warps。`y=0` 处理 K `[0,2048)`，`y=1` 处理 K `[2048,4096)`。每 CTA 对同一路由/列组保留一条 FP32 accumulator 链。`w1_finish` 为 `[9,1,1]`，W2 为 `[576,1,1]`，combine 为 `[1,1,1]`，block 都为 `[256,1,1]`。

`analyze-unit-v4-sass-v2.py` 解析实际编译对象，四个展开 HMMA 的 destination 为 `R16, R12, R8, R20`，C operand 依序取前一个 destination；`0x520` 的真实循环回边将 sequence 3 的最终 `R20` 接到下一迭代 sequence 0 的 C operand，入口还有 `CS2R R20, SRZ` 初始化。完整循环体及 loop-carried 依赖分析因此得到一条链，而非初稿直线解析器报告的 `[[1,0]]`。没有通过丢弃 HMMA 或改写寄存器名制造单链。

静态 resource 与 NSYS launch resource 一致：W1 44 registers、W2 40、finish 38、combine 37；四个 kernel 均无 stack/local spills，combine 有 1056 B static shared memory。这是静态及 launch 记录，不是实测 active occupancy 或 stall。

结论：目标调度真实存在，但跨 CTA 分 K 并没有使完整 forward 同时达到预设门槛。不能仅凭两个 CTA 和单链推导吞吐获益。

## 计算

真实 tensor-core 指令仍为 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`。W1 两个 half-K FP32 partial 通过 `w1_finish` 按固定 `low_half + high_half` 顺序求和，再分别 BF16 round-trip gate/up，执行 FP32 SiLU·up 并输出 BF16 hidden。W2 和 combine 未被删减或替代。

unit-v4 实际运行 **1 test、51.819 s、exit 0、无 skip**，验证 fragment 坐标、低半末 tile K `2032:2048`、高半首 tile K `2048:2064`、动态 IDs、`x.mul_(1.25)` 后重算、输出独立 storage、ID 改变后的权重读取、weight pack 不改变原权重，以及两半 partial、hidden、down、完整输出。`<0.002` 仅用于小输入工程检查，不能代替 H20a tolerance。

R048 的 FP32 加法顺序与 C010、R046/R047 不一定 bitwise equal；正式数值判断只用原 Torch reference 和原 tolerance。NSYS nominal guard 也通过，max abs diff `0.015625`，`bad_elements=0`，不是新增 bitwise gate。

## 访存

没有硬件 memory counter。逻辑选中 BF16 权重 `452984832 B`，其中 W1 `301989888 B`、W2 `150994944 B`；partial 逻辑写入 `294912 B`，finish 声明的 partial 读取加 BF16 hidden 写入 `331776 B`。这些量不能当作实际 DRAM 字节或 cache hit。

NSYS 统计明确输出 `SKIPPED ... does not contain GPU memory data`，这表示相应报告没有 GPU memory 数据，**不是零 DRAM 流量**。先前 NCU 的 `ERR_NVGPUCTRPERM` 没有因本轮 NSYS 可用而改变。因此本轮不能声称实测 DRAM 带宽、stall、L1/L2 hit、MFU 或 occupancy utilization。

独立 profile 的每次 forward 均产生 W1、finish、W2、combine，每次 sample 前还有一个 128 MiB L2 fill；十个 NVTX 范围共五十个实际 kernel，目标 kernel 40 次、L2 flush 10 次。partial workspace 不是被静态分析遗漏的隐式分配，也没有在 timed forward 内重新 pack 权重。

## Host / 通信

无多 GPU、网络或分布式通信；设备到 host 的 correctness 比较不属于 timed round-trip forward。正式驱动仍以 CUDA event 记录完整四 kernel forward，weight pack 在计时之前。

SQLite 由本次 `nsys profile --stats=true` 自动 export，原始 `nsys-v1.log` 的 `Generated:` 同时列出 `.nsys-rep` 和 `.sqlite`。另行 export helper 在非覆盖 guard 处停止，发生在 `run_logged.py` 之前，没有 `nsys-export-v1.log` 或 launcher sidecar；没有把它当作成功 export，也没有重新执行或覆盖原 SQLite。修正后的 `parse-profile-v1.py` 用只读 URI 打开同一 SQLite，保存 parser、源码、raw report、SQLite hash，并验证 raw 文件在解析前后不变；实际 launcher exit 0。

原始 NSYS launch/correlation 验证严格覆盖十个 `r048-forward` 范围，而不仅统计 W1。NVTX CPU range 在异步 GPU 完成前结束，不能解释成完整 GPU elapsed time。

## 重叠与依赖

同一 stream 内 W1、finish、W2、combine 是顺序依赖。修正版 parser 验证十次实际顺序均为 `w1_mma → w1_finish → w2_mma → combine`，且前一 kernel end 不晚于后一 kernel start。不能从低 launch gap 推导无依赖或冗余 kernel。

独立 NSYS 窗口十次调用的 median kernel duration 为：

| Kernel | Median | Min | Max |
| --- | ---: | ---: | ---: |
| W1 MMA | 254949 ns | 254117 ns | 255717 ns |
| W1 finish | 2848.5 ns | 2816 ns | 2976 ns |
| W2 MMA | 100082 ns | 99905 ns | 100450 ns |
| Combine | 4576 ns | 4512 ns | 4768 ns |

逐 call target duration sum median `362487 ns`，target kernel span median `363399 ns`。各 call 三个 gap 均只有 288/320 ns 的可解析记录；完整 raw duration、start/end、gap、grid 和 resource 保存在 `profile-analysis-v1.json`，不能只抽取 W1。W1 仍是该诊断窗口最大阶段，新增 finish 不是可忽略的零成本阶段。

这些 profile 调用的起止时钟全部为 `[2280,12481] MHz`，正式配对为 `[2272,12481] MHz`。诊断 duration/sum 不替换正式 `0.37068799138069153 ms`，不与 R047 或本轮正式配对拼接成新品种的速度收益。

## 工程失败与修复边界

1. `cuda-source-v1.cu` 在任何 R048 GPU 执行前发现 workspace 漏算 partial，补为 405504 B。原 v1 草稿保留，不是 runtime 数值或性能失败。
2. unit-v1 的新增 partial reference 未切 half-K，实际报 `mat1 and mat2 shapes cannot be multiplied (1x4096 and 2048x4096)`，50.395 s、launcher exit 1；未进行 partial 数值判定。
3. unit-v2 错把 gate/up 分组矩阵当 partial 原始 N 列布局，split 0 差异 `0.08972601592540741`；仅修正 unit 的该诊断 reference，官方 reference/tolerance/CUDA 未变。
4. unit-v3 使用错误 CUDA `e783c08905a1d49cde38701a57b848c08f331e569f9de64a12cbf8153bfaf627`，high-half 同时偏移 activation 指针和 k，再次越界，报 `2.917918716424546e+36`。错误对象、`.so`、CUDA、unit、log 均保留。修复只删除 activation 的重复 `blockIdx.y` 偏移，保留全局 `k_begin` 和 weight half fragment 偏移；K、route、GEMM 和 shared expert 均未减少。
5. unit-v4 通过后，原 SASS guard 因直线 dataflow 未纳入循环回边而停止，单独保存于 `sass-analysis-guard-v1.json`。它发生在正式 probe/timing 之前，不是 unit/H20b 失败。version-2 analyzer 对同一实际 SASS 作完整循环覆盖和回边分析。
6. `repair-driver-v1.py` 曾针对 alias 疑虑写入但 preflight 的精确替换断言失败，没有修改 driver。随后精确字节与 hash 核实 canonical/frozen driver 一直使用正确 `report[\"timing\"][\"gemv_median_ms\"]`，不存在已执行的 driver-v3 或 source-audit-v6。该文件仅为停止的辅助预检。
7. NSYS 启动前有一次 shell 引号截断，shell exit 2、未执行 profiler；随后使用完整 launcher 真正采集，exit 0。部分辅助脚本生成/缩进/替换错误也发生在下一轮 GPU 执行之前；只有存在实际文件的内容才纳入 hash manifest，未声称每个终端辅助错误都有独立 raw log。

前三个 unit 失败不是 H20a 的正式 case 失败，正式 timing 在这些阶段均为 0 samples。正式 H20b 的 exit 1 是预设速度门限失败，数值 fail-fast 没有触发。

## 晋级与下一轮

本轮失败已闭环，不得重新命名同一 R048 源码再测来规避门限，也不得用接近 `0.350 ms` 的值或跨频率 baseline 放行。仍需严格超过公开 `0.1440`、内部强目标 `0.1500`；官方轨迹继续只有 C001 `0.0908`、C004 `0.0939`、C008 `0.0953`、C010 `0.0967`。

下一项若启动 H21，应独立预登记，优先测试：在不改变真实数据映射、K 覆盖和 epilogue 的前提下降低 W1 编译资源，查询真实 device/thread/register 限制及 CUDA occupancy API，验证其是否从资源容量上改善调度。44 registers 本身不证明它是当前瓶颈；必须先核实设备上限，保持相同 unit、18 条数值与联合门限，且不能用理论 resident blocks 冒充实测 occupancy。

即使任何后续 probe 同时满足 `<=0.90` 和 `<=0.350 ms`，也仍然必须实现生产候选的 weight identity/version mutation、`_apply`、`load_state_dict`、workspace/stream 语义，再执行 native54、memcheck、9 audit 和独立官方六-shape 测量。
