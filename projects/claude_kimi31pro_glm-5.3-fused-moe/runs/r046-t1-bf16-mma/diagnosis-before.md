# R046 预登记：T=1 真实BF16 m16n8k16与fragment权重布局

## 新假设，而不是继续微调标量GEMV

R044单warp/lane8在18条真实T=1数值通过后，四组有效配对median 0.821760ms、比值1.9621；
R045四独立warp/lane4也全部数值通过，但median 0.762880ms、比值1.8171，仍失败。两版的
BF16→FP32标量K-loop没有满足0.350ms。本轮不再只做lane/warp数调整。

使用本地已附带的CUTLASS 4.3.5源码中的 `SM80_16x8x16_F32BF16BF16F32_TN`：真实
BF16 activation和weight，FP32 accumulator，执行 `mma.sync.aligned.m16n8k16.row.col.
f32.bf16.bf16.f32`。依据文件是 `third_party/cutlass-4.3.5/include/cute/arch/mma_sm80.hpp:224`
及 `cute/atom/mma_traits_sm80.hpp:78` 的寄存器/fragment坐标定义，不读取网站或其他模型trace。

实际N=1，因此A逻辑矩阵仅第一行为真实x，其余15行补零。硬件仍执行整个16x8x16 MMA，
不宣称这是M=16的有效MoE工作量；未使用的D行不复制到输出。每个warp对应8个真实原始
输出channel。动态8个routed IDs + shared各自W1/W2、interleaved gate/up、BF16 round-trip、
FP32 SiLU*up及shared优先的八路FP32 combine全部执行，不缓存答案，不减少top-k或GEMM。

## B fragment地址转换与预处理口径

直接从原[K,M]读取B的4B寄存器需要把不同K行的BF16打包，标量访问较碎。本轮新建weight-only
fragment layout `[E,M/8,K/16,32,4]`。每个8-column/16-K tile仍恰有128个BF16值，128个
FP32硬件lane-value位置对应32 lanes×4个BF16。原值不转换dtype、不量化、不缩放、不生成
hidden/down/output；只是从同一次C010 `_get_packed_weights()`结果做确定性permute/contiguous。

对于原始 `[E,K,M]` 张量，reshape `[E,K/16,2,4,2,M/8,8]`，其中下标依次为
K-half/k-pair/k-inner及column tile/column。permute `[0,5,1,6,3,2,4]`并contiguous，得到
`[E,M/8,K/16,8,4,2,2]`，展平为 `[E,M/8,K/16,32,4]`。lane=n*4+p，k-coordinate
为16*kTile + 8*cHalf + 2*p + cInner，raw_column=8*mTile+n。b0=(k=2p,n)，
b1=(k=8+2p,n)，两个32bit lane寄存器各占inner的两个BF16。这样对应本地CUTLASS
BLayout的 `(4,8)x(2,2)`、stride `(16,1)/(8,64)`映射：p决定K pair、lane/4决定N，
不是lane/8决定K-half。每lane两个32bit B寄存器连续8B，warp的B fragment覆盖256B。

W1的K=4096、W2的K=2048，M均为4096。四份fragment packed tensor（routed/shared各W1/W2）
保持完整E=256 shared1权重值和总字节。原始C010 packed tensor仍保留给配对baseline，不覆盖。
preprocess只用weights，与输入/路由/结果无关，在所有正确性和计时calls之前完成并缓存；
后续计时calls不复做packing。未来候选须放入第一次warmup的参数identity/version cache，
其他T>1仍用C010原布局，不能声称production packing免费，也不能把batch preload阶段混入median。

## H18a：先验证fragment与真实MoE语义

- 小GPU回归使用非零被选expert/shared、其余expert为零，实际动态IDs中包括重复IDs；
  逐route独立FP32矩阵参考检查hidden [9,2048]、down [9,4096]、shared加九路combine、
  修改输入后的重算及输出storage独立。重复IDs只是额外动态调度测试，不是官方router假设。
- 完整T=1，seed42/123/456×nominal/small_hidden/large_hidden，共18条C010/reference与
  MMA/reference。使用原input scale和tolerance_for_dtype，记录checker消息、max_abs、
  max_excess、bad elements和finite。18条全通过，才允许计时，任何一条指定record失败即返回。
- 冻结官方reference/C010/benchmark、R044/R045 raw、R030/R032/R035。新CUDA/driver使用
  新build和source/object hash；资源包含寄存器、SMEM和LOCAL。小回归和编译不是H18a。

## H18b：配对性能门禁不变

- 实体UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，launcher `--env`在导入CUDA
  前mask一次且driver核验。SM120/188 SM/128MiB L2是实际设备属性，不宣称任何SM占用率。
- seed2026同一次C010权重/original packed tensors/inputs。baseline用C010，probe用上述值的
  MMA fragment permutation；两者数值来源相同。权重permute在函数计时之前执行并明确披露，
  不允许把不同router、input、不同spatial布局的值偷换成答案重用。
- 每实现每轮10 warmup+15 samples，每sample前128MiB L2 flush，CUDA events；AB/BA五轮，
  每轮前后SM/MEM都必须相等。保留全部150个sample，有效配对≥3/5，按有效轮median聚合。
- **MMA/C010时间比≤0.90且MMA median≤0.350ms，两项都必须通过**；不满足不晋级。
  不取min、不跨clock窗口、不减小warmup或计算量，不把R044/R045失败值并入新candidate。
- 逻辑权重452,984,832 B/median仅作bytes/s算术对照，不能宣称DRAM measured metrics。
  floor及旧stream字段存在GB/s/GiB/s历史标签歧义，不当作新的官方带宽协议。

## 门限后的边界

只有H18a/H18b均通过，才可另轮复制C011：T=1首次warmup完成identity/version-aware fragment
pack；T>1和其它C010行为保持不变；workspace满足原C010和110592-byte GEMV需求。完整54、
memcheck、9audit、独立source/build及原六shape官评仍是候选的必要条件。
失败只关闭本轮具体MMA/fragment实现，不伪造official分数或trajectory点。单shape即使成功也无法
独自达到0.1440/0.1500；当前最佳仍C010 0.0967。不使用网站或其他模型优化trace，不commit/push。
