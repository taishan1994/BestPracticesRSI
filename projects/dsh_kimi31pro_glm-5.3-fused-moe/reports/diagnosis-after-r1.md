# R1 after：分组地址错误定位与 R2 块映射改造

## 原始证据

- 原版 shape=0 计时曾经输出 12.118048 ms，但随后 shape=1 发生 CUBLAS_STATUS_INTERNAL_ERROR。
  因此取消该形状的计分资格，不将其登记为有效优化成绩。
- 同步重建 T=4127：`routing active 256 max 202 min 73 m 158`；pack、两层 GEMM、
  SwiGLU、scatter、shared 和 merge 都能结束，输出均为 finite。可是相对 reference 有
  `bad=11,592,424, max_abs=456.37109375`，明确否定“只要 GPU 没报错就正确”。
- 同卡微型 grouped BF16 GEMM 在 M=16/64/128/192/256/384 正常工作，排除先前猜测的简单 M 阈值。

## 根因

R1 通过每个专家各自的 padded counts 计算 `pos`，却把总 pad 数除以 256 当作所有专家
共同的 M，并以 `e*M + row` 寻址。不同专家的 pad 后块数不相同时，两者不是同一个布局。
这会使 token excerpt 进入错误的 expert bucket、zero padding 覆盖有效行，或在 GEMM 剩余
区域保留未初始化数据；共享的结果自然不能通过完整数值检查。首个计时 point 不是一个可
证明正确的 baseline。

## 改造

R2 使用统一的先排序 routing：

1. active experts 以排序 id 集合表示；`counts`、`offsets` 按相同集合紧凑化。
2. 每个 active expert 产生 `ceil(count/lanes)` 个 lane 固定的 block。
3. `owners[block]` 明确从 block 回到 active expert；`starts[block]=block_start[owner]*lanes`。
4. pack/scatter 同时使用 `offset[e]+starts[block]+row`，padding 行直接跳过写回。
5. 两层 BMM 的 weight table 使用同一个 `active[owners]`，共享专家另行 dense GEMM，
   non-aligned T 在 dense GEMM 前先 zero pad 到 16 的倍数。

路径始于 `measurement/quick_diff.py`，覆盖 T=1/7/129。只有全部数值差分和原始 CUDA
语言门禁通过后，候选才可以执行完整 benchmark 与同频配对，不能把优化速度放在正确性之前。
