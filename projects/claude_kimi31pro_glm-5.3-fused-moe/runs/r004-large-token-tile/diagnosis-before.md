# R004：large-token tile 的适用范围（执行前）

## 当前边界

- 生产/官方基线仍为 C001，原始六档 `peak_fraction=0.0908`，严格目标 >0.1440，强目标 0.1500。
- C002 修复权重布局后只通过局部 nominal；没有官方总分。
- C003 只把 C002 的 128×128×32 / 4-stage threadblock 改为 64×128×32 / 3-stage，warp 保持 64×64×32。它在 T=512/1000 各有三轮同状态配对，均轻微退化；T=1 方向不稳定。因此已经淘汰**统一缩小 tile**，未据此升格或宣称达标。
- C004 packed weight 与 tile 是独立实验；其 C001↔C004 的 T=1 方向不稳、T=512 小幅改善、T=1000 一致改善约2%。尚未完成缓存、完整 correctness 和官方六档；不能把分形状数字相加当官方分。

## 为什么补测大形状

C003 的 T=1/512/1000 不能回答其在每个 expert 约含上百 token 时的表现。CUTLASS ColumnMajor 输出经 `kInternalTranspose` 后，真实 token 数进入内部 M，tile_count 有 `(token_count + TB_M - 1) / TB_M`。因此 tile 对大形状可能有不同方向的影响。已有的 tile/CTA 推导只是静态计算量解释，**不是实测 Tensor Core 利用率、DRAM traffic 或 occupancy**。Nsight Compute 权限失败仍保留。

## 隔离方案

1. 先不修改 C002/C003 源，直接在 GPU6 用最新比较工具比较 T=4096/4127/8192，10 warmup，15 samples，3 rounds，AB/BA、L2 flush 和 CUDA events。
2. 先对共享 GPU diagnostic reference 验证两边 nominal。新旧工具 hash 都记录；只使用新工具新采样，不回填旧结果。
3. 每轮所有调用前后的 `(SM,memory,event reason)` 必须完全一致，才接受该轮 speedup。若频率或事件变化，标 inconclusive，不以原始时间晋级。采样括号不是连续频率认证。
4. 仅当大 shape 有一致有意义的改善，才建立新的隔离 adaptive candidate；它必须逐 expert count 选择小/大 tile，而不是按官测六档硬编码答案。保持原 math、weights 和路由器不变。
5. 若 C003 大形状也退化或无有效频率配对，则取消 adaptive candidate，保留失败记录，不回写 C002/C003 为生产。如果后续与 packing 组合，仍需单独配对，不能假设收益相乘。

## 证据边界

- 不使用任何其他模型网站的 kernel、solution、transcript 或 trace；只使用本任务源码、本地 CUTLASS 实现与自产 GPU 数值/计时。
- 本轮不是六档官方 benchmark，不更新 trajectory 的速度点。只有先通过完整54组合、独立 audit、原样官方六档评测的结果才能写入官方 trajectory。
- 未完成硬件压力、稳态遥测等完整验收；不能宣称已证明硬件稳态或无降频。
