# R046 实验前fragment坐标修正 v1

在首次编译/运行之前复核本地 `cute/atom/mma_traits_sm80.hpp` 的 `(T32,V2)->(M8,N8)`：
BLayout为 `((4,8),(2,2)) : ((16,1),(8,64))`。这里 `p=lane%4` 决定K pair，`n=lane/4`
决定N-column；inner对应2个BF16构成每个32bit寄存器，第二个B寄存器是K+8 half。
因此lane内 `[n,p,half,inner]` 才是正确的连续8B B fragment。

初稿CUDA曾错误采用 `[half,n,p,inner]`，以及lane/8的half偏置。已原样保存为
`t1_packed_mma_probe-prelaunch-draft-v1.cu`，SHA256
`b0ce83eae595ec38918a2b73841482f7e5428deb9edd38d73e64fa5bd095e4cf`。
该稿没有extension加载、GPU case、资源结论或timing；不把它列为数值或性能证据。

修正版device偏置为 `tile*128 + lane*4`；pack把原 `[E,K/16,2,4,2,M/8,8]` permute为
`[E,M/8,K/16,8,4,2,2]`，内部四个BF16按(b0.inner0,b0.inner1,b1.inner0,b1.inner1)
排列。diagnosis-before采用已复核坐标。新增离线可读预期和真实GPU断言，直接从一个原
16x8 tile逐lane检查全部128个值，再检查完整动态MoE，不能只靠编译或finite判定成功。
