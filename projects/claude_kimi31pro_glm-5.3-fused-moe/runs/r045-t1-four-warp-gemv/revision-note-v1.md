# R045 revision 1：在任何数值/计时前修正grid算术

初始文案把四个独立warp写为每warp 64个输出，配置了 `THREADS=128`、每lane四输出，
但错误地保留 `OUTPUTS_PER_BLOCK=256`。实际线程覆盖为 `128*4=512`，warp各自覆盖
`32*4=128`；144个初始block还会重复计算一半地址。该错版已经编译，但在任何数值case或
计时之前停止，raw `probe-v1.json`仍为running、零记录、`timing={}`；不篡改raw状态为完成，
`probe-v1-stop.json`记录TaskStop，源码、对象与资源信息分别封存。

修正版明确为 `OUTPUTS_PER_BLOCK=512`、72 blocks、128 threads、每warp 128输出、每lane四累加器。
`72*512 = 9*4096`，各route恰好覆盖自己的所有4096原始M输出。W1每对原始gate/up产生一个
hidden值，所以每block对W1写256个hidden值；W2写512个down值。线程store索引沿用原始
packed [K,M]布局，不改变route、FP32加法顺序或combine。

增加 `static_assert(OUTPUTS_PER_BLOCK == THREADS*4)` 与route不跨block断言，
并修正variant元数据。H17a九组合及H17b同频配对、阈值、晋级条件完全不变；新源码在
`build-lane4-v2`及独立C010 build中重新构建，新 `probe-v2.json`从零开始，不继承v1的
编译状态或性能。R044源和原始结果保持不变。
