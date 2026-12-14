# R27：N=256 tile 的完整原生有效低分快照（非晋级）

## 结论

R27 已经取得**同一候选包的完整原版 `check.py PASS` 与原六形状 `RESULT: OK`**，独立原生 `peak_fraction: 0.0847`，即 **8.47%**。它是正式有效但低于 R23=8.53% 的结果，登记为 `confirmed native, not promoted`：**不是当前最佳，不进入 best trajectory，也不构成超过 11.30% 的声明。** R23 的独立完整 PASS、原生 8.53% 及其历史最佳身份保持不变。

本报告依据已经完成的原始日志，不把开发 T512 的小幅正方向当全局增益，不把同一 R23 父版派生出的 其它 K/L stencil 与 R27 混作同一版本。历史时间点的筛查报告 `r27-n-tile-paired-result.md` 只追加后验完整结果附录，未改其中原始配对数值或当时的停止判断。

## 候选身份及实际变更

由 R23 的 CUTLASS grouped GEMM 将：

```diff
- using TB = cutlass::gemm::GemmShape<32, 128, 32>;
- using Warp = cutlass::gemm::GemmShape<16, 64, 32>;
+ using TB = cutlass::gemm::GemmShape<32, 256, 32>;
+ using Warp = cutlass::gemm::GemmShape<16, 128, 32>;
```

M/K=32、warp-M=16、5 stages、`GroupMode::kDeviceOnly` 均保持。原始 BF16 权重（直接按已有存储 layout 使用）、每 expert 当前 counts、row offsets/coords/pointers、CPU 累计 `total_rows` 及 `TORCH_CHECK(total_rows == packed.size(0))`、两次真实 grouped GEMM、SwiGLU、shared expert 和 weighted FP32 scatter 均原样保留。没有跳过/prune owner、缓存答案、替换必要数学运算或修改 checker/benchmark/计时器。

本地读取并已用 `Get-FileHash` 核对：

- `candidates/r27/solution.py`：`14d9c5cbfdc6693858da1ebd2c12981904b03e7239e2205b54da53faa22e508b`。
- `candidates/r27/r27_cutlass_grouped.cu`：`1f781689c6873ec4f7dd1d8d941b5c4ac6b3674c766140b22133e716051f1e29`。
- R23 wrapper/helper 仍分别是 `ceab2f523103e5c536fd910edfa5911456ee158fa83b6ba9a2437ba5bc2aadd5` / `a8266c5393fc6272c76806b7501295aba1cd9d159aa5abc56540b70d311fdf71`。

远端 `work/r27` 两文件 SHA 与本地一致。`../runs/r27/check-pass.log`（以下均相对本报告目录）和 `benchmark.log` 都写实测 wrapper 上述同一 SHA、`sidecars=1`，完整检查另有 `cuda_language: ok framework=cutlass evidence=global_kernel,cutlass_cpp` 和 `PASS`。driver 输出为 `finished=r27/check rc=0 log=/home/redacted1/kb-glm52/runs/r27/check.log`。

## 原六形状完整结果

以下逐项来自 `../runs/r27/benchmark.log` 的黑字 `variant_end` 与 `solution_peak_fraction`，不是补算或借用其它轮次：

| T | 原生中位延迟 (ms) | shape peak_fraction |
| ---: | ---: | ---: |
| 4096 | 12.846912 | 0.2889 |
| 4127 | 12.650208 | 0.2956 |
| 1 | 0.381856 | 0.0024 |
| 8192 | 18.609407 | 0.3988 |
| 512 | 9.241952 | 0.0502 |
| 1000 | 9.961824 | 0.0909 |

原始最后两行：**`peak_fraction: 0.0847`、`RESULT: OK`**。与 R23 独立原生日志的 T4096=12.654208/.2933、T4127=12.631744/.2960、T1=.381984/.0024、T8192=18.148512/.4089、T512=9.210400/.0504、T1000=9.980992/.0908、总 geo 0.0853 逐列分开保存，未删除任何退化形状或重算一个混合 geo。

独立 native run 未对所有 shape 形成可与配对相等的完整同频协议。R23 与 R27 共享较大的 BMM 路径，原生 score 差异至少有一部分可来自自然 DVFS/缓存和系统状态；这里不把差异都归因于 N-tile，也不声称在这些原生采样期间锁频。

## T512 开发配对的参考作用

`../runs/r27/paired.json` 使用冻结 time_fn：10 warmups、每次 15 CUDA-event samples 的中位、L2 flush，state SHA=`20ce20fe56de9b308d12b647e5bc3108ef34061b88981a2632aa12e6cc83c9a2`。以下 R23 A/R27 B 三组均首末 SM/MEM=2272/12481 MHz，0 个 rejected；这是自然并接受一致性 gate，不是锁频率：

| attempt | R23 A (ms) | R27 B (ms) |
| ---: | ---: | ---: |
| 0 | 9.254207611083984 | 9.242879867553711 |
| 1 | 9.252160072326660 | 9.234880447387695 |
| 2 | 9.241567611694336 | 9.221759796142578 |

中位数 9.252160072326660→9.234880447387695 ms，`A/B=1.00187112600292`，即约 0.1868% 正方向。它只属于参考资料，**不覆盖 R27 的完整原生 8.47%、更不晋升为全局 gain**。

## 证据边界

- 完整原检/评分：`../runs/r27/check-pass.log`、`../runs/r27/benchmark.log`。
- 原始开发配对：`../runs/r27/paired.json`、`../runs/r27/paired.log`。
- 字节身份：`../runs/r27/source_identity.py`、`source-identity.log`、`verify_wrapper.py`、`wrapper-canonical.sha256`。本次只读复核输出 `cuda_only_N_and_warpN_config_changed=True`、`inverse_N_config_restores_R23=True`、`wrapper_only_release_names_after_docstring=True`、`wrapper_syntax=PASS`、`byte_exact_body_after_r23_names=True`、`compile=PASS`。
- 远端原扩展 SHA `9935510f54c17ad48655110893490d41e9b7b3e01d8c9ad662bb68378f190baf` 来源为前一独立筛查报告；本地无该 `.so` 文件，故不把它作为本次重新测量到的本地 hash。
- `../runs/r27/verify_evidence.py` 是早期筛查时断言 native benchmark **不存在**的旧辅助脚本。现在已有真实完整 benchmark，本登记没有运行该过时断言，也没有为此改动原脚本。
- 登记完成未启动 R27 新 GPU 测试，未等待或借用 R30 的任何结果。
