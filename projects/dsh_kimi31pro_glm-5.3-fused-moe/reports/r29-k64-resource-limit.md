# R29：K64 / 5-stage 共享内存超过当前 GPU 启动资源边界（无成绩）

## 结论

R29 意图仅将 grouped tile 的 K 及 warp-K 从32改为64，保持 TB 32×256×K、warp 16×128×K、5 stages、`GroupMode::kDeviceOnly`。第一次开发差分在 T1 后于 T129 grouped 路径抛出 `RuntimeError: CUTLASS grouped GEMM has no valid schedule`。真实 CUDA 接口资源查询证明该具体配置不能在此 GPU 的当前 shared-memory 资源限制下启动；`blocks>0` 保护不可视作无意义 guard 来删除。

**R29=`failed` / no promotion，没有有效 full score、没有 R29 性能结论，不给 R30 创造成绩或任何有效高点。R23=8.53% 当前最佳不变，R27=8.47% 只保留低于 R23 的独立有效快照。**

## 源身份与保护链

- `../candidates/r29/solution.py` SHA=`a50e9a12b167159303a02d63456bb75e75cb3c74e430bbd6bae5ebfa6d7b1b61`，本地与既有远端 wrapper SHA 相同；wrapper 相对 R27 为 docstring 原样保留、release 名换成 r29 及 CRLF 差异。不得把 R27/R28 中曾讨论的 `_prepare` 阈值行为误归为该 R29 wrapper 的实际变更。
- `../candidates/r29/r29_cutlass_grouped.cu` SHA=`a8f5dcf4d9a7780fe4fb1caa689d29bd74808a091375fed7ae7aa429e88bbea4`，已实际读取第36–47行：GemmShape 32×256×64、warp 16×128×64、MMA 16×8×16、5 stages、`kDeviceOnly`。
- helper 第204–205行 `int blocks = G::sufficient(coords.data(), groups); TORCH_CHECK(blocks > 0, "CUTLASS grouped GEMM has no valid schedule");` 仍保留。
- `../runs/r29/diff.log` 原始记录 T=1 bad=0/max=0.015625，之后 traceback 明确落在 `grouped_routed` 并抛出上述 RuntimeError。它没有 `PASS`、`RESULT: OK` 或可计时成绩。

当前本地实际 CUTLASS 源文件是 `../tools/cutlass/base_grouped.h`（不是不存在的 `base_gemm_grouped.h`）。第212–254行 `BaseGrouped::maximum_active_blocks()` 以 `sizeof(BaseKernel::SharedStorage)` 取真实 shared bytes，在>48KiB时调用 `cudaFuncSetAttribute`，失败返回-1，否则调用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`；第287–320行 `BaseGrouped::sufficient()` 对 `max_active_blocks<=0` 返回0。因此报错是有具体资源失败路径的保护，不能通过删检查伪造 PASS 或速度差。

## 真实 CUDA 资源 probe 原始输出

`../tools/probe_k64_schedule.cu` 使用当前容器安装的 CUTLASS、同样的 grouped `DefaultGemmGrouped`/layouts/epilogue/threadblock swizzle/5 stages/device-only 类型，并通过 `sizeof(K::SharedStorage)` 取得真实实例结构大小。它调用 `cudaFuncSetAttribute`、`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 和资源属性查询；不是以手算 buffer 替代 CUDA API。

- probe 源 SHA=`3d5748df8a13223b2d238da0de9912991547520207b787ce972afe93710dd676`（与既有远端相同）。
- 先前已编译的远端 probe 二进制 SHA=`0d419c981b82422cbaaccd5bd70b56384c9cfe9d72033655526a86a2d9291f7d`；本地没有此 ELF 文件，不声称本地二进制 hash。
- 本次为固定归档实际需求是**执行既有二进制**，将 stdout 存成 `../runs/r29/probe-k64.log`；未编译候选、未执行 checker/benchmark、未计时、未更改 GPU 频率或硬件状态。
- 命令形式为 `docker run --rm --gpus device=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36 -v /home/redacted1/kb-glm52:/kb:ro -w /kb/work nvcr.io/nvidia/pytorch:26.03-py3 ./probe_k64_schedule`；源树只读挂载。

原始关键行：

```text
PROBE K=32 kernel_threads=128 shared_bytes=92176 device_optin=101376 sm_shared=102400
  getdevice=cudaSuccess optin_query=cudaSuccess sm_query=cudaSuccess attr=cudaSuccess occupancy=cudaSuccess active=1
PROBE K=64 kernel_threads=128 shared_bytes=184336 device_optin=101376 sm_shared=102400
  getdevice=cudaSuccess optin_query=cudaSuccess sm_query=cudaSuccess attr=cudaErrorInvalidValue occupancy=cudaSuccess active=0
```

184336 B 同时超过每 block opt-in=101376 B 与每 SM=102400 B；K64 的 opt-in 设置返回 `cudaErrorInvalidValue`，occupancy 查询 API 本身虽 success，却返回 active blocks=0。不能将“occupancy API success”误写为 kernel 可启动。K32 对照返回 `cudaFuncSetAttribute=cudaSuccess`、active=1，仅说明这个对照项满足启动资源，不是性能收益。

既有 `../runs/r27/kernel_gemm_grouped.h` 第267–275行也解释了为什么不能随手缩小暂存估计：main_loop/epilogue 在 union `SharedStorage::kernel` 内，但独立 `ProblemVisitor::SharedStorage problem_visitor` **不可 overlap**。本轮没有重编写或重估该结构，数值以真实 probe 的 `sizeof` 为准。

## K32 stage-4 独立 probe（不宣称晋级）

`../tools/probe_k32_stage4_schedule.cu` SHA=`8a54f8e009e2b2028db2edf2144b7a64a9d8e6097a5dca7dc13891ce844d52c0`，既有远端同名二进制 SHA=`0cc59303437d0f86900d81631261aa98c8b5c681264d8c9a3212e8966d7141bd`。同样的只读挂载/UUID/既有二进制方式，保存 stdout 到 `../runs/r29/probe-k32-stage4.log`。其原始输出：

```text
PROBE K=32 kernel_threads=128 shared_bytes=73744 device_optin=101376 sm_shared=102400
  getdevice=cudaSuccess optin_query=cudaSuccess sm_query=cudaSuccess attr=cudaSuccess occupancy=cudaSuccess active=1
```

它只额外说明 4-stage K32 的 shared bytes 与 active blocks，**仍旧 active=1，不证明更多并发 blocks、SM/DRAM 利用率更高或实际更快**；也没有把它混改到 R29 5-stage 候选“求生”。这里不是未经允许的硬件 profiler，而是 CUDA resource/occupancy query；没有采集或编造 SM 利用率、DRAM 占用率或 FLOPs 比值。

## 实际使用的方法论

本报告应用已读的 [tensor-instruction-resource-audit](../../../knowledge/methodologies/tensor-instruction-resource-audit.md) 的边界：以目标实例的资源和独立实际验证区分静态表示、可执行性与性能；绝不从“tile/资源改变”反推利用率或端到端收益。iteration 中会登记同一知识路径的具体 `knowledge_uses.usage`，不增加其方法自身未证实的计数或案例。

本登记没有修改任何算子源码、checker/benchmark、计时器、频率/其它硬件状态；没有等待或采用 R30 的配对、分数或任何 pending 结果。
