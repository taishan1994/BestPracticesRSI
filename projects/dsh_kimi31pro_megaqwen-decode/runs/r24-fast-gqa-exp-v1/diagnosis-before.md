# R24 单点 GQA fast-exp 实验诊断记录（待实测补充）

- 父候选：本地完整 r21 两源；父 solution SHA256 `5a86cae16b09effbf4918ce4b30bbd58985bb221331052f7420a72561676938a`，父 CUDA SHA256 `139878d8401f7c5f4cab413051e2a1097f359147dcd515dfa967b0704a2439b4`。两源与授权主机 r23 worker 保存的 r21 sidecar 哈希相符；当前实验不读取其他模型 trace/output。
- 候选：solution SHA256 `ae3e542440e98aca6f71e424c607ad8f92bbf784d70d7903477e00a2d7bdf35f`；CUDA SHA256 `40b5bcaa023f66e18e7900735886d6d5390ac2b79f0caee8e16c598d9f122372`。
- 修改：仅把 `gqa_shared_attention` 和 `gqa_pair_complete` 内 FP32 online-state 的四个 `expf` 改成 `__expf`；extension 名独立为 `rsi_mqa_r30_fast_gqa_exp_v1`。`gqa_shared_merge` 以及两个局部 split/warp merge scale、global max、GateUp sigmoid、非目标 attention 的所有 `expf` 保持原版。
- 语义边界：所有 K/V 点仍逐点读入，每个 half-warp 独立 Q head；`m=-INFINITY`、`l=0`、weighted FP32 状态及 split normalizer 原样保留。old factor 仍先取 max 再计算 `m[h]-new_m`，current factor 仍计算 `score-new_m`，没有条件重排或跳过。没有减少 K/V、换调度、缓存、图、H2D 或 BF16 舍入。
- 假设：设备优化近似 exp 可能降低 FM 内扫描成本，但不预设其误差会在原容差以内，也不预设对四档吞吐有收益。
- Gate：冻结 public `reference.py` `9ff6e2fd7c52f06f06eca469f36c4345ebb6844905c5b242c94b51658dc3e04b`、`check.py` `52b77f84a377e2ddcf814d195b6b56ab3f38a3783c248fe044e1ae562e19c206`、`benchmark.py` `77273f9d565c0122c9aab40572c17c8ab02fc257ba2e77c29db862799fec65a0`、`shapes.py` `ff099771097fadd9ecfc70a3b18d2eae5f601dde00b67c71839210895789b346`、`problem.yaml` `bcc469e661dff9d16d85a4470a86b431f9cbdedc9eab281530bdf497d64692e`。这些值已从授权主机原版文件取回的字节验证；脚本还从远端 r24 evaluator 副本重新计算并另存。
- 环境：固定物理 GPU5 UUID `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b` 与 host lock，实际 Host UID `569004649:569004649` 已记录，runtime USER/LOGNAME 由容器记录；使用未修改 NGC 26.03-py3。
- 首次 rc0 driver 仅在创建 evaluator 子目录时失败（pid 449495），没有编译、容器或 GPU 测试；修正后 rc0 重跑 pid 450372，CID e9aedc50c80548b9845823d3e3c3939b0b62b4d90c8fcf217e23be7551118e43，持锁后目标 GPU 零占用且前 worker 420654 已结束，才开始编译/原检查。目前 `cuda_language: ok framework=cuda_raw evidence=global_kernel,cuda_header` 是实际输出，不是完整数学 PASS。
- 准备阶段结束时尚无结果；执行完成后由同一 rc0 的 `diagnosis-after.md` 报告真实 PASS 和四档，未在本计划文档回填虚构的“事前预测”。

