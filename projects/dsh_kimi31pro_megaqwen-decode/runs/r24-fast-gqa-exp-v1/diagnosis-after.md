# R24 rc0 诊断 after — 原全检 PASS，四档完成，未过 4000

## 运行与协议

- 项目 `projects/dsh_kimi31pro_megaqwen-decode`；run `r24-fast-gqa-exp-v1`；proof `rc0`；候选 module `rsi_mqa_r30_fast_gqa_exp_v1`；固定 NGC 26.03-py3 image `sha256:3c90e38f5ec51e51d1c73bd7eb3d83674a254f451147c5cadc4344314258a112`。
- 唯一最终运行容器 CID `e9aedc50c80548b9845823d3e3c3939b0b62b4d90c8fcf217e23be7551118e43`，开始 `2026-12-12T15:53:44.335709929Z`，结束 `2026-12-12T16:13:07.721871842Z`；终态 `exited/exit_code=0`。
- 物理 GPU5 UUID `GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b`，host lock `$R/run-locks/megaqwen-gpu5-sole.lock`；先前 PID420654 还在时未起测试，acquire lock 后在同锁内复核目标零占用。
- 原 check 的 seed 42/123/456 × C128/C256/C512 + 42 C8192 完整执行后打印 PASS，原 CUDA 语言门 `cuda_raw ok=true`。证据给出真PASS而非新造字段或每case误差值。
- 原 benchmark 按 5 trials contextual CPU prefill 并取中位 decode wall；4 shapes、steps 均原样，含最长 131072/D16，未缩水、无 Graph、H2D 于 decode wall 内。CPU prefill 不计时，但实际首档非 warmup prefill wall 分别是0.7072,2.5461,14.2983,122.4261 s。最长档约16分钟活跃CPU/GPU工作，没有放弃首末档。
- 在检查、编译和计时前启动1000ms `nvidia-smi`；遥测不会伪装成 decode-only 或锁频。

## 瓶颈证据与五向分析

该单点尝试的基础是 FM online 指数更新属于所需数学，而 CUDA 设备内可以轻易替换对应的 fast intrinsic，但未对当前系统补单个 `expf` 计时或 profile，故不宣称“最大的瓶颈已被独立证实”。此轮的作用只是回肠实测四点代价与原 tolerance 的实际净结果。

| 方向 | 实测/代码事实 | 含义与缺口 |
| --- | --- | --- |
| 调度 | 保留 splits 32/ceil128/ceil1024最大128 与 `gqa_shared_attention/gqa_pair_complete` 两分支和全launch安排 | 无调度变量；不能把相对 r21 的速度全归到一个调度改善 |
| 计算 | 两GQA FM inner loop 每 head 的两处 exp 为 `__expf`；四档tok_s均略高于 r21 parent | 单轮 direct_geo +0.796644%，是候选 signal；没有独立kernel profile或A/B证明统计净收益 |
| 访存 | 原 K/V uint4/uint2和全部点、FP32 m/l/weighted 都保留 | 没降低缓存工作，没有将“近似算数”解释成减少读数。MBU 未测 |
| 通信 | 精确物理 GPU5 单卡，靠近 init 计算 resources | 不可宣称网络/NVLink贡献 |
| 搬运重叠 | 原 CPU hidden generation + H2D 在 `decode_steps` 周围保持不变 | 未绕过H2D；无额外 graph lifetime/cache 新改动 |

MFU/MBU 未测，不填；仅原吞吐为相关评分结果。没有使用外部模型耗时/profiler或改动 noise。

## 端到端结果

| C | D | T/s | wall(s) | parent r21 t/s | ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 64 | 4603.780 | 0.0139 | 4592.208 | 1.0025199 |
| 8192 | 64 | 2367.347 | 0.0270 | 2340.852 | 1.0113185 |
| 32768 | 32 | 1715.158 | 0.0187 | 1699.505 | 1.0092103 |
| 131072 | 16 | 559.866 | 0.0286 | 554.961 | 1.0088385 |

- Direct geo 由原始四 tok_s 乘积四次根为 **1798.6272854640467**；parent direct geo **1784.41187386165**；ratio **1.007966440826037**；相对原目标4000仍低。
- 原 benchmark `peak_fraction=0.0360`，来自 fractions 几何均值。direct geo/50000=0.035972545709280934，用同一 printed tok_s 口径；两个数值给出的意义不同，不能判为超榜。
- 原每档 wall 四位小数以原输出保存；另有 decode_steps/printed_tok_s 的 `implied_wall_s` 只用于真实 tok 计算链接，非通过舍入回算替换分数。
- 未给逐个子case误差：原 checker 并没有在PASS日志公开，不能捏造 `max_abs<0.08` 字段。
- compilation link ended okay despite harmless unused function compiler warnings，no unusual-error-explanation used to justify passthrough。

## Owner and clock proof

- start lock/snapshot 持续记录 entire `nvidia-smi compute-apps` 的 other PIDs，而非抹掉全局主人：当时四 other GPUs 有计算任务，但指定第5张卡为0MiB且没有 owner；此前 r23 worker 420654 已活结束后才开始。
- end snapshot 同样记录四 other GPUs compute PIDs，目标 GPU5 没新 owner且0MiB，idle、lock release；没有 kill/contaminate 他人工作。
- 原始 clock-power CSV 确切包含1122条目标 UUID sample，PID451996、interval1000ms命令全存；SM180–2430MHz、MEM12481MHz、Power58.18–391.75W、Mem最大7055MiB。
- 本地取得 actually built `.so` SHA `813be5f4560576141d527431e60a14a85670a5f464d418f3cdbc222621380487`，两者完美一致。可查 candidate source SHA `40b5bcaa023…F122372` / `ae3e542440e…bdf35f` 的完整小写 actual string 在 json 装配里能确认，从未把 source hash 当 binary hash。
- 首期 `container.log` 在 early CID query 抢跑未获得ID，只保留它如实描述；后续 `docker inspect` 与 ended docker logs 验证上述CID一致，不修改原始初始记录。FIN_RC 是容器退出后的实际 returncode 0，不是 running 默认 exit field。

## 重新定位与下一步

以当前一轮证据，fast exp 不再引起原容差 fail；实测 geo 只小幅改善，需独立 local parent re-run + A/B/B/A 相同物理卡和 matched clock 才能确认是否稳定保留。以 `__expf` 代替所有 global merge 或 Sigmoid 违反本点配置，本 rc0 没有这样做也不从本结果外推可行。没有达到 `total geo>4000`，不能晋级为榜一或发布。下一轮可以再寻找更大瓶颈，而此次改动的证据和代码已完整保存而不是删掉 callback 信号或终止真实活跃CPU prefill。
