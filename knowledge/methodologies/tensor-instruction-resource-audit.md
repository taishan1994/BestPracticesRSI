# 核对 Tensor Core 候选的实际指令与资源

从与计时相同的 GPU 架构二进制中定位目标 kernel，记录反汇编指令和每线程寄存器、栈、共享内存。静态指令数描述编译产物，动态执行次数、实际驻留和瓶颈需要计数器、启动轨迹或独立验证。编译后的操作形态与源码名称有差异时，以目标卡上的指令与计时解释结果。

KLD 的 S4 PTX 候选在 SM120 上包含 S8 IMMA 指令。整步 kernel 的寄存器预算从默认构建的每线程 101 个增至 138 个。它通过冻结正确性检查，三档绝对延迟仍上升。这个实验帮助区分了指令表示、编译资源和实际收益。 [默认构建资源](../../projects/pro6000_KLD/runs/r48/resources.log) · [整数候选资源](../../projects/pro6000_KLD/runs/r50/resources.log) · [端到端计时](../../projects/pro6000_KLD/runs/r50/benchmark.log)

带临时激活量化的候选可用来定位成本和检查数值余量。若任务固定激活精度，保留原始精度的正式候选，并单独登记低精度实验及结果。 [PTX MMA 指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

同一算子有多个编译变体时，用 `cuobjdump` 按实际计时的入口符号过滤，保存产物 SHA-256、各操作码静态条数和资源。同样搬运数据和执行 MMA 时，减少指令可能伴随寄存器增长。KLD R99 字节置换变体的静态 SHF 从 924 降为 348、LOP3 从 1,468 降为 892，HMMA 仍是 224，寄存器从每线程 96 增到 102。R100 重新分派准备工作后寄存器降到 84，栈从 32 B 增到 176 B。 [入口与静态资源对照](../../projects/pro6000_KLD/runs/r102/sass.json) · [PTX 字节置换](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prmt)

同一动态库包含按形状选择的多个整步入口时，分别归档每个入口的寄存器、栈和指令。KLD R145 保留 16 行递归状态后，普通和长上下文入口均为 100 个寄存器及 32 B 栈，旧默认两入口均为 102 个寄存器及 32 B 栈。寄存器实测取决于最终编译分配。[R154 两入口静态对照](../../projects/pro6000_KLD/runs/r154/sass.json)
