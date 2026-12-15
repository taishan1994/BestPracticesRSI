# R026接口探针：构建诊断（不是GPU数值验收）

## 已验证范围

`probe-compile-v5.log.launcher.json`记录了完整NVCC命令、2026-12-13T15:06:07.581762+00:00至15:07:14.426565+00:00的构建，以及真实exit_code=0。该命令包括核心CUTLASS、tools/util、Torch和Python头文件，`-arch=sm_120`，编译出3,882,240-byte对象。当前CUDA、driver Script、数值helper与对象的SHA保存于`probe-source-verification.log`。这不运行CUDA，也不解释native性能。

编译通过的具体配置为SM120 tensor-op grouped GEMM，E4M3 A/B，BF16 C/D，FP32 accumulator/scales，128x128x128 MMA，单cluster，`Sm120BlockwiseScaleConfig<1,1,128,K,K>`。A是RowMajor `[M,K]`，B是ColumnMajor `[N,K]`，D为RowMajor `[M,N]`。scale按每个A/B行、每128 reduction元素独立保存。这里只证明类型和实现可以实例化并生成对象，不证明problem shapes、descriptor内容或硬件执行。

## 保留了哪些失败与修复

1. `probe-compile.log`误将仓库级`third_party`放在项目目录下，核心`cute/tensor.hpp`不可见。
2. `probe-compile-v2.log`找到核心include，但误用不存在的`cutlass/util/packed_stride.h`。本机文件实际是`tools/util/include/cutlass/util/packed_stride.hpp`，还需把tools/util include根加入命令。
3. `probe-compile-v3.log`缺少Python development header；下一次命令使用`sysconfig.get_paths()['include']`加入真实路径。
4. `probe-compile-v4.log`度过模板类型阶段，但因临时对象成员表达式产生的reference类型而失败。改为先声明`typename Gemm::Arguments arguments`，再使用`decltype(arguments.epilogue.thread)`，与本机87c示例的声明形式一致。
5. 上机前代码复核修正driver对native输出方向的处理：Python的`block_scaled_matmul`原本返回`[M,N]`，现以`.t().contiguous()`为探针的`[N,M]`输出保存真值。这个修正没有native执行结果，不能称为通过。
6. driver新增host-problem-shapes provided/omitted/both选项；正式探针将以独立进程分别检查两个分支，不允许一个失败的CUDA context隐藏另一个分支结果。输出保存每个call的checkpoint，非零cases不被静默跳过。

## 与数值helper的关系

CPU fixture在`simulation-unit-tests-v3.log`中有5项通过；新增case选择回归后，`simulation-unit-tests-v4.log`因测试import路径错误失败，`simulation-unit-tests-v5.log`修正路径后有6项通过。量化与block matmul语义没有被这次metadata修复改变。

原FP8模拟器错误把带candidate后缀的目录名传给exact-name stress表，实际只会返回nominal。现已读取`problem.yaml`的真实`name`，并通过`required_stress_cases`断言nominal/small_hidden/large_hidden三者都存在；环境或metadata导致case缺失会fail-closed。模拟JSON将显式保存effective problem name和case names。此回归修复已经登记`glm-kernel-stress-case-selection`，但GPU九组合模拟仍未执行。

## 五向诊断边界

- **计算**：编译配置包含真实FP8 blockwise类型；尚无输出、精度或SiLU/second-stage MoE检查。
- **访存/布局**：scale storage和TN方向已经按源代码构造，实际布局、descriptor和unaligned小组运行情况未知。不能把权重减半直接写成已测带宽收益。
- **调度**：测试固定M=256、K=256，仅N=1/3/0/129/128异构，覆盖单元素、边界、非整块和零组；不声称覆盖异构M/K、所有CUTLASS schedule或完整MoE。
- **重叠**：prototype显式同步，仅用于小真值；不测量异步执行与overlap。
- **通信/生命周期**：prototype仍由host构造并上传小型metadata，不是完整device-metadata MoE。tensor和TMA workspace本机保持到显式stream同步结束；真实MoE的异步cache保留仍需候选验证，而非由编译推断。

## 后续硬门禁

在GPU6其他实验结束后，串行完成同一helper的九组合精度模拟；全部通过才执行原生分支真值。两个分支完成后运行memcheck。任一模拟case失败，停止具体128块E4M3方案。原生小规模通过也仍不能产生C011、官方分数、频率配对或成绩轨迹点。

正式C010的局部诊断、54组合check和9项独立audit是另一条已验证路径；其官方benchmark尚未在本报告产生时完成。本报告不读取也不预测它的六档总分，不以任何诊断speedup替代正式peak fraction。
