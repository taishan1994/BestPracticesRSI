# R017：C008融合候选——shell启动失败，未编译/未测量

C008的source预检与哈希记录已完成，但shell在启动Python之前尝试打开`paired-c004-c008/compare.log`，其父目录尚不存在，任务以`No such file or directory`退出1。因此没有扩展编译、CUDA执行、nominal结果或配对timing，本报告的执行范围只到这一失败边界。

这与R008暴露的外部重定向边界相同：R011已把`prepare_output_directories()`放入`compare_moe.py`，在参数解析后创建output父目录与JIT build目录；但shell必须先成功创建命令的stdout/stderr file，Python才有机会调用该函数。代码内的修复不能覆盖启动之前的shell步骤。

保留`diagnosis-before.md`、本文件、source/tool hashes和source-vs-C004差异。下一次R018使用同一C008 hash与相同目标协议，显式先创建日志/build/output的公共父目录。若随后发生实际编译或数值错误，再另行保存原始输出，不能把本次shell错误归因于pair epilogue、CUTLASS或GPU性能。
