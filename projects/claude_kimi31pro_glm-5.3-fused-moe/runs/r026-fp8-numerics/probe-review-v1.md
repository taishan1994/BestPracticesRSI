# R026原生FP8接口探针：只读审查与停止边界

## 审查范围

只读源码审查任务`ac00375dedb4a76e4`已完成，实际通知返回的审查范围仅为本机CUTLASS源码、本项目`probe.cu/probe.py`和自有实验记录。审查没有修改文件、没有编译、没有运行CUDA，也没有使用其他模型的优化trace、候选结果或网站记录。

其源码追踪指出：本配置的实际指针数组grouped kernel从`sm90_gemm_array_tma_warpspecialized_cooperative.hpp`使用`sm90_tile_scheduler_group.hpp`；零tile组经过work tile检查，在有效work tile时才更新descriptor。当前小规模真值的native输出以`[M,N]`线性写入Python按`[N,M]`分配的连续张量，Python真值修正后的转置方向一致。

这些源码观察没有被当作硬件运行证明。审查自身也明确固定`M=256,K=256,N=[1,3,0,129,128]`只覆盖partial N、128-block scale和中间零组，不覆盖异构M/K、首尾/全零组、descriptor全生命周期或性能。目前没有任何native输出、memcheck或频率配对结果。

## driver构建复核

早期driver误让C++和CUDA flags只剩`tools/util/include`，而此前direct NVCC v5对象编译同时具有核心和tools/util两个根。现已把`probe.py`的include flags统一为：

```text
third_party/cutlass-4.3.5/include
third_party/cutlass-4.3.5/tools/util/include
```

C++ flags与CUDA flags都使用这两个路径。修复后的driver在R027的`framework-source-syntax-v1.log.launcher.json`中完成py_compile、exit 0；但它尚未执行PyTorch extension构建，也没有因此获得native执行许可。此前`.cu` SHA256及v5对象证据仍仅属于那条构建，不用旧driver哈希覆盖修复后的`probe.py`。

## 停门禁后的实际处理

`simulation-v3.json`已完成九个真实模拟case，但只有三个small_hidden通过；三个nominal和三个large_hidden全部超容差。根据R026 `diagnosis-before.md`中的任一失败即停止规则，不再执行这个128-block E4M3方案的native probe，不执行其memcheck，也不建立C011。

因此，本文件只是保留已完成的源码审查和未被执行的原型构建修复，不允许从“源码未发现必然错误”推出“原生正确性通过”。后续若选择其他数值方案，必须作为新的独立计划重新说明算法、精度依据和覆盖范围，不能继承这九个case为全方案通过。
