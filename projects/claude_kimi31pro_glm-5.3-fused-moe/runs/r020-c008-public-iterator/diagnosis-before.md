# R020：C008公开iterator写入修复与完整配对

## 待证假设

R019真实失败仅来自独立epilogue使用本机CUTLASS不公开的iterator成员。改用公开API并保持融合计划不变，验证可编译且数值正确后，检验C008是否相对C004在相同完整时钟括号下有稳定整步收益。

修复使用自定义`OutputTileThreadMap`：每个lane的基础row为`64*warp_m + lane/4`，基础channel为`64*warp_n + 2*(lane%4)`；iterations是8 rows x 8 columns，步长均为8。每个fragment pair先独立BF16 round-trip，再用FP32计算SiLU(gate)*up并写BF16。物理row address的column偏移除以2，`ldd=2048`。iterator mask基于原始4096列的问题创建，且在地址转换前设置；4096为偶数，gate/up pair不会跨最后一列。这里不凭索引公式宣布正确，T=1与长、非整块情况必须经真实输出与末行/末专家边界检查。

## 验证与晋级

`run_logged.py`先创建R020日志父目录并完整传入`--project`；独立build目录不复用R019失败build。真实GPU6 UUID，T=1/8192/1000/512，seed 2026，C004/C008共享同一份GPU reference state_dict，双方10 warmup、15 samples x 3 rounds、交错AB/BA，每样本128MiB L2 flush。每个call前后SM/memory/event reasons三态必须整轮完全一致才用于speedup，监视不是锁频或连续稳态证明。

若编译/nominal失败，区分接口、地址和性能；若无一致合格轮收益，not_promoted并回退。任何局部成功都不替代六shape x三seed x三case、9项route/state audit和原始六档官评。官方轨迹在真实官评前仍只有C001 0.0908和C004 0.0939。

CPU pair packing helper修正了shared参数名，CPU fixture补回expert batch维；其测试的真实结果单独记录，不把helper通过扩展为CUDA输出通过。
