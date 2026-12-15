# R020 after：自定义iterator缺少一元访问常量，编译仍未完成

真实launcher记录从2026-12-13T10:42:46Z至10:44:22Z，exit 1。`paired-c004-c008/compare.log`保留完整错误：外层`OutputTileThreadMap`要求内部thread map提供`kElementsPerAccess`，定义的`FragmentMap`遗漏该成员；后续`Array<Element, error-constant>`、`PredicatedTileIterator`不完整和store实例化错误均由该缺失级联而来。没有compare.json，没有nominal、计时或speedup。

公开API删除private访问使此前R019接口错误不再出现，但这不等于已经完成实现验证。原始`solution.py`和`moe_fused_silu.cu`已备份在`failed-source/`，随后只在`FragmentMap`显式增加`kElementsPerAccess=1`，仍是一元BF16写入，不改变pair reduction计算、mainloop、theorem或第二段。

R021沿用相同fragment对齐iterator和半宽D地址方案。为了省去未修改C004的重复构建，可使用R020已有的torch/CUDA增量build目录，C008的source变化应重建；源hash、launcher命令与原始失败日志单独保存。不把增量构建视作正式官评的替代。
