# R005：启动失败目录预检

## 实际结果

`result.json` 显示 `official_check` 仅运行2.446309秒后 exit1，`check.log` 的唯一失败是：

`FAIL: import error: [Errno 2] No such file or directory: '.../runs/r005-c004-official/build/lock'`

这是输出/JIT目录初始化失败，**没有模型正确性比较，更没有官方计时或分数**。不能把它标记成C004的数值失败，也不能把局部nominal说成54组合已通过。

## 最小框架修复

- `benchmarks/tools/run_eval_pipeline.py` 加入 `prepare_output_directories(run, build)`，在官方扩展加载之前用 `mkdir(parents=True, exist_ok=True)` 创建两边父目录。
- 新评测 `result.json` 记录 `evaluation_pipeline_sha256`，与既有candidate/reference/check/benchmark源hash分开。
- `tests/test_moe_eval_pipeline.py` 新增嵌套临时目录和重复创建测试。
- 完整仓库CPU unittest **40项全部通过**，日志在 `reports/official-preflight-tests.log`。
- 新流水线工具hash：`afcbcf220e821a140e2242f4dc598875587c950c47dd3f730176f57f58c5c1de`。

## 隔离重试

不覆盖本目录的失败log、headers或result。使用 `runs/r006-c004-official-build-fix/`，同一冻结C004，先完整54 correctness，再独立audit，最后原始六档benchmark。对新结果尚未作任何完成或晋级声明。

生产/官方基线仍为C001 `0.0908`。
