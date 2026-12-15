# R018启动器预检补充

首次启动器CPU测试保存为`reports/logged-launcher-tests-initial.log`：三个子测试中，嵌套目录/exit-code测试失败于严格合并流顺序；输入代码先`print('out')`、后写stderr，stdout被重定向到file时有缓冲，合并输出顺序可以是`err,out`。辅助工具的接口只承诺保留两个流，不承诺跨stdio缓冲流的写入先后，因此把断言改为集合相等。`existing log拒绝执行子进程`与`缺少命令拒绝`两个子测试已存在并覆盖防覆盖。

本次单元测试失败发生在`&&`启动链中，所以没有调用实际comparison或创建候选build/log；C008仍然没有CUDA输出可以解释。修正后重新执行三个CPU测试，实际通过后才由相同后台命令起动comparison。辅助工具测试与candidate/baseline的source hashes分别记录，CUDA候选未因该测试改变。
