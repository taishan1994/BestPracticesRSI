# 保留一次验证死锁及取消状态

第一次device-group-contract-tests.log运行中，CPU地址契约5项测试和launcher前3项已完成并显示ok，新增test_metadata_is_visible_while_child_is_running无法结束。原因是self.assertIsNotNone(running, process.communicate()[1])中的第二参数会先求值：父测试等待子进程退出，而子进程等待测试释放release文件。这不是CUDA、CUTLASS、device-group地址或官方计时失败。

工具超时转为后台后，已显式停止任务b259lmb3j。原始日志停留在第八个测试的...，没有Ran ... OK结论；对应launcher.json保留finished_at: null和exit_code: null。这表示没有观查到完成记录，不证明进程仍存活，也不作为通过证据。

修正后的测试不再用提前communicate作为断言消息，子进程等待release文件，并有超时、独立process group和清理。其后使用新的日志路径重跑，最终结果见device-group-contract-tests-final.log；没有覆盖原始失败日志。
