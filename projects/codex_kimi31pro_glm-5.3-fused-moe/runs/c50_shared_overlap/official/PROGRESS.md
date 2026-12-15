# C50 当前原 checker 进度

- 源：`dc13605fcc0ca83ac2fbeb559e8899976d9ecd891812bf95ef89803bbf1a7bbe`。
- 二进制：`44f91a81c97955344f645870875525173e233a030e328343ffc298cba1a80445`。
- Setup：同一源码的T>1灵活build/stream包装；T1原生C40 decode不变。
- 检查工具：原始 check.py 行trace，未改oracle/weights/seed/numeric stress。
- 原进程：PID25123 / tool session 71152。
- 已完成 45/54：T4096/T4127/T1/T8192/T512 全部三seed × nominal/small_hidden/large_hidden。
- 当前：T1000初始化，剩余最后9项。尚未有最终全checker PASS和新的原生六档 benchmark.py peak_fraction。
