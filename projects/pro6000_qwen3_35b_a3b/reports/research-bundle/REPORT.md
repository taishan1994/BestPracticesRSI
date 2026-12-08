# Qwen4-35B-A3B 单卡选型

DeepResearchRSI 契约版本 e23a8ef7b855be82208de587e4c0c3eef5a51d89。

官方生成配置明确选择一张 RTX Pro 6000 [c-recipe]。默认 FP8 配方使用 vLLM Qwen4 镜像、TP=1、NVFP4 KV 和 MTP=3。vLLM 的 Day-0 说明记录了 SM12x 的 CAKE 路径 [c-day0]。据此选定 vLLM 官方 RTX Pro 6000 配方作为首个目标节点对照。

配方覆盖 RTX Pro 6000 产品族。Server Edition 的绝对速度、候选排名和负载表现待本地测量。源文件、HTTP 抓取时间、证据位置和快照 SHA256 随本目录保存。
