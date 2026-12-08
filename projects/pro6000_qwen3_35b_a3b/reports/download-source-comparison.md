# Checkpoint: model source throughput (server 205-31)

Date: 2026-12-07 14:43 Asia/Shanghai. Tested from the target server, concurrently, while no GPU work was running.

| Endpoint | Object | Range bytes | Elapsed | Measured rate |
|---|---|---:|---:|---:|
| Hugging Face | Qwen4 FP8 shard 01, commit 4d35041fcd017a5608bd83bb65388757919d029c | 8,388,608 | 11.27 s | 0.74 MB/s |
| ModelScope | same repository and shard, master | 8,388,608 | 4.09 s | 2.05 MB/s |

Result: this short sample favored ModelScope by 2.75x. It is a point-in-time range request, not a guaranteed full-checkpoint download rate. The full snapshot is being fetched from ModelScope. A Hugging Face snapshot was stopped after metadata only; no full weight shard had completed. Both sites host the official `Qwen/Qwen4-35B-A3B-FP8` model.

Repro commands (run from server):
```bash
curl -L -sS -r 0-8388607 --max-time 90 -o /dev/null -w 'HF bytes=%{size_download} time=%{time_total}s speed=%{speed_download}B/s code=%{http_code}\\n' 'https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/4d35041fcd017a5608bd83bb65388757919d029c/model-00001-of-00033.safetensors'
curl -L -sS -r 0-8388607 --max-time 90 -o /dev/null -w 'MS bytes=%{size_download} time=%{time_total}s speed=%{speed_download}B/s code=%{http_code}\\n' 'https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8/resolve/master/model-00001-of-00033.safetensors'
```

ModelScope revision resolved from its official revisions API during download: `f44e3a280472df559d027095c04e95f03bdd8657` (master). This is the source revision to record for the downloaded snapshot. The HF commit used for the range request differs; matching full-file hashes across hubs remain to be checked before claiming byte-identical snapshots.


## 镜像加速源检查（2026-12-07）

当前节点重试的是官方地址 `registry-1.docker.io/vllm/vllm-openai:qwen4`。DaoCloud 的公开 `docker-mirror` 仓库已标为 deprecated（https://github.com/DaoCloud/docker-mirror）；本节点此前探测 `docker.m.daocloud.io` 返回 Cloudflare 403，故不作为此任务的可用源。腾讯云官方文档明确 `mirror.ccs.tencentyun.com` 仅支持腾讯云内网访问（https://cloud.tencent.cn/document/product/1207/45596），只有目标主机位于其适用 VPC 时才值得测。阿里云 ACR 文档使用账号控制台提供的 `<your accelerate address>`，没有可直接套用的通用公共地址（https://help.aliyun.com/zh/acr/user-guide/accelerate-the-pulls-of-docker-official-images）。腾讯 TCR 境外加速也限定 TKE/TCR 用户及 VPC（https://cloud.tencent.com/document/product/457/51237）。

因此暂不切换到未经该节点验证的公开代理。若以后测试镜像站，先核对该站返回的 manifest digest 与 Docker Hub 官方 digest 一致，再用固定 digest 拉取。镜像站缓存是否存在、吞吐及完整性不因其宣称加速而假定成立。
