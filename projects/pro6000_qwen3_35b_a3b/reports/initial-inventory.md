# Initial machine observation (node 205-31)

Observed 2026-12-07 14:37 Asia/Shanghai over SSH; user reports prior hardware acceptance completed, so no whole-node test was repeated.

- GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition, UUID `GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c`, 97,344 MiB free, 0% utilization at observation.
- Single GPU assignment for this experiment: physical GPU 0 only.
- GPUs 4–7 were occupied by an unrelated vLLM service (roughly 78 GiB/card); GPU 3 had MIG enabled. Those devices are excluded.
- Host RAM: 1.0 TiB total, 695 GiB available.
- `/data`: 161 GiB free at observation. Qwen FP8 snapshot is expected to require roughly 60 GB on disk; leave existing data untouched.
- Existing local Python had no PyTorch. Reuse container runtime; vLLM `qwen4` image is being pulled.
- No Qwen4 target checkpoint existed in inspected existing model directories.

This is a scoped resource and safety observation, not a replacement hardware acceptance report.
- Official vLLM image `docker.m.daocloud.io/vllm/vllm-openai:qwen4`: amd64 manifest digest `sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`, 41 layers, 9.03 GiB compressed. Pull via the Daocloud mirror is in progress; the digest and reported layer sizes came from its registry manifest API.
- The Daocloud image blob endpoint returned Cloudflare HTTP 403 (`error code: 1010`) on a direct ranged probe, and its pull had no outbound TLS sessions. Switched the image pull to explicit `registry-1.docker.io/vllm/vllm-openai:qwen4`; at 2026-12-07 15:17 Asia/Shanghai, Docker registry CDN connections were established and root filesystem free space had decreased by about 43 MiB since 15:10, indicating a slow but active transfer. Keep tracking disk headroom.
