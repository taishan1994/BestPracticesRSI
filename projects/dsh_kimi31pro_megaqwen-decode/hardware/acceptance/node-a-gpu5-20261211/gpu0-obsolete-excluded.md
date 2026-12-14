# GPU0 盘点隔离说明

用户原指定GPU0，后续明确改为GPU5。这里仅保留排除原因：2026-12-11T02:58–03:03Z，GPU0曾有外部vLLM worker和75–95GiB占用，停止/驱逐未获授权，也未做任何硬 件满载或本项目的可比性能测试。不得把GPU0测试或占用状态解释为GPU5情况。

GPU0 UUID: GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c。新有效目标只有 GPU5 UUID GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b。
