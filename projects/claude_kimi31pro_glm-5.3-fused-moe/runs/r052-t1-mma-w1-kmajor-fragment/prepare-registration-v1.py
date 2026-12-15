"""Register the verified R052 failed joint-speed result, without an official trajectory point."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
probe = json.loads((run / "probe-build-result-v1.json").read_text())
assert not manifest["passed"] and not probe["timing_gate"]["passed"]
assert manifest["correctness"]["h20a_passed"]
assert manifest["timing"]["h20b_passed"] is False
assert len(manifest["files"]) == manifest["file_count"]
record_id = manifest["id"]
assert not (project / "observability/iterations" / (record_id + ".json")).exists()
assert not (run / "registration-input-v1.json").exists()
record = {
    "schema_version": 1, "id": record_id, "project": "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 52, "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1 K-major fragment：数值通过，0.911765/0.380928ms联合门限失败",
    "summary": (
        "R052将W1 fragment从[E,N/8,K/16,32,4]改为[E,K/16,N/8,32,4]，保持每tile的BF16 ABI、"
        "两CTA half-K、单FP32 loop-carried链、ordered finish、W2及九路combine。真实SM120对象"
        "W1/W2均40 registers、理论6 CTA/SM、0 stack/local；W1地址指令变化，W2不变。"
        "正式T=1 18/18数值通过、全finite且bad_elements=0；五轮AB/BA共150 samples，3/5时钟有效。"
        "C010 median 0.4177919924259186ms，候选0.38092800974845886ms，时间比0.9117647457448665，"
        "同时不满足<=0.90和<=0.350ms，不晋级。"
    ),
    "workload": (
        "固定真实GPU UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36、SM120，冻结C010/reference、"
        "原tolerance、seed42/123/456的三项stress。真实8 routed+shared的全weight BF16预排列"
        "仅在正确性/timing前，所有GEMM、routing和output保留。性能为seed2026，每实现每轮10 warmup、"
        "15 CUDA-event samples、每sample前128MiB L2 flush；保存所有150样本和无效轮次，无最佳样本选择。"
        "这是T=1 H20诊断，不是native54或官方六shape。"
    ),
    "status": "failed", "comparison_key": None,
    "baseline_id": "round-051-t1-mma-w1-launch-bound-ablation-01",
    "metrics": {"peak_fraction": None},
    "targets": {"strict_public_peak_fraction_exclusive": 0.144, "strong_peak_fraction_exclusive": 0.15,
                "beat_public_0_1440": False, "beat_strong_0_1500": False},
    "decision": (
        "H24的真实权重布局/访存地址改变通过全部主数值，但联合速度门限失败，未产生生产候选。"
        "不因为接近0.90而放宽门限，也不将0.380928ms宣称优于0.35ms。下一候选H25将"
        "用一个对齐uint4载入两个连续K16 fragment，按原K次序依次MMA并保留单FP32累加链，"
        "实际检查128-bit LDG、零spill、所有数值和同频计时；不重复R047双accumulator。"
    ),
    "limitations": (
        "本轮没有NSYS/NCU或kernel-level breakdown，不能从whole-call median推导W1/W2收益。"
        "无硬件counter时不能声称DRAM、stall、cache hit、active occupancy或MFU；逻辑权重字节/时间"
        "不是实测DRAM带宽。与R050历史相同median数值不等于相同W1阶段时间或相同时钟窗口。"
        "host-only preparation和launcher路径错误保留，均发生在真实kernel之前；verifier的"
        "两记录计数bug修正后从原始probe重算，没有改变protocol/样本。"
        "没有native54、memcheck、9 audit、官方六shape、C011或官方peak_fraction。"
    ),
    "stages": [
        {"name": "independent_kmajor_sources_and_hashes", "status": "completed"},
        {"name": "real_sm120_compile_resource_sass_no_spill", "status": "completed"},
        {"name": "cuda_unit_one_test_zero_skip", "status": "completed"},
        {"name": "formal_18_numeric_records", "status": "completed"},
        {"name": "five_abba_rounds_all_150_samples_and_clock_boundaries", "status": "completed"},
        {"name": "joint_090_and_0350ms_speed_gate", "status": "failed"},
        {"name": "production_native54_memcheck_audit_official_six_shape", "status": "skipped"},
    ],
    "evidence": sorted(set(list(manifest["files"]) + list(manifest["source"]["canonical"].values())
                           + [str(run.relative_to(root)) + "/evidence-manifest-v1.json",
                              str(run.relative_to(root)) + "/evidence-generator-v1.log",
                              str(run.relative_to(root)) + "/evidence-generator-v1.log.launcher.json"])),
    "knowledge_refs": [], "knowledge_uses": [], "change_refs": [],
    "hypothesis": "同一K tile八个相邻N tile的warp片段连续能否改善W1。实际地址指令与R050不同、正确性通过，但whole-call联合速度门限失败；未测量独立的kernel瓶颈或硬件counter。",
    "formal_correctness_records": 18, "formal_timing_samples": 150,
    "candidate_created": False, "official_peak_fraction": None,
    "raw_probe_sha256": sha(run / "probe-v1.json"), "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
assert all((root / path).is_file() for path in record["evidence"])
(run / "registration-input-v1.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"id": record_id, "status": "failed", "peak_fraction": None,
                  "formal_correctness_records": 18, "formal_timing_samples": 150,
                  "evidence_count": len(record["evidence"]), "knowledge_uses": []}, indent=2, ensure_ascii=False))
