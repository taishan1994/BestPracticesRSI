"""Prepare one failed R054 iteration record without adding an official point."""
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
assert manifest["id"] == "round-054-t1-mma-w1-pair128-u2-01"
assert manifest["passed"] is False and manifest["correctness"]["h20a_passed"]
assert manifest["timing"]["h20b_passed"] is False
assert manifest["profile"]["custom_kernel_count"] == 60
assert manifest["profile"]["formal_timing_samples"] == 0
assert manifest["parent"]["files_revalidated"] == 28
assert manifest["parent"]["changed_or_missing_files"] == []
assert manifest["file_count"] == len(manifest["files"])
assert not probe["candidate_created"] and probe["official_peak_fraction"] is None
record_id = manifest["id"]
assert not (project / "observability/iterations" / (record_id + ".json")).exists()
assert not (run / "registration-input-v1.json").exists()
canonical = [str(((root if kind == "unit" else project) / path).relative_to(root))
             for kind, path in manifest["source"]["canonical"].items()]
extra = [str(run.relative_to(root)) + "/" + name for name in
         ("evidence-manifest-v1.json", "evidence-generator-v2.log",
          "evidence-generator-v2.log.launcher.json")]
record = {
    "schema_version": 1, "id": record_id,
    "project": "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 54, "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1双K16读取两段展开：18条数值通过，0.939394/0.380928ms联合门限失败",
    "summary": (
        "R054仅把R053的W1主循环unroll 4降为2，保留pair128两个原序K16 BF16 fragment、"
        "单FP32链、half-K partial、fixed-order finish、W2及九路combine。真实timed SM120对象"
        "W1/W2均40 registers、理论6 CTA/SM、零stack/local；unit 1 test/1.104s通过。"
        "18/18主数值全finite且bad_elements=0，五轮150 samples中4轮同频有效。"
        "C010 median 0.4055039882659912ms，R054 0.38092800974845886ms；时间比"
        "0.9393939906173951>0.90且候选>0.350ms，两项速度门限均失败。"
    ),
    "workload": (
        "固定真实UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36、SM120，冻结C010/reference/"
        "tolerance，seed42/123/456三stress；真实8 routed+shared、动态ids、所有BF16权重及输出。"
        "seed2026五轮AB/BA，每实现每轮10 warmup+15 CUDA-event samples，每sample前128MiB "
        "L2 flush，保留所有150 samples和一轮2272→2280无效时钟数据。这是T=1 H20诊断，"
        "不是native54或官方六shape。额外NSYS每实现10 warmup+15 NVTX调用，仅60 custom kernels"
        "诊断；profile clocks 2295→2272、无逐sample flush，NVTX含finite check，不产生新正式样本。"
    ),
    "status": "failed", "comparison_key": None,
    "baseline_id": "round-053-t1-mma-w1-pair128-01",
    "metrics": {"peak_fraction": None},
    "targets": {"strict_public_peak_fraction_exclusive": 0.144,
                "strong_peak_fraction_exclusive": 0.15,
                "beat_public_0_1440": False, "beat_strong_0_1500": False},
    "decision": (
        "H26获得单FP32链的128-bit W1实现、40 registers及18条数值通过，但联合速度门限失败，"
        "不放宽门限、不晋级。NSYS的15次labelled调用证实W1→finish→W2→combine共60个"
        "custom kernels，median分别207812/3008/100034/4672ns；优先诊断主W1及串行依赖，"
        "而不是再试同一unroll。前先排除已有实现重复，新结构单独预登记、对象核验和完整H20；"
        "不把不同窗口的局部profile差值当作可保证的端到端launch收益。"
    ),
    "limitations": (
        "profile无逐sample flush且起止频率不同，NVTX含finite检查，不能将phase和与正式"
        "0.380928ms之差称作host/launch开销。没有NCU counter、实测active occupancy、DRAM/"
        "cache/stall或MFU；logical weight bytes/s不是DRAM带宽。v1 extractor因StringIds名称"
        "未解码失败，v2保留raw IDs并完成30 ranges/330 kernel rows/60 custom kernels验证；"
        "原错误及generator主机别名错误均保留。AGENTS.md误写事件已从完整先前Read逐字节恢复并"
        "记录sha256，没有无效内容执行或实验数据改变。无native54、memcheck、9 audit、官方六shape、"
        "C011或peak_fraction；Dashboard只做记录，不增加官方轨迹点。"
    ),
    "stages": [
        {"name": "independent_pair128_u2_sources_and_hashes", "status": "completed"},
        {"name": "real_sm120_128bit_w1_single_chain_no_spill", "status": "completed"},
        {"name": "cuda_unit_one_test_zero_skip", "status": "completed"},
        {"name": "formal_18_numeric_records", "status": "completed"},
        {"name": "five_abba_rounds_all_150_samples_and_clock_boundaries", "status": "completed"},
        {"name": "joint_090_and_0350ms_speed_gate", "status": "failed"},
        {"name": "read_only_profile_correlation_and_phase_attribution", "status": "completed"},
        {"name": "production_native54_memcheck_audits_official_six_shape", "status": "skipped"},
    ],
    "evidence": sorted(set(list(manifest["files"]) + canonical + extra)),
    "knowledge_refs": [], "knowledge_uses": [], "change_refs": [],
    "hypothesis": "两段展开在保留128-bit W1 B读取和单FP32链时可回到40 registers/理论6 CTA并改善端到端；资源与数值成立，但0.939394时间比和0.380928ms均未达联合门槛。局部profile只能定位，不能证明另一窗口的收益。",
    "formal_correctness_records": 18, "formal_timing_samples": 150,
    "profile_custom_kernel_observations": 60, "profile_formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None,
    "raw_probe_sha256": sha(run / "probe-v1.json"),
    "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
assert all((root / path).is_file() for path in record["evidence"])
(run / "registration-input-v1.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"id": record_id, "status": "failed", "peak_fraction": None,
                  "formal_correctness_records": 18, "formal_timing_samples": 150,
                  "profile_formal_timing_samples": 0,
                  "evidence_count": len(record["evidence"]), "knowledge_uses": []},
                 indent=2, ensure_ascii=False))
