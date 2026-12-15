"""Prepare the R051 static failure Dashboard record, with zero formal compute."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
assert not manifest["passed"] and manifest["status"] == "failed_static_gate_no_formal_compute"
assert manifest["timing"]["main_samples"] == manifest["correctness"]["main_records"] == 0
assert json.loads((run / "evidence-generator-v1.log.launcher.json").read_text())["exit_code"] == 0
record_id = manifest["id"]
assert not (project / "observability/iterations" / (record_id + ".json")).exists()
assert not (run / "registration-input-v1.json").exists()
record = {
    "schema_version": 1, "id": record_id, "project": "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 51, "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1 launch-bound消融：no-cap与cap6指令相同，静态准入拒绝",
    "summary": (
        "R051仅移除R050的__launch_bounds__(THREADS,First?6:1)中minBlocksPerSM部分，保持compact"
        "partial、half-K、单loop-carried FP32 accumulator链及完整W1/finish/W2/combine。真实SM120结果"
        "W1仍为40 registers/API理论6 CTA/SM、stack/local=0，预登记<=5条件失败。W1及W2均104条指令"
        "逐条等于R050 cap6；finish/combine指令也相同。因此取消该编译目标没有产生新机器指令，不能将"
        "此前跨窗口表现差异归因于该开关。停止在unit/formal forward前，没有C011或官方分数。"
    ),
    "workload": (
        "固定GPU UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36、SM120/188SM，真实T=1 BF16 source/object"
        "与resource/SASS分析，无forward/correctness/timing。原计划主C010/no-cap五轮AB/BA加C010/cap6"
        "诊断共300 samples；静态拒绝后0样本执行，不存在选取或删除。理论6 blocks不是实测occupancy。"
        "没有native54/memcheck/9 audit/官方六shape。"
    ),
    "status": "failed", "comparison_key": None,
    "baseline_id": "round-050-t1-mma-w1-compact-partial-01", "metrics": {"peak_fraction": None},
    "targets": {"strict_public_peak_fraction_exclusive": 0.144, "strong_peak_fraction_exclusive": 0.15,
                "beat_public_0_1440": False, "beat_strong_0_1500": False},
    "decision": (
        "H23的no-cap API=6而不是<=5，静态gate失败。逐条指令对比又证实该变量未改变W1机器代码；"
        "即使怀疑其性能意义也不得越过预登记gate继续probe，更不能将0 forward的静态对象包装成收益。"
        "下一次设计必须改变实际计算/独立累加或访存调度，并再次从静态、unit、18条主数值和同频性能测试开始。"
    ),
    "limitations": (
        "这是静态失败，H20a/H20b not evaluated。0次unit、0条正式数值、0个正式timing sample；"
        "没有median、speedup或kernel breakdown。instruction-body相同不等于whole binary/SASS相同；"
        "没有硬件counter。前四次analyzer在编译前停止；v5实际SM120编译后因旧so dump名失败，v6获得真实"
        "转储后遇到report NameError，v7校验静态转储不变得到最终gate拒绝。host-only verifier前两次分别"
        "修复ROOT层级和显式cap.so路径；所有这些helper错误都不是kernel运行或数值失败，日志/源码均保留。"
        "没有网站/其他优化trace，knowledge_uses为空。"
    ),
    "stages": [
        {"name": "independent_no_cap_sources_and_frozen_cap6_identity", "status": "completed"},
        {"name": "real_sm120_object_and_resource_query", "status": "completed"},
        {"name": "four_kernel_instruction_body_comparison", "status": "completed"},
        {"name": "preregistered_theoretical_at_most_five_gate", "status": "failed"},
        {"name": "unit_27_numeric_records_and_300_timing_samples", "status": "skipped"},
        {"name": "native54_memcheck_audit_official_six_shape", "status": "skipped"},
    ],
    "evidence": sorted(set(list(manifest["files"]) + list(manifest["source"]["canonical"].values())
                           + [str(run.relative_to(root)) + "/evidence-manifest-v1.json",
                              str(run.relative_to(root)) + "/evidence-generator-v1.log",
                              str(run.relative_to(root)) + "/evidence-generator-v1.log.launcher.json"])),
    "knowledge_refs": [], "knowledge_uses": [], "change_refs": [],
    "hypothesis": "检验compact partial下W1 minBlocksPerSM=6是否单独改变正确性/速度。no-cap源无该目标但真实对象仍为40 registers/API 6且指令完全不变；five-CTA预登记不通过，0 forward。",
    "formal_correctness_records": 0, "formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None, "raw_probe_sha256": None,
    "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
assert all((root / path).is_file() for path in record["evidence"])
path = run / "registration-input-v1.json"
path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"registration": str(path.relative_to(root)), "id": record_id, "status": "failed",
                  "peak_fraction": None, "formal_correctness_records": 0, "formal_timing_samples": 0,
                  "evidence_count": len(record["evidence"]), "knowledge_uses": [],
                  "candidate_created": False}, indent=2, ensure_ascii=False))
