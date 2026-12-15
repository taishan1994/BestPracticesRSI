"""Prepare a schema-valid R048 failure record only from verified local evidence."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
raw = json.loads((run / "probe-v1.json").read_text())
profile = json.loads((run / "profile-analysis-v1.json").read_text())
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
previous = json.loads((run.parent / "r047-t1-mma-interleaved-accum/probe-v1.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert manifest["passed"] is False
assert manifest["status"] == "failed_h20b_closed_probe_not_project"
assert len(raw["correctness_records"]) == 18
assert all(record["passed"] and record["finite"] for record in raw["correctness_records"])
assert raw["timing"]["valid_rounds"] == raw["timing"]["paired_rounds"] == 5
assert raw["timing"]["gemv_over_baseline_time_ratio"] > 0.90
assert raw["timing"]["gemv_median_ms"] > 0.350
assert profile["capture_call_count"] == 10
assert profile["analysis_script_sha256"] == sha(run / "parse-profile-v1.py")
assert sha(run / "probe-v1.json") == manifest["build"]["raw_probe_sha256"]
assert json.loads((run / "evidence-generator-v2.log.launcher.json").read_text())["exit_code"] == 0
record_id = "round-048-t1-mma-w1-cross-cta-k-split-01"
assert not (project / "observability/iterations" / (record_id + ".json")).exists()
record = {
    "schema_version": 1,
    "id": record_id,
    "project": "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 48,
    "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1跨CTA分K：18条数值通过，相对和绝对速度门限均失败，拒绝晋级",
    "summary": (
        "R048将真实BF16 m16n8k16 W1沿K分成两个CTA：[0,2048)与[2048,4096)，每CTA"
        "一条FP32 accumulator链，输出[2,9,4096] FP32 partial；w1_finish按low+high固定顺序"
        "求和，再gate/up BF16 round-trip与FP32 SiLU*up。九路真实动态路由、shared expert、"
        "W2、down和route-weighted combine完整保留，workspace为405504B。unit-v4真实1 test"
        "通过且无skip，H20a的18条C010/R048对Torch reference全passed/finite、bad_elements=0。"
        f"H20b五组配对全有效，[2272,12481]MHz边界相同，C010 median {raw['timing']['c010_median_ms']}ms，"
        f"R048 {raw['timing']['gemv_median_ms']}ms，时间比{raw['timing']['gemv_over_baseline_time_ratio']}，"
        "同时不满足<=0.90与<=0.350ms，150个timing samples全保留。真实probe/unit整个.o/.so"
        "不同，但完整SASS一致；W1四HMMA加真实回边构成单链，W1 44 registers且无stack/local。"
        "独立NSYS十次诊断验证实际grid[576,2,1]及四kernel顺序，W1 median 254949ns，"
        "不替代正式配对或官方六shape。无C011、peak_fraction或新轨迹点。"
    ),
    "workload": (
        "实体GPU UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，SM120/188SM；"
        "shape-isolated T=1、H4096/I2048，BF16输入/权重/输出及FP32累加。H20a为seed "
        "42/123/456乘nominal/small_hidden/large_hidden，C010/reference与R048/reference"
        "共18条，沿用原tolerance，不是native54。H20b使用seed2026、同一C010 packed BF16"
        "数值来源、每实现每轮10 warmup+15 samples、每sample前128MiB L2 flush、CUDA "
        "event median、AB/BA五轮；5组边界[2272,12481]MHz相同且全部有效，150样本完整。"
        "独立NSYS为10预热和10标记forward，时钟[2280,12481]MHz；不锁频，不混合两个窗口。"
    ),
    "status": "failed",
    "comparison_key": None,
    "baseline_id": "round-027-c010-device-groups-01",
    "metrics": {"peak_fraction": None},
    "targets": {
        "strict_public_peak_fraction_exclusive": 0.144,
        "strong_peak_fraction_exclusive": 0.15,
        "beat_public_0_1440": False,
        "beat_strong_0_1500": False,
    },
    "decision": (
        "H20a通过；H20b相对和绝对门限分别失败。R048 median高于0.350ms的差距为"
        f"{raw['timing']['gemv_median_ms'] - 0.350}ms，时间比高于0.90的差距为"
        f"{raw['timing']['gemv_over_baseline_time_ratio'] - 0.90}。不能选择最佳样本、重算"
        "baseline或降低门限放行，不创建C011或增加官方轨迹点。R047数据只保留为前序事实，"
        "不与本轮不同频率窗口拼接成收益。后续若测试W1资源/调度，需要先查询真实设备上限和"
        "CUDA occupancy API并独立预登记，不将44 registers等同于实测stall/active occupancy。"
        "通过后仍需native54、memcheck、9 audit和官方六shape才能产生分数。"
    ),
    "limitations": (
        "仅为T=1独立probe，不是生产候选或项目结项；native54、memcheck、9 audit、完整候选"
        "和官方六shape均未执行，peak_fraction必须为null。逻辑选中权重452984832B除以时间"
        "不是DRAM/counter；NCU ERR_NVGPUCTRPERM未在本轮变为可用，不能声称实测stall、"
        "cache hit、active occupancy、DRAM或MFU。NSYS无GPU memory data，不再推导零流量；"
        "NVTX CPU range不是GPU elapsed。辅助错误与真实边界均保留：unit-v1是未切half-K的"
        "fixture错误，v2是新partial reference列布局错误，v3是kernel high-half activation"
        "双重偏移；v4才真正通过。旧SASS guard遗漏回边，v2 analyzer对同一SASS补全跨迭代"
        "producer/consumer。SQLite由stats=true自动生成，独立export preflight停止无export日志。"
        "证据helper初次因unit-v3的raw_log_sha256字段名而停止；随后修复helper又把含不同"
        "path的字典整体比较，均发生在manifest写入前。原始helper、快照、logs、修复审计及"
        "成功evidence-generator-v2均保留，144个manifest文件逐项有bytes/hash。"
        "没有使用其他模型或网站优化trace，没有新知识卡使用记录。"
    ),
    "stages": [
        {"name": "independent_split_k_source_and_diagnosis_preregistration", "status": "completed"},
        {"name": "unit_v1_half_k_fixture_error", "status": "failed"},
        {"name": "unit_v2_partial_n_layout_reference_error", "status": "failed"},
        {"name": "unit_v3_duplicate_activation_offset_failure", "status": "failed"},
        {"name": "unit_v4_dynamic_routes_mutation_fresh_outputs_and_half_k", "status": "completed"},
        {"name": "old_straight_line_sass_guard_stopped", "status": "failed"},
        {"name": "complete_loop_carried_single_chain_sass_and_probe_object", "status": "completed"},
        {"name": "h20a_18_numeric_records", "status": "completed"},
        {"name": "h20b_five_valid_pairs_joint_speed_gate", "status": "failed"},
        {"name": "scoped_nsys_and_readonly_correlation_analysis", "status": "completed"},
        {"name": "separate_nsys_export_guard_stopped_before_execution", "status": "skipped"},
        {"name": "failed_evidence_helper_and_successful_v2_closure", "status": "completed"},
        {"name": "c011_native54_memcheck_audit_and_official_six_shape", "status": "skipped"},
        {"name": "next_preregistered_w1_resource_and_scheduling_hypothesis", "status": "planned"},
    ],
    "evidence": [],
    "knowledge_refs": [],
    "knowledge_uses": [],
    "change_refs": ["glm-kernel-shell-safe-logged-launcher"],
    "hypothesis": (
        "跨CTA half-K single-chain调度已实际编译、通过unit和18条数值并完成五组同频配对，"
        "但两个速度条件都失败；不能保留旧结论继续复述为瓶颈。下一假设只针对W1编译资源和"
        "调度容量，先用真实设备属性与CUDA API验证，再实现并检验，不宣称未测硬件counter。"
    ),
    "previous_probe": {
        "round_id": "round-047-t1-mma-interleaved-accum-01",
        "gemv_median_ms": previous["timing"]["gemv_median_ms"],
        "time_ratio": previous["timing"]["gemv_over_baseline_time_ratio"],
        "official_score": None,
        "new_improvement_claim": False,
        "cross_clock_performance_conclusion": None,
    },
    "raw_probe_sha256": manifest["build"]["raw_probe_sha256"],
    "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
run_names = [
    "diagnosis-before.md", "diagnosis-after.md", "evidence-manifest-v1.json",
    "source-audit-v5.json", "cuda-source-v3.cu", "driver-source-v2.py", "unit-source-v4.py",
    "unit-v1-result.json", "unit-v1.log", "unit-v1.log.launcher.json",
    "unit-v2-result.json", "unit-v2.log", "unit-v2.log.launcher.json",
    "unit-v3-result.json", "unit-v3.log", "unit-v3.log.launcher.json",
    "unit-v4-result.json", "unit-v4.log", "unit-v4.log.launcher.json",
    "cuda-attempt-v3.cu", "cuda-attempt-v3.cuda.o", "cuda-attempt-v3.so",
    "sass-analysis-guard-v1.json", "sass-analysis-unit-v4.json",
    "resource-usage-unit-v4.txt", "resource-usage-probe-v1.txt",
    "sass-unit-v4.txt", "sass-probe-v1.txt",
    "launch-probe-v2.py", "probe-v1.json", "probe-v1.log", "probe-v1.log.launcher.json",
    "probe-build-result-v1.json", "phase-nsys-v1.json", "nsys-v1.log",
    "nsys-v1.log.launcher.json", "nsys-phase-v1.nsys-rep", "nsys-phase-v1.sqlite",
    "parse-profile-v1.py", "profile-analysis-v1.json", "profile-analysis-v1.log",
    "profile-analysis-v1.log.launcher.json", "profile-source-audit-v1.json",
    "export-profile-v1.py", "evidence-generator-audit-v2.json",
    "evidence-generator-v1.log", "evidence-generator-v1.log.launcher.json",
    "evidence-repair-v2.log", "evidence-repair-v2.log.launcher.json",
    "evidence-generator-v2.log", "evidence-generator-v2.log.launcher.json",
]
for name in run_names:
    record["evidence"].append(str((run / name).relative_to(root)))
record["evidence"].extend([
    "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/t1_packed_mma_w1_split_probe.cu",
    "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/t1_packed_mma_w1_split_probe.py",
    "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/t1_mma_w1_split_phase_profile.py",
    "tests/test_t1_mma_w1_split_probe.py",
])
assert all((root / path).is_file() for path in record["evidence"])
output = run / "registration-input-v1.json"
assert not output.exists(), output
output.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({
    "registration": str(output), "id": record["id"], "status": record["status"],
    "peak_fraction": record["metrics"]["peak_fraction"],
    "evidence_count": len(record["evidence"]), "knowledge_uses": record["knowledge_uses"],
    "official_score_claimed": False, "official_trajectory_point_added": False,
}, indent=2, ensure_ascii=False))
