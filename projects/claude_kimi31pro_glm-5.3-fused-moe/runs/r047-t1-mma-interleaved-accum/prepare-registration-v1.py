"""Prepare a schema-valid R047 iteration record from completed raw evidence."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
raw = json.loads((run / "probe-v1.json").read_text())
profile = json.loads((run / "profile-analysis-v2.json").read_text())
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
previous = json.loads((run.parent / "r046-t1-bf16-mma/probe-v1.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert manifest["passed"] is False
assert manifest["status"] == "failed_h19b_closed_probe_not_project"
assert len(raw["correctness_records"]) == 18
assert all(record["passed"] and record["finite"]
           for record in raw["correctness_records"])
assert raw["timing"]["valid_rounds"] == 4
assert raw["timing"]["gemv_over_baseline_time_ratio"] <= 0.90
assert raw["timing"]["gemv_median_ms"] > 0.350
assert profile["capture_call_count"] == 10
assert profile["analysis_script_sha256"] == sha(run / "parse-profile-v2.py")
assert sha(run / "probe-v1.json") == manifest["build"]["raw_probe_sha256"]
assert not (project / "observability/iterations/round-047-t1-mma-interleaved-accum-01.json").exists()
record = {
    "schema_version": 1,
    "id": "round-047-t1-mma-interleaved-accum-01",
    "project": "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 47,
    "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1交错双FP32 accumulator：18条数值与相对门限通过，绝对0.350ms门限失败，拒绝晋级",
    "summary": (
        "R047在R046真实BF16 m16n8k16 MMA基础上，仅把W1交错的16-wide K tile放入两组"
        "独立FP32 accumulator再FP32相加；真实A只有首行、15行零padding，八路动态routed及"
        "shared的W1/W2、gate/up、SiLU、down、route-weighted combine完整执行。W2、combine、"
        "路由、top-k和BF16 fragment weight layout不改变。unit-v2真实1 test通过且无skip，"
        "随后H19a的18条C010/R047对Torch reference全部passed/finite、bad_elements=0。"
        f"H19b四组有效配对C010 median为{raw['timing']['c010_median_ms']}ms、R047为"
        f"{raw['timing']['gemv_median_ms']}ms，时间比{raw['timing']['gemv_over_baseline_time_ratio']}，"
        "满足≤0.90但不满足≤0.350ms，故联合失败、不创建C011。第五轮因SM时钟2362→2392"
        "被排除，全部150个原始timing samples保留。主SASS与unit相同，W1为42 registers、"
        "无stack/local spills；采取最近C producer解析得到两条独立链。单独NSYS十次实际"
        "kernel诊断定位W1约255460.5ns，不替换正式配对或官方测量。"
    ),
    "workload": (
        "实体GPU UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，SM120/188SM；"
        "shape-isolated T=1、H4096/I2048，BF16输入/权重/输出及FP32累加。"
        "H19a为seed 42/123/456×nominal/small_hidden/large_hidden，C010/reference与"
        "R047/reference共18条，沿用原case tolerance；并非完整native54。"
        "H19b使用seed 2026和同一C010 packed BF16数值来源；每实现每轮10 warmup+15 samples，"
        "每sample前128MiB L2 flush、CUDA event，AB/BA五轮；4组边界SM/MEM时钟相同有效，"
        "1组SM 2362→2392无效，150样本全部保留。NSYS另用10预热及10标记forward，所有"
        "调用边界时钟为[2272,12481]MHz；这是独立诊断窗口，不是正式频率、锁频声明或官方得分。"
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
        "H19a通过；H19b相对门限通过，绝对门限失败。R047 median高于0.350ms的差距仍为"
        f"{raw['timing']['gemv_median_ms'] - 0.350}ms，不能选接近门限的值或重算baseline"
        "来放行，不能晋级C011或增加官方trajectory点。R047与R046的probe median数值相同，"
        "但两轮正式频率窗口不同，不据此声称改进、持平或退步。下一H20若实施，将只隔离"
        "W1跨CTA K分块、FP32 partial及finish阶段，仍需独立unit、18条数值、源码/SASS与同频配对，"
        "同时满足≤0.90和≤0.350ms；之后才有资格进入native54、memcheck、9 audit和官方六shape。"
    ),
    "limitations": (
        "仅为T=1独立probe，不是生产候选；没有native54、memcheck、9 audit、完整候选或官方"
        "六shape成绩，peak_fraction必须为null。逻辑选中权重452984832B÷时间不是DRAM/counter；"
        "R046的实际NCU ERR_NVGPUCTRPERM未在本轮变为可用，不能伪造stall、cache、occupancy"
        "或MFU。profile中W1/W2/combine的kernel span不等于完整CUDA event/host成本，NVTX "
        "CPU range也在异步GPU完成前结束。辅助生成与解析错误均保留实际边界：unit-v1在任何"
        "CUDA工作前KeyError，v2才真实通过；v1 NSYS parser漏写JSON，exit0和空日志不算结果，"
        "v2以独立输出路径重新读取同一SQLite后才产生profile-analysis-v2.json。正式raw probe、"
        "前序R046文件和官方四点轨迹均未改写；未使用其他模型/网站优化trace。"
    ),
    "stages": [
        {"name": "independent_ilp2_source_and_diagnosis_preregistration", "status": "completed"},
        {"name": "unit_v1_launcher_key_error_before_cuda", "status": "failed"},
        {"name": "unit_v2_fragment_dynamic_routes_mutation_and_fresh_outputs", "status": "completed"},
        {"name": "compiled_dual_accumulator_sass_and_resource_verification", "status": "completed"},
        {"name": "h19a_18_numeric_records", "status": "completed"},
        {"name": "h19b_five_pair_relative_and_absolute_gate", "status": "failed"},
        {"name": "scoped_nsys_capture_and_readonly_v2_kernel_analysis", "status": "completed"},
        {"name": "v1_profile_parser_missing_persistence", "status": "failed"},
        {"name": "c011_native54_memcheck_audit_and_official_six_shape", "status": "skipped"},
        {"name": "next_w1_cross_cta_split_k_hypothesis", "status": "planned"},
    ],
    "evidence": [],
    "knowledge_refs": [],
    "knowledge_uses": [],
    "change_refs": ["glm-kernel-shell-safe-logged-launcher"],
    "hypothesis": (
        "R046的W1串行累加链已在本轮独立对象中改为两组交错FP32累加链，并完成unit、"
        "18条数值、SASS和配对速度验证；目标局部调度虽然存在，绝对门限仍未通过。下一轮"
        "跨CTA K分块是根据实际grid/kernel构成形成的可反驳假设，不是已证明stall或occupancy"
        "原因的结论。融合partial会增加一个kernel，必须计入总forward，不能忽略新成本。"
    ),
    "previous_probe": {
        "round_id": "round-046-t1-bf16-mma-01",
        "gemv_median_ms": previous["timing"]["gemv_median_ms"],
        "time_ratio": previous["timing"]["gemv_over_baseline_time_ratio"],
        "official_score": None,
        "new_improvement_claim": False,
        "cross_clock_performance_conclusion": None,
    },
    "raw_probe_sha256": manifest["build"]["raw_probe_sha256"],
    "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
relative = Path(__file__).resolve().parent
names = [
    "diagnosis-before.md", "diagnosis-after.md", "evidence-manifest-v1.json",
    "source-audit-v1.json", "unit-v2-result.json", "unit-v2.log",
    "unit-v2.log.launcher.json", "prelaunch-stop-v1.json", "launch-probe-v1.py",
    "probe-v1.json", "probe-v1.log", "probe-v1.log.launcher.json",
    "probe-build-result-v1.json", "resource-usage-probe-v1.txt",
    "sass-probe-v1.txt", "sass-analysis-unit-v2.json", "phase-nsys-v1.json",
    "profile-analysis-v2.json", "profile-analysis-v2.log",
    "profile-analysis-v2.log.launcher.json", "profile-analysis-v1.log",
    "profile-analysis-v1.log.launcher.json", "parser-source-audit-v2.json",
    "profile-source-audit-v1.json", "launch-nsys-v1.py",
]
for name in names:
    record["evidence"].append(str((relative / name).relative_to(project.parents[1])))
record["evidence"].extend([
    "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/t1_packed_mma_ilp2_probe.cu",
    "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/t1_packed_mma_ilp2_probe.py",
    "tests/test_t1_mma_fragment_ilp2_probe.py",
])
assert all((project.parents[1] / path).is_file() for path in record["evidence"])
output = run / "registration-input-v1.json"
assert not output.exists(), output
output.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({
    "registration": str(output),
    "id": record["id"],
    "status": record["status"],
    "peak_fraction": record["metrics"]["peak_fraction"],
    "evidence_count": len(record["evidence"]),
    "knowledge_uses": record["knowledge_uses"],
    "official_score_claimed": False,
}, indent=2, ensure_ascii=False))
