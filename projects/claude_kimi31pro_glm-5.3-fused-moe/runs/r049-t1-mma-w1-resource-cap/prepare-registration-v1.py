"""Create the schema-shaped R049 failed-static-admission record from closed local evidence."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
resource = json.loads((run / "compile-resource-v2.json").read_text())
occupancy = json.loads((run / "occupancy-probe-v3.json").read_text())
spill = json.loads((run / "spill-analysis-v1.json").read_text())
assert manifest["passed"] is False and manifest["status"] == "failed_static_resource_gate_no_formal_compute"
assert resource["passed"] is False and resource["formal_correctness_records"] == resource["formal_timing_samples"] == 0
assert manifest["engineering_unit"]["executed"] is False
assert json.loads((run / "evidence-generator-v3.log.launcher.json").read_text())["exit_code"] == 0
assert len(spill["stack_instructions"]) == 4
assert not any(run.glob("probe-v*.json")) and not any(run.glob("unit-v*.log"))
record_id = "round-049-t1-mma-w1-resource-cap-01"
iteration = project / "observability/iterations" / (record_id + ".json")
assert not iteration.exists()
for name in ("registration-input-v1.json", "dashboard-record-v1.log", "dashboard-check-v1.log",
             "dashboard-export-v1.log", "dashboard-validation-v1.json"):
    assert not (run / name).exists(), name
record = {
    "schema_version": 1, "id": record_id, "project": "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 49, "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1 编译资源目标 6 CTA/SM：达到理论上限但产生8B stack，静态准入拒绝",
    "summary": (
        "R049先在host-only R048副本上调用真实cudaFuncGetAttributes和"
        "cudaOccupancyMaxActiveBlocksPerMultiprocessor：W1 44 registers/理论5 CTA每SM，W2 "
        "40/6，local/shared为0；W1/W2各104条指令文本与R048父对象一致。随后独立候选仅把W1"
        "编译资源目标设为__launch_bounds__(256,6)，half-K、grid、九路真实路由、shared expert、"
        "FP32 partial/finish、W2及combine不变。真实SM120对象中W1为40 registers，CUDA API给出"
        "理论6 CTA/SM，W2完整指令文本不变，W1仍是一条完整loop-carried FP32 accumulator链。"
        "但W1有STACK:8/API localSizeBytes=8和四条STL/LDL，违反预登记零stack/local条件。"
        "因此在unit与正式forward之前停止，不将理论residence变化解释为收益，不产生C011或分数。"
    ),
    "workload": (
        "固定实体GPU UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，SM120/188SM，候选为"
        "shape-isolated T=1/H4096/I2048 BF16输入、权重、输出与FP32累加设计。只做真实编译、"
        "CUDA host资源API和SASS/resource分析，没有forward/correctness/timing，因此不适用"
        "warmup、L2 flush、AB/BA、timing window或clock pairing；不把父轮频率和结果拼接成本轮结果。"
        "首次ambient多架构编译在SM75失败，使用run_logged.py在CUDA import前设置同一UUID mask和"
        "TORCH_CUDA_ARCH_LIST=12.0后得到实际对象，源未变。"
    ),
    "status": "failed", "comparison_key": None,
    "baseline_id": "round-048-t1-mma-w1-cross-cta-k-split-01",
    "metrics": {"peak_fraction": None},
    "targets": {"strict_public_peak_fraction_exclusive": 0.144,
                "strong_peak_fraction_exclusive": 0.15,
                "beat_public_0_1440": False, "beat_strong_0_1500": False},
    "decision": (
        "H21a确认资源API可提供可反驳的6 CTA/SM假设。H21b中register<=42、theoretical blocks=6、"
        "W2 body unchanged及单accumulator链均满足，但W1 stack=8、API local=8，"
        "no_stack_or_local_spill_any_kernel=false。四条stack指令均在展开loop外，也不能据此修改"
        "预登记门槛或在同一对象上转为合格。unit、18条数值、150 timing samples全部未运行，"
        "H20a/H20b是not evaluated。后续若调整计算liveness消除stack必须独立登记并重新走unit、"
        "18条数值和同频AB/BA；即使通过T=1 probe也仍需生产候选、native54、memcheck、9 audit"
        "与官方六shape。"
    ),
    "limitations": (
        "这是静态准入失败，不是数值失败或速度失败；0次unit、0条正式数值、0个正式timing samples，"
        "无median或ratio。CUDA occupancy API是theoretical上限，不是实测active CTA、occupancy、"
        "stall、cache hit、DRAM或MFU。没有hardware counter，不能量化stack开销或把循环外指令解释为"
        "性能无关紧要。没有unit/production weight identity、_apply、load_state_dict/workspace/stream"
        "语义验证，也没有native54/memcheck/9 audit/官方六shape。R048 manifest重新验证143项不变；"
        "唯一父launcher sidecar在manifest创建后正常补齐结束时间，已单列。R049前两次manifest helper"
        "分别因父files字典结构和该收尾时序停止，失败log及修复v3均保留。没有使用其他模型或网站"
        "优化trace，knowledge_uses为空。"
    ),
    "stages": [
        {"name": "h21a_real_device_resource_and_parent_instruction_query", "status": "completed"},
        {"name": "h21b_independent_w1_launch_bound_candidate", "status": "completed"},
        {"name": "ambient_multiarch_compilation_failed_before_forward", "status": "failed"},
        {"name": "sm120_explicit_rebuild_same_candidate", "status": "completed"},
        {"name": "zero_spill_static_admission", "status": "failed"},
        {"name": "unit_and_h20a_18_numeric_records", "status": "skipped"},
        {"name": "h20b_150_samples_same_clock_abba", "status": "skipped"},
        {"name": "actual_stack_sass_and_evidence_manifest", "status": "completed"},
        {"name": "c011_native54_memcheck_audit_official_six_shape", "status": "skipped"},
    ],
    "evidence": [], "knowledge_refs": [], "knowledge_uses": [], "change_refs": [],
    "hypothesis": (
        "可反驳假设是以不超过42 registers且无stack/local spill实现W1理论6 CTA/SM，"
        "再检验正确性和联合速度门限。真实编译达到40/6但出现8B stack，因此停止；没有把理论资源"
        "上限当作实测贡献，也没有把编译成功写成T=1 probe通过。"
    ),
    "formal_correctness_records": 0, "formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None,
    "raw_probe_sha256": None, "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
run_names = [
    "diagnosis-before.md", "diagnosis-after.md", "device-properties-v1.json",
    "occupancy-source-audit-v1.json", "occupancy-source-audit-v2.json", "occupancy-source-v2.cu",
    "occupancy-probe-v3.json", "query-occupancy-v3.py", "query-occupancy-v3.log",
    "query-occupancy-v3.log.launcher.json", "query-occupancy-v1.log",
    "query-occupancy-v1.log.launcher.json", "query-occupancy-v2.log",
    "query-occupancy-v2.log.launcher.json", "source-audit-v1.json", "cuda-source-v1.cu",
    "driver-source-v1.py", "unit-source-v1.py", "prepare-register-cap-v1.py",
    "compile-failure-audit-v1.json", "compile-resource-v1.log",
    "compile-resource-v1.log.launcher.json", "compile-resource-v2.json", "compile-resource-v2.log",
    "compile-resource-v2.log.launcher.json", "resource-usage-unit-v2.txt", "sass-unit-v2.txt",
    "w1-loop-carried-chain-sass-unit-v2.txt", "build-unit-v2/t1_packed_mma_w1_register_cap_probe.cuda.o",
    "build-unit-v2/t1_bf16_mma_w1_cap6_v1.so", "spill-analysis-v1.json", "spill-sass-v1.txt",
    "spill-analysis-v1.log", "spill-analysis-v1.log.launcher.json", "evidence-manifest-v1.json",
    "parent-evidence-revalidation-v1.json", "generate-evidence-v1.py", "generate-evidence-v2.py",
    "generate-evidence-v3.py", "evidence-generator-v1.log", "evidence-generator-v1.log.launcher.json",
    "evidence-generator-v2.log", "evidence-generator-v2.log.launcher.json",
    "evidence-generator-v3.log", "evidence-generator-v3.log.launcher.json",
    "evidence-generator-audit-v2.json", "evidence-generator-audit-v3.json",
]
record["evidence"] = [str((run / name).relative_to(root)) for name in run_names]
record["evidence"] += list(manifest["h21b_candidate_object"]["source"].values())
assert all((root / path).is_file() for path in record["evidence"])
(record_path := run / "registration-input-v1.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"registration": str(record_path.relative_to(root)), "id": record_id,
                  "status": record["status"], "peak_fraction": None,
                  "evidence_count": len(record["evidence"]), "knowledge_uses": [],
                  "formal_correctness_records": 0, "formal_timing_samples": 0,
                  "candidate_created": False}, indent=2, ensure_ascii=False))
