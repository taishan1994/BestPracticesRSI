"""Prepare the failed H20b Dashboard record from closed R050 local evidence."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
assert manifest["passed"] is False and manifest["status"] == "failed_h20b_closed_probe_not_project"
assert manifest["parent"]["files_revalidated"] == 80 and not manifest["parent"]["changed_or_missing_files"]
assert manifest["numeric_gate"]["passed"] and manifest["numeric_gate"]["record_count"] == 18
assert manifest["speed_gate"]["passed"] is False and manifest["speed_gate"]["valid_rounds"] == 4
assert manifest["speed_gate"]["H16_speed_passed"] is False
assert manifest["speed_gate"]["timing_sample_count"] == 150
assert json.loads((run / "evidence-generator-v2.log.launcher.json").read_text())["exit_code"] == 0
record_id = manifest["id"]
iteration = project / "observability/iterations" / (record_id + ".json")
assert not iteration.exists()
for name in ("registration-input-v1.json", "dashboard-record-v1.log", "dashboard-check-v1.log",
             "dashboard-export-v1.log", "dashboard-validation-v1.json"):
    assert not (run / name).exists(), name
timing = manifest["speed_gate"]
record = {
    "schema_version": 1, "id": record_id, "project": manifest["id"] and "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 50, "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1 compact partial：消除8B stack且数值18/18通过，联合速度门限失败",
    "summary": (
        "R050把R049 W1 partial地址改为等价compact形式，保持First?6:1、grid [576,2,1]、"
        "half-K真实MMA、唯一loop-carried FP32 accumulator链、[2,9,4096] partial、low+high finish、"
        "九路路由/shared expert、W2与combine。真实SM120 W1=40 registers、理论6 CTA/SM、"
        "stack/local=0，W2指令文本不变；工程unit通过，正式三个seed/三case共18条数值通过。"
        "四轮有效AB/BA中C010=0.4136959910392761ms，R050=0.38092800974845886ms，"
        "ratio=0.920792122716736：不达标且不创建C011。"
    ),
    "workload": (
        "固定实体GPU UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，SM120/188SM。"
        "shape-isolated T=1、BF16权重/输入/输出与FP32累加，reference/tolerance/protocol不变。"
        "数值为seed 42/123/456、nominal/small_hidden/large_hidden的C010和候选对Torch reference共18条，"
        "不是native54。计时seed2026，五轮AB/BA，每实现每轮10 warmup+15 samples，sample前flush128MiB L2，"
        "完整保留150个样本。第3轮起止(2287,12481)->(2272,12481)，无效但保留；有效轮起止频率相同，"
        "四轮分别为2280、2287、2287、2272MHz（MEM clock均12481MHz），不能混同单频归因。"
    ),
    "status": "failed", "comparison_key": None,
    "baseline_id": "round-027-c010-device-groups-01",
    "metrics": {"peak_fraction": None},
    "targets": {"strict_public_peak_fraction_exclusive": 0.144,
                "strong_peak_fraction_exclusive": 0.15,
                "beat_public_0_1440": False, "beat_strong_0_1500": False},
    "decision": (
        "H22资源与正确性通过，不等于H20b通过。五轮AB/BA中4轮clock匹配，综合时间比"
        f"{timing['gemv_over_baseline_time_ratio']}>0.90，且候选median "
        f"{timing['gemv_median_ms']}>0.350ms，联合速度条件两项均失败。不选样本、不删除无效轮、"
        "不重测越门限，也不与父R048跨窗口median拼成收益。候选数值通过仍未经过生产weight identity/version、"
        "_apply、load_state_dict、workspace/stream验证以及native54/memcheck/9 audit/独立官方六shape。"
        "后续在独立round做compact/no-cap、compact/6-CTA、C010同窗口消融才可评估minBlocksPerSM变量。"
    ),
    "limitations": (
        "本轮仅证明compact地址经实际unit/probe后的正确性和联合速度失败。资源API是理论CTA上限，"
        "不是实测occupancy/utilization；没有新NSYS或hardware counter，不声明W1/W2各阶段增益、"
        "stall、cache hit、DRAM或MFU。综合median混有不同标称频率窗口，尤其C010跨进程变化，不能把R048"
        "单独2272MHz median用于resource cap因果解释。首轮unit launcher误写GPU-d1c81c9d，尽管unittest显示OK，"
        "该错误mask未用于晋升；正确UUID下同一对象重测1 test/1.143s/无skip通过，原始记录均保存。"
        "首次源预检误纳入W2后的注释比较并在编译/forward前停止；manifest v1又误把R049实际path-list当path-keyed"
        "字典，只有helper停止，v2仅修复枚举并完成80个父文件hash校验。没有使用网站或其他模型优化trace，"
        "knowledge_uses为空，无官方得分、生产候选或新轨迹点。"
    ),
    "stages": [
        {"name": "compact_partial_source_and_static_zero_spill", "status": "completed"},
        {"name": "unit_correct_uuid_one_test_no_skip", "status": "completed"},
        {"name": "invalid_uuid_unit_launcher_retained_not_promoted", "status": "failed"},
        {"name": "h20a_18_numeric_records", "status": "completed"},
        {"name": "h20b_150_samples_same_clock_abba", "status": "failed"},
        {"name": "unit_timed_object_full_sass_and_raw_sample_verification", "status": "completed"},
        {"name": "c011_native54_memcheck_audit_official_six_shape", "status": "skipped"},
    ],
    "evidence": sorted(set(list(manifest["files"]) + list(manifest["source"]["canonical"].values()) + [
        str(run.relative_to(root)) + "/evidence-manifest-v1.json",
        str(run.relative_to(root)) + "/evidence-generator-v2.log",
        str(run.relative_to(root)) + "/evidence-generator-v2.log.launcher.json",
    ])),
    "knowledge_refs": [], "knowledge_uses": [], "change_refs": [],
    "hypothesis": (
        "可反驳假设：等价compact partial索引消除R049 W1 8B stack并使40 registers/理论6 CTA/SM成为"
        "可操作优化，再经真实18条数值和联合T=1速度检验。静态、unit与数值通过，ratio与absolute"
        "门槛都失败，因而拒绝H22作为候选，不能把资源上限或unit当成官方通过。"
    ),
    "formal_correctness_records": 18, "formal_timing_samples": 150,
    "candidate_created": False, "official_peak_fraction": None,
    "raw_probe_sha256": manifest["build"]["raw_probe_sha256"],
    "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
assert all((root / path).is_file() for path in record["evidence"])
out = run / "registration-input-v1.json"
out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"registration": str(out.relative_to(root)), "id": record_id, "status": "failed",
                  "peak_fraction": None, "evidence_count": len(record["evidence"]), "knowledge_uses": [],
                  "formal_correctness_records": 18, "formal_timing_samples": 150,
                  "valid_rounds": 4, "time_ratio": timing["gemv_over_baseline_time_ratio"],
                  "candidate_created": False}, indent=2, ensure_ascii=False))
