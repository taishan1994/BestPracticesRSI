"""Register R053's verified static failure, run Dashboard check/export, and validate offline artifacts."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
runner = project / "benchmarks/tools/run_logged.py"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / "evidence-manifest-v1.json").read_text())
assert manifest["passed"] is False and manifest["correctness"]["formal_records"] == 0 and manifest["timing"]["samples"] == 0
record_id = manifest["id"]
iteration = project / "observability/iterations" / (record_id + '.json')
for path in (iteration, run / "registration-input-v1.json", run / "dashboard-validation-v1.json"):
    assert not path.exists(), path
for kind, canonical in manifest["source"]["canonical"].items():
    target = (root if kind == "unit" else project) / canonical
    assert target.is_file(), target
canonical = [str(((root if kind == "unit" else project) / path).relative_to(root))
             for kind, path in manifest["source"]["canonical"].items()]
registration = {
    "schema_version": 1, "id": record_id, "project": "projects/claude_kimi31pro_GLM-5.3-Fused-MoE",
    "round": 53, "recorded_at": datetime.now(timezone.utc).isoformat(),
    "title": "W1双K16 128-bit读取：真实实现成立，但44 registers/理论5 CTA静态拒绝",
    "summary": (
        "R053把W1每lane连续两个原序K16 fragment打包为16 B，真实SM120编译得到4条LDG.E.128、"
        "8条单loop-carried FP32链HMMA，W2指令不变，全kernel零stack/local。"
        "W1为44 registers、CUDA API理论5 CTA/SM，超过预登记<=42且未达6，因此在unit/"
        "正式数值/计时之前拒绝。没有编译器错误，也没有数值结论或性能结果。"
    ),
    "workload": (
        "固定真实GPU UUID GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36，SM120 -gencode实际编译；"
        "保留8 routed+shared、全部BF16权重、两个half-K FP32 partial、ordered finish和九路输出。"
        "本轮仅为source/object/resource/SASS静态验收；0 unit、0正式correctness records、0 timing samples。"
        "没有native54/官方分数，没有将logical weight bytes/s当成DRAM带宽。"
    ),
    "status": "failed", "comparison_key": None,
    "baseline_id": "round-052-t1-mma-w1-kmajor-fragment-01",
    "metrics": {"peak_fraction": None},
    "targets": {"strict_public_peak_fraction_exclusive": 0.144, "strong_peak_fraction_exclusive": 0.15,
                "beat_public_0_1440": False, "beat_strong_0_1500": False},
    "decision": (
        "当前四段展开双K16实现不满足预登记W1<=42 registers/理论6 CTA，静态拒绝，不弃置原始对象或伪造unit。"
        "下一H26仅把W1展开4降为2，保留128-bit pack、原K顺序、单FP32链与W2/finish/combine，"
        "重新检查四HMMA的实际chain和零spill，再决定是否进入相同18条/150-sample正式协议。"
    ),
    "limitations": (
        "5 CTA/SM是CUDA API理论资源上限，不是实测active occupancy。没有硬件counter、NSYS/NCU、"
        "cache/DRAM/stall或kernel duration结论。0正式correctness/timing不是数值失败，也没有128-bit"
        "读取的性能结论。不重跑R049强制spill、R051 launch-bound或R047双accumulator。"
    ),
    "stages": [
        {"name": "independent_pair128_sources_and_hashes", "status": "completed"},
        {"name": "real_sm120_compile_object_128bit_load_and_single_chain", "status": "completed"},
        {"name": "preregistered_w1_42_registers_and_theoretical_six_cta", "status": "failed"},
        {"name": "unit_correctness_and_paired_timing", "status": "skipped"},
        {"name": "production_native54_memcheck_audits_official_six_shape", "status": "skipped"},
    ],
    "evidence": sorted(set(list(manifest["files"]) + canonical + [str(run.relative_to(root)) + "/evidence-manifest-v1.json",
                               str(run.relative_to(root)) + "/evidence-generator-v1.log",
                               str(run.relative_to(root)) + "/evidence-generator-v1.log.launcher.json"])),
    "knowledge_refs": [], "knowledge_uses": [], "change_refs": [],
    "hypothesis": "一个16-byte W1 B读取供应连续两个原序K16 MMA可保留单FP32链且无spill，但当前四段展开需44 registers，未达到资源门限；没有runtime性能结论。",
    "formal_correctness_records": 0, "formal_timing_samples": 0, "candidate_created": False, "official_peak_fraction": None,
    "evidence_manifest_sha256": sha(run / "evidence-manifest-v1.json"),
}
assert all((root / path).is_file() for path in registration["evidence"])
(run / "registration-input-v1.json").write_text(json.dumps(registration, ensure_ascii=False, indent=2) + "\n")
def logged(name, args, expect=None):
    for path in (run / name, run / (name + ".launcher.json")):
        assert not path.exists(), path
    result = subprocess.run(["python", str(runner), "--log", str(run / name), "--", *args], cwd=root, check=False)
    sidecar = json.loads((run / (name + ".launcher.json")).read_text())
    assert result.returncode == sidecar["exit_code"]
    if expect is not None:
        assert result.returncode == expect
    return result.returncode


assert logged("dashboard-record-v1.log", ["python", "-m", "dashboard", "record", "iteration", "--input", str(run / "registration-input-v1.json")]) == 0
record = json.loads(iteration.read_text())
for key in ("id", "round", "status", "metrics", "evidence", "knowledge_uses"):
    assert record[key] == registration[key], key
trajectory = project / "observability/trajectory.json"
artifact = root / "dashboard/artifacts/dashboard.html"
before = {"iteration_sha256": sha(iteration), "trajectory_sha256": sha(trajectory), "artifact_sha256": sha(artifact), "artifact_bytes": artifact.stat().st_size}
assert record_id not in trajectory.read_text()
check_exit = logged("dashboard-check-v1.log", ["python", "-m", "dashboard", "check"])
check = json.loads((run / "dashboard-check-v1.log").read_text())
assert not any(record_id in warning for warning in check["warnings"])
assert logged("dashboard-export-v1.log", ["python", "-m", "dashboard", "export", "--output", str(artifact)]) == 0
assert sha(iteration) == before["iteration_sha256"] and sha(trajectory) == before["trajectory_sha256"]
assert record_id in artifact.read_text() and record_id not in trajectory.read_text()
official_ids = ["round-000-c001-official-baseline-01", "round-010-c004-official-measured-01", "round-024-c008-official-measured-01", "round-027-c010-device-groups-01"]
assert all(record in trajectory.read_text() for record in official_ids)
result = {
    "round": 53, "record_id": record_id, "iteration": str(iteration.relative_to(root)),
    "iteration_sha256": sha(iteration), "trajectory_sha256": sha(trajectory), "before": before,
    "artifact": str(artifact.relative_to(root)), "artifact_bytes_after": artifact.stat().st_size, "artifact_sha256_after": sha(artifact),
    "check_exit_code": check_exit, "export_exit_code": 0, "check_summary": {key: check[key] for key in ("projects", "iterations", "knowledge", "changes")},
    "raw_warnings": check["warnings"], "warnings_for_r053": [w for w in check["warnings"] if record_id in w],
    "official_trajectory_ids": official_ids, "official_trajectory_point_added": False, "peak_fraction": None,
    "formal_correctness_records": 0, "formal_timing_samples": 0, "unit_executed": False,
    "graphical_click_test_performed": False, "browser_service_verified": False,
    "verification_scope": "Actual record/check/export and offline HTML/trajectory read validation; no browser/live-service validation.",
}
(run / "dashboard-validation-v1.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
