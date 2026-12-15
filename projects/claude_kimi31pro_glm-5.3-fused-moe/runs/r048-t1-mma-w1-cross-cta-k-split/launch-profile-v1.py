"""Capture the exact R048 probe object in an independent four-kernel NSYS window."""
from pathlib import Path
import hashlib
import json
import runpy
import sys


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
formal = json.loads((run / "probe-v1.json").read_text())
profile_audit = json.loads((run / "profile-source-audit-v1.json").read_text())
probe_build = json.loads((run / "probe-build-result-v1.json").read_text())
assert formal["status"] == "completed"
assert len(formal["correctness_records"]) == 18
assert all(item["passed"] and item["finite"] for item in formal["correctness_records"])
assert len(formal["rounds"]) == 5
assert profile_audit["formal_raw_sha256"] == sha(run / "probe-v1.json")
assert probe_build["sass_matches_passed_unit_v4"] is True
assert probe_build["candidate_creation_allowed"] is False
phase_driver = tools / "t1_mma_w1_split_phase_profile.py"
assert sha(phase_driver) == profile_audit["generated_sha256"]
compile(phase_driver.read_text(), str(phase_driver), "exec")
assert not (run / "unit-v4-result.json").stat().st_size == 0
for name in ("phase-nsys-v1.json", "ns-phase-v1.nsys","ns-phase-v1.nsys-rep", "phase-nsys-v1.sqlite",
             "nsys-v1.log", "nsys-v1.log.launcher.json"):
    assert not (run / name).exists(), name
assert (run / probe_build["shared_object"]["path"]).is_file()
sys.argv = [
    "run_logged.py",
    "--env", "CUDA_VISIBLE_DEVICES=GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "--env", "TORCH_CUDA_ARCH_LIST=12.0",
    "--env", f"KERNELBENCH_BUILD_DIR={run / 'build-c010-v1'}",
    "--log", str(run / "nsys-v1.log"),
    "--", "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
    "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--stats=true",
    "--force-overwrite=false", "-o", str(run / "nsys-phase-v1"),
    "--", "python", str(phase_driver),
    "--problem", str(project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"),
    "--baseline-build", str(run / "build-c010-v1"),
    "--probe-build", str(run / "build-probe-v1"),
    "--output", str(run / "phase-nsys-v1.json"),
]
runpy.run_path(str(tools / "run_logged.py"), run_name="__main__")
