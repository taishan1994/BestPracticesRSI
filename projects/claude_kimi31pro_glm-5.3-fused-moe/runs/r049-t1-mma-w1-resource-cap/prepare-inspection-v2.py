"""Preserve the ambient multi-arch compile failure and prepare an SM120-only rebuild of identical sources."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old = run / "inspect-build-v1.py"
log = run / "compile-resource-v1.log"
sidecar = run / "compile-resource-v1.log.launcher.json"
launcher = json.loads(sidecar.read_text())
text = log.read_text()
assert launcher["exit_code"] == 1
assert "Feature '.bf16' requires .target sm_80 or higher" in text
assert "compute_75,code=sm_75" in text and "compute_120,code=sm_120" in text
assert not (run / "compile-resource-v1.json").exists()
assert not (run / "unit-v1.log").exists() and not (run / "probe-v1.json").exists()
assert not list((run / "build-unit-v1").glob("*.so"))
for name in ("inspect-build-v2.py", "compile-failure-audit-v1.json", "build-unit-v2",
             "compile-resource-v2.json", "compile-resource-v2.log"):
    assert not (run / name).exists(), name
script = old.read_text()
replacements = {
    "build-unit-v1": "build-unit-v2",
    "compile-resource-v1.json": "compile-resource-v2.json",
    "sass-unit-v1.txt": "sass-unit-v2.txt",
    "resource-usage-unit-v1.txt": "resource-usage-unit-v2.txt",
    "w1-loop-carried-chain-sass-unit-v1.txt": "w1-loop-carried-chain-sass-unit-v2.txt",
}
for before, after in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
    assert before in script, before
    script = script.replace(before, after)
script = script.replace('"""Compile the R049 candidate;',
                        '"""Compile the identical R049 candidate for SM120 only;')
new = run / "inspect-build-v2.py"
new.write_text(script)
compile(script, str(new), "exec")
failure = {
    "attempt": "inspect-build-v1.py",
    "raw_log": log.name, "raw_log_sha256": sha(log),
    "launcher": sidecar.name, "launcher_sha256": sha(sidecar),
    "exit_code": launcher["exit_code"],
    "failure": "Ambient TORCH_CUDA_ARCH_LIST includes SM75; BF16 MMA requires SM80 or newer",
    "failed_before_complete_object_or_forward": True,
    "candidate_cuda_changed_by_this_repair": False,
    "repair": "Set TORCH_CUDA_ARCH_LIST=12.0 in run_logged --env before Python/CUDA import; fresh build-unit-v2",
    "unit_executed": False, "forward_calls": 0, "formal_correctness_records": 0,
    "formal_timing_samples": 0, "official_peak_fraction": None,
}
(run / "compile-failure-audit-v1.json").write_text(json.dumps(failure, indent=2) + "\n")
print(json.dumps({"new_script": new.name, "sha256": sha(new), "build": "build-unit-v2",
                  "arch_env": "TORCH_CUDA_ARCH_LIST=12.0", "candidate_source_changed": False,
                  "first_attempt_exit_code": 1, "unit_or_forward_executed": False}, indent=2))
