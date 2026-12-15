"""Fix host-only size_t-to-int64_t conversion and use a fresh diagnostic build."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
canonical = tools / "t1_packed_mma_w1_schedule_probe.cu"
old_frozen = run / "occupancy-source-v1.cu"
old_driver = run / "query-occupancy-v1.py"
old_audit = json.loads((run / "occupancy-source-audit-v1.json").read_text())
assert sha(canonical) == sha(old_frozen) == old_audit["generated_sha256"]
assert json.loads((run / "query-occupancy-v1.log.launcher.json").read_text())["exit_code"] == 1
assert not (run / "occupancy-probe-v1.json").exists()
text = old_frozen.read_text()
old_block = '''  return {w1.numRegs, w1_blocks, w1.localSizeBytes, w1.sharedSizeBytes,
          w1.maxThreadsPerBlock,
          w2.numRegs, w2_blocks, w2.localSizeBytes, w2.sharedSizeBytes,
          w2.maxThreadsPerBlock};
'''
new_block = '''  return {w1.numRegs, w1_blocks, static_cast<int64_t>(w1.localSizeBytes),
          static_cast<int64_t>(w1.sharedSizeBytes), w1.maxThreadsPerBlock,
          w2.numRegs, w2_blocks, static_cast<int64_t>(w2.localSizeBytes),
          static_cast<int64_t>(w2.sharedSizeBytes), w2.maxThreadsPerBlock};
'''
assert text.count(old_block) == 1
new_text = text.replace(old_block, new_block)
new_prefix = new_text.split("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {", 1)[0]
parent_prefix = (run.parent / "r048-t1-mma-w1-cross-cta-k-split/cuda-source-v3.cu").read_text().split(
    "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {", 1)[0]
assert new_prefix.startswith(parent_prefix)
assert hashlib.sha256(parent_prefix.encode()).hexdigest() == old_audit["unchanged_pre_binding_prefix_sha256"]
for name in ("occupancy-attempt-v1.cu", "occupancy-source-v2.cu",
             "query-occupancy-v2.py", "occupancy-source-audit-v2.json",
             "build-occupancy-v2", "occupancy-probe-v2.json"):
    assert not (run / name).exists(), name
(run / "occupancy-attempt-v1.cu").write_text(text)
(run / "occupancy-source-v2.cu").write_text(new_text)
canonical.write_text(new_text)
driver = old_driver.read_text()
replacements = {
    "occupancy-source-audit-v1.json": "occupancy-source-audit-v2.json",
    "occupancy-source-v1.cu": "occupancy-source-v2.cu",
    "occupancy-probe-v1.json": "occupancy-probe-v2.json",
    "occupancy-sass-v1.txt": "occupancy-sass-v2.txt",
    "occupancy-resource-v1.txt": "occupancy-resource-v2.txt",
    "build-occupancy-v1": "build-occupancy-v2",
    "t1_bf16_mma_schedule_probe_v1": "t1_bf16_mma_schedule_probe_v2",
}
for old, new in replacements.items():
    assert old in driver, old
    driver = driver.replace(old, new)
new_driver = run / "query-occupancy-v2.py"
new_driver.write_text(driver)
compile(driver, str(new_driver), "exec")
new_audit = {
    **old_audit,
    "version": 2, "supersedes": "occupancy-source-audit-v1.json",
    "supersedes_sha256": sha(run / "occupancy-source-audit-v1.json"),
    "frozen": str((run / "occupancy-source-v2.cu").relative_to(project.parents[1])),
    "failed_source_snapshot": "occupancy-attempt-v1.cu",
    "failed_source_sha256": sha(old_frozen),
    "failed_source_after_overwrite_preserved": sha(run / "occupancy-attempt-v1.cu"),
    "generated_sha256": sha(run / "occupancy-source-v2.cu"),
    "change": "Only host vector return casts size_t local/shared bytes to int64_t; pre-binding parent prefix unchanged",
    "first_build_exit_code": 1, "first_build_failed_before_probe_or_forward": True,
    "new_driver": "query-occupancy-v2.py", "new_build": "build-occupancy-v2",
}
(run / "occupancy-source-audit-v2.json").write_text(json.dumps(new_audit, indent=2) + "\n")
print(json.dumps({"v2_cuda_sha256": new_audit["generated_sha256"],
                  "unchanged_kernel_prefix_sha256": new_audit["unchanged_pre_binding_prefix_sha256"],
                  "v2_driver_sha256": sha(new_driver), "compiled_or_query_executed": False,
                  "official_peak_fraction": None}, indent=2))
