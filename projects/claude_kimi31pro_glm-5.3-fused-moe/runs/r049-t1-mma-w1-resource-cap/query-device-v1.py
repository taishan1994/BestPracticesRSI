"""Query actual device properties only; no forward, correctness or timing is performed."""
from pathlib import Path
import hashlib
import json
import os

import torch


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
parent_run = run.parent / "r048-t1-mma-w1-cross-cta-k-split"
expected_uuid = os.environ["CUDA_VISIBLE_DEVICES"]
assert expected_uuid.startswith("GPU-")
assert torch.cuda.device_count() == 1
properties = torch.cuda.get_device_properties(0)
assert str(properties.uuid) == expected_uuid.removeprefix("GPU-")
assert (properties.major, properties.minor, properties.multi_processor_count) == (12, 0, 188)
assert (project / "observability/iterations/round-048-t1-mma-w1-cross-cta-k-split-01.json").is_file()
parent_cuda = parent_run / "cuda-source-v3.cu"
parent_manifest = parent_run / "evidence-manifest-v1.json"
assert hashlib.sha256(parent_cuda.read_bytes()).hexdigest() == "823d117555f7d0b041426ffdfa957f8bb029538f66d86a3564322061eef2a67e"
attributes = {}
for name in dir(properties):
    if name.startswith("_"):
        continue
    value = getattr(properties, name)
    if isinstance(value, (str, int, float, bool)) or value is None:
        attributes[name] = value
report = {
    "scope": "R049 device-property precondition only; no occupancy counter, execution or timing",
    "device_uuid": expected_uuid,
    "properties": attributes,
    "parent_cuda_sha256": hashlib.sha256(parent_cuda.read_bytes()).hexdigest(),
    "parent_manifest_sha256": hashlib.sha256(parent_manifest.read_bytes()).hexdigest(),
    "w1_compiled_registers_per_thread_from_parent": 44,
    "compile_block_threads": 256,
    "no_forward_no_correctness_no_timing": True,
    "actual_active_occupancy_counter_obtained": False,
}
registers = attributes.get("regs_per_multiprocessor")
if isinstance(registers, int):
    report["unrounded_register_capacity_calculation"] = {
        "registers_per_multiprocessor": registers,
        "parent_w1_floor_reg_per_sm_over_reg_per_thread_times_threads": registers // (44 * 256),
        "largest_per_thread_reg_budget_for_six_blocks_at_256_threads": registers // (6 * 256),
        "not_cuda_occupancy_api_or_measured_active_occupancy": True,
    }
output = run / "device-properties-v1.json"
assert not output.exists(), output
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
