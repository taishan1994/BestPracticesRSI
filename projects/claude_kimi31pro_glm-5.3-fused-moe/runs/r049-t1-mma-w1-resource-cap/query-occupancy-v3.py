"""Compile/query the unchanged R048 MMA bodies with a host-only occupancy diagnostic."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess

import torch
from torch.utils.cpp_extension import load


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
parent = run.parent / "r048-t1-mma-w1-cross-cta-k-split"
audit = json.loads((run / "occupancy-source-audit-v2.json").read_text())
properties = json.loads((run / "device-properties-v1.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == properties["device_uuid"].removeprefix("GPU-")
source = tools / "t1_packed_mma_w1_schedule_probe.cu"
assert sha(source) == audit["generated_sha256"] == sha(run / "occupancy-source-v2.cu")
assert sha(parent / "cuda-source-v3.cu") == audit["parent_sha256"]
for name in ("occupancy-probe-v3.json", "occupancy-sass-v3.txt", "occupancy-resource-v3.txt"):
    assert not (run / name).exists(), name
build = run / "build-occupancy-v2"
build.mkdir(exist_ok=True)
probe = load(name="t1_bf16_mma_schedule_probe_v2", sources=[str(source)],
             build_directory=str(build),
             extra_include_paths=[str(root / "third_party/cutlass-4.3.5/include")],
             extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=True)
values = probe.mma_schedule_probe()
assert len(values) == 10
fields = ["num_regs", "theoretical_max_active_blocks_per_sm", "local_bytes",
          "static_shared_bytes", "max_threads_per_block"]
result = {
    "w1": dict(zip(fields, values[:5])),
    "w2": dict(zip(fields, values[5:])),
}
assert result["w1"]["num_regs"] == 44 and result["w2"]["num_regs"] == 40
assert result["w1"]["max_threads_per_block"] == result["w2"]["max_threads_per_block"] == 256
cuobjdump = Path("/usr/local/cuda-13.2/bin/cuobjdump")
assert cuobjdump.is_file()
object_path = build / "t1_packed_mma_w1_schedule_probe.cuda.o"
so_path = build / "t1_bf16_mma_schedule_probe_v2.so"
sass_path = run / "occupancy-sass-v3.txt"
resource_path = run / "occupancy-resource-v3.txt"
sass = subprocess.run([str(cuobjdump), "--dump-sass", str(so_path)],
                      check=True, text=True, capture_output=True).stdout
resource = subprocess.run([str(cuobjdump), "--dump-resource-usage", str(object_path)],
                          check=True, text=True, capture_output=True).stdout
sass_path.write_text(sass)
resource_path.write_text(resource)


def instructions(text, marker):
    lines = text.splitlines()
    index = [i for i, line in enumerate(lines)
             if line.strip().startswith("Function :") and marker in line]
    assert len(index) == 1, (marker, index)
    body = []
    for line in lines[index[0] + 1:]:
        if line.strip().startswith("Function :"):
            break
        if re.match(r"^\s*/\*[0-9a-f]+\*/", line):
            body.append(line.strip())
    assert body, marker
    return body


parent_sass = (parent / "sass-probe-v1.txt").read_text()
instruction_comparison = {}
for key, marker in (("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE")):
    actual = instructions(sass, marker)
    expected = instructions(parent_sass, marker)
    instruction_comparison[key] = {
        "actual_instruction_count": len(actual), "parent_instruction_count": len(expected),
        "instruction_texts_equal": actual == expected,
        "actual_instruction_sha256": hashlib.sha256("\n".join(actual).encode()).hexdigest(),
        "parent_instruction_sha256": hashlib.sha256("\n".join(expected).encode()).hexdigest(),
    }
report = {
    "scope": "R049 host-side static/theoretical resource query only; no MMA launch, forward, numerical result or timing",
    "device_uuid": properties["device_uuid"],
    "device_properties": properties["properties"],
    "source_sha256": audit["generated_sha256"],
    "parent_source_sha256": audit["parent_sha256"],
    "unchanged_pre_binding_prefix_sha256": audit["unchanged_pre_binding_prefix_sha256"],
    "probe": result,
    "instruction_comparison": instruction_comparison,
    "max_active_blocks_is_theoretical_limit_not_measured_utilization": True,
    "no_hardware_counter_obtained": True,
    "build": {
        "object": str(object_path.relative_to(root)),
        "object_bytes": object_path.stat().st_size, "object_sha256": sha(object_path),
        "shared_object": str(so_path.relative_to(root)),
        "shared_object_bytes": so_path.stat().st_size, "shared_object_sha256": sha(so_path),
        "sass": str(sass_path.relative_to(root)), "sass_sha256": sha(sass_path),
        "resource": str(resource_path.relative_to(root)), "resource_sha256": sha(resource_path),
        "complete_sass_match_parent": sass == parent_sass,
        "complete_binary_match_parent": False,
    },
    "forward_calls": 0, "formal_correctness_records": 0, "formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None,
}
output = run / "occupancy-probe-v3.json"
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
