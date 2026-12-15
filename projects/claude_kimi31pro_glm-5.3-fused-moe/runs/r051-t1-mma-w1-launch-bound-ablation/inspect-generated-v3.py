"""Compile the identical R051 candidate for SM120 only; gate its real resources, W1 dependency chain and W2 body before any forward."""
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
parent = run.parent / "r050-t1-mma-w1-compact-partial"
audit = json.loads((run / "source-audit-v1.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
uuid = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert os.environ["CUDA_VISIBLE_DEVICES"] == uuid
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == uuid.removeprefix("GPU-")
source = tools / "t1_packed_mma_w1_ablation_probe.cu"
for key, frozen, canonical in (
        ("cuda_sha256", audit["frozen"]["cuda"], source),
        ("driver_sha256", audit["frozen"]["driver"], tools / "t1_packed_mma_w1_ablation_probe.py"),
        ("unit_sha256", audit["frozen"]["unit"], root / "tests/test_t1_mma_w1_ablation_probe.py")):
    assert sha(run / frozen) == sha(canonical) == audit["source_sha256"][key], frozen
for name in ("compile-resource-v1.json", "sass-unit-v1.txt", "resource-usage-unit-v1.txt",
             "w1-loop-carried-chain-sass-unit-v1.txt"):
    if name == "compile-resource-v1.json":
        assert not (run / name).exists(), name
    elif (run / name).exists():
        assert sha(run / name) == prior_artifacts[name], name
build = run / "build-unit-v1"
build.mkdir(exist_ok=True)
assert (build / "t1_bf16_mma_w1_nocap_v1.so").is_file()
# v5 compiled this unchanged source before failing on an obsolete dump filename.
assert not (run / "compile-resource-v1.json").exists()
probe = load(name="t1_bf16_mma_w1_nocap_v1", sources=[str(source)],
             build_directory=str(build),
             extra_include_paths=[str(root / "third_party/cutlass-4.3.5/include")],
             extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=True)
values = probe.resource_probe()  # Runtime API metadata only: no forward or MMA launch.
assert len(values) == 10
fields = ["num_regs", "theoretical_max_active_blocks_per_sm", "local_bytes",
          "static_shared_bytes", "max_threads_per_block"]
resources_api = {"w1": dict(zip(fields, values[:5])), "w2": dict(zip(fields, values[5:]))}
cuobjdump = Path("/usr/local/cuda-13.2/bin/cuobjdump")
assert cuobjdump.is_file()
object_path = build / "t1_packed_mma_w1_ablation_probe.cuda.o"
so_path = build / "t1_bf16_mma_w1_nocap_v1.so"
sass = subprocess.run([str(cuobjdump), "--dump-sass", str(so_path)],
                      check=True, text=True, capture_output=True).stdout
resource = subprocess.run([str(cuobjdump), "--dump-resource-usage", str(object_path)],
                          check=True, text=True, capture_output=True).stdout
sass_path = run / "sass-unit-v1.txt"
resource_path = run / "resource-usage-unit-v1.txt"
sass_path.write_text(sass)
resource_path.write_text(resource)


def function_body(text, marker):
    parts = re.split(r"\s*Function\s+:\s+", text)
    selected = [part for part in parts if marker in part.splitlines()[0]]
    assert len(selected) == 1, (marker, len(selected))
    return selected[0]


def instructions(text, marker):
    body = function_body(text, marker)
    result = [line.strip() for line in body.splitlines()
              if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]
    assert result, marker
    return result


bodies = {kind: function_body(sass, marker) for kind, marker in (
    ("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE"),
    ("finish", "w1_finish"), ("combine", "combine_one"))}
usage = {}
for match in re.finditer(
        r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", resource):
    symbol, registers, stack, shared, local = match.groups()
    kind = next((kind for kind, marker in (("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
                                           ("finish", "w1_finish"), ("combine", "combine_one"))
                 if marker in symbol), None)
    if kind:
        assert kind not in usage
        usage[kind] = {"symbol": symbol, "registers": int(registers), "stack": int(stack),
                       "shared": int(shared), "local": int(local)}
assert set(usage) == {"w1", "w2", "finish", "combine"}, usage
parent_sass = (parent / "sass-unit-v1.txt").read_text()
comparison = {}
for kind, marker in (("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE")):
    actual = instructions(sass, marker)
    expected = instructions(parent_sass, marker)
    comparison[kind] = {
        "actual_instruction_count": len(actual), "parent_instruction_count": len(expected),
        "instruction_texts_equal": actual == expected,
        "actual_instruction_sha256": hashlib.sha256("\n".join(actual).encode()).hexdigest(),
        "parent_instruction_sha256": hashlib.sha256("\n".join(expected).encode()).hexdigest(),
    }

# Analyze the real loop's C-register pair, including the backedge instead of just straight-line order.
pattern = re.compile(r"/\*([0-9a-f]+)\*/\s+HMMA\.16816\.F32\.BF16\s+(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;")
records = []
latest = {}
for line in bodies["w1"].splitlines():
    match = pattern.search(line)
    if not match:
        continue
    address, destination, a, b, c = match.groups()
    records.append({"sequence": len(records), "address": int(address, 16), "destination": destination,
                    "a": a, "b": b, "c": c, "straight_line_c_producer": latest.get(c),
                    "instruction": line.strip()})
    latest[destination] = records[-1]["sequence"]
assert records, "W1 BF16 HMMA body missing"
assert [item["straight_line_c_producer"] for item in records] == [None] + list(range(len(records) - 1)), records
branches = []
for line in bodies["w1"].splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    branch = re.search(r"(@!?P\d+\s+)?BRA\s+(0x[0-9a-f]+)\s*;", line)
    if address and branch:
        branches.append({"address": int(address.group(1), 16), "target": int(branch.group(2), 16),
                         "instruction": line.strip()})
backedges = [item for item in branches if item["target"] <= records[0]["address"]]
assert len(backedges) == 1, branches
backedge = backedges[0]
assert all(backedge["target"] <= item["address"] <= backedge["address"] for item in records)
assert all(records[index]["c"] == records[index - 1]["destination"] for index in range(1, len(records)))
assert records[-1]["destination"] == records[0]["c"]
entry = []
for line in bodies["w1"].splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    zero = re.search(r"CS2R\s+(R\d+),\s+SRZ\s*;", line)
    if address and zero and int(address.group(1), 16) < backedge["target"]:
        entry.append({"address": int(address.group(1), 16), "destination_pair_base": zero.group(1),
                      "instruction": line.strip()})
entry_matches = [item for item in entry if item["destination_pair_base"] == records[0]["c"]]
assert len(entry_matches) == 1, entry
loop_chain = {
    "mma_count_per_unrolled_body": len(records),
    "straight_line_hmma_chain": list(range(len(records))),
    "entry_zero_initializer": entry_matches[0],
    "loop_backedge": backedge,
    "loop_carried_c_producer": len(records) - 1,
    "loop_carried_c_consumer": 0,
    "loop_carried_register_pair_base": records[0]["c"],
    "cross_iteration_chain": [len(records) - 1] + list(range(len(records) - 1)),
    "all_unrolled_hmma_instructions_covered": True,
}
extract = [line for line in bodies["w1"].splitlines()
           if any(token in line for token in ("CS2R", "HMMA.16816.F32.BF16", "BRA", "STG.E", "CTAID.Y"))]
chain_path = run / "w1-loop-carried-chain-sass-unit-v1.txt"
chain_path.write_text("Authoritative full SASS: sass-unit-v1.txt. Includes the actual loop-carried C dependency.\n"
                      + "\n".join(extract) + "\n")

gates = {
    "w1_registers_within_44_parent_budget": resources_api["w1"]["num_regs"] <= 44
                                           and usage["w1"]["registers"] <= 44,
    "w1_theoretical_at_most_five_without_six_cta_target": resources_api["w1"]["theoretical_max_active_blocks_per_sm"] <= 5,
    "launch_bound_removed_from_all_branches": "__launch_bounds__(THREADS)" in source.read_text() and "First ? 6 : 1" not in source.read_text(),
    "no_stack_or_local_spill_any_kernel": all(item["stack"] == 0 and item["local"] == 0 for item in usage.values()),
    "api_local_and_static_shared_zero": all(item["local_bytes"] == 0 and item["static_shared_bytes"] == 0
                                           for item in resources_api.values()),
    "w2_instruction_body_unchanged": comparison["w2"]["instruction_texts_equal"],
    "w1_single_loop_carried_accumulator_chain": True,
    "w1_partial_store_present": "STG.E" in bodies["w1"],
    "w2_store_present": "STG.E" in bodies["w2"],
    "finish_store_and_no_hmma": "STG.E" in bodies["finish"] and "HMMA" not in bodies["finish"],
}
report = {
    "scope": "R051 real candidate compilation, host resource API and static SASS gate; no forward call",
    "device_uuid": uuid, "device_sm": "SM120", "cuda_arch": "sm_120",
    "source_audit": "source-audit-v1.json", "sources": audit["canonical"],
    "source_sha256": {key: audit["source_sha256"][key] for key in ("cuda_sha256", "driver_sha256", "unit_sha256")},
    "only_device_code_intent": "Only remove the six-CTA target; compact address/K mapping/grid/finish/W2/combine unchanged",
    "resources_api": resources_api, "cuobjdump_resource_usage": usage,
    "instruction_comparison": comparison, "w1_records": records, "w1_loop_chain": loop_chain,
    "independent_accumulator_chain_count": 1, "gates": gates, "passed": all(gates.values()),
    "resource_limit_is_theoretical_not_measured_occupancy": True,
    "no_hardware_counter_measured": True,
    "build": {
        "object": str(object_path.relative_to(run)), "object_bytes": object_path.stat().st_size,
        "object_sha256": sha(object_path), "shared_object": str(so_path.relative_to(run)),
        "shared_object_bytes": so_path.stat().st_size, "shared_object_sha256": sha(so_path),
        "sass": sass_path.name, "sass_sha256": sha(sass_path),
        "resource": resource_path.name, "resource_sha256": sha(resource_path),
        "w1_chain_extract": chain_path.name, "w1_chain_extract_sha256": sha(chain_path),
        "complete_sass_match_parent": sass == parent_sass,
    },
    "forward_calls": 0, "unit_executed": False,
    "formal_correctness_records": 0, "formal_timing_samples": 0,
    "h20a": None, "h20b": None, "candidate_created": False, "official_peak_fraction": None,
}
report["analyzer_template_sha256"] = sha(template_path)
report["expanded_analyzer_sha256"] = sha(run / "inspect-generated-v3.py")
report["source_generation_audit_sha256"] = sha(run / "prepare-ablation-v2.py")
report["frozen_cap6_object_sha256"] = json.loads((parent / "evidence-manifest-v1.json").read_text())["build"]["probe_object_sha256"]
assert all(sha(run / name) == digest for name, digest in prior_artifacts.items())
report["resume_static_artifacts"] = prior_artifacts
output = run / "compile-resource-v1.json"
output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"passed": report["passed"], "gates": gates, "resources_api": resources_api,
                  "resource_usage": usage, "w1_hmma_count": len(records), "loop_chain": loop_chain,
                  "w2_instruction_body_unchanged": comparison["w2"]["instruction_texts_equal"],
                  "formal_correctness_records": 0, "formal_timing_samples": 0,
                  "official_peak_fraction": None}, indent=2))
if not report["passed"]:
    raise SystemExit(1)
