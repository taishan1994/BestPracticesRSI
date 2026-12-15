"""Compile R054's two-unroll W1 pair128 implementation and inspect real SASS before forward."""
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
audit = json.loads((run / "source-audit-v1.json").read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
uuid = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert os.environ["CUDA_VISIBLE_DEVICES"] == uuid
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == uuid.removeprefix("GPU-")
source = tools / "t1_packed_mma_w1_pair128_u2_probe.cu"
for key, frozen, canonical in (
        ("cuda_sha256", audit["frozen"]["cuda"], source),
        ("driver_sha256", audit["frozen"]["driver"], tools / "t1_packed_mma_w1_pair128_u2_probe.py"),
        ("unit_sha256", audit["frozen"]["unit"], root / "tests/test_t1_mma_w1_pair128_u2_probe.py")):
    assert sha(run / frozen) == sha(canonical) == audit["source_sha256"][key], frozen
for name in ("compile-resource-v1.json", "sass-unit-v1.txt", "resource-usage-unit-v1.txt", "w1-chain-v1.txt"):
    assert not (run / name).exists(), name
build = run / "build-unit-v1"
build.mkdir()
probe = load(name="t1_bf16_mma_w1_pair128_u2_v1", sources=[str(source)], build_directory=str(build),
             extra_include_paths=[str(root / "third_party/cutlass-4.3.5/include")],
             extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=True)
values = probe.resource_probe()  # Resource query only: zero forward/MMA launches.
assert len(values) == 10
fields = ["num_regs", "theoretical_max_active_blocks_per_sm", "local_bytes", "static_shared_bytes", "max_threads_per_block"]
resources_api = {"w1": dict(zip(fields, values[:5])), "w2": dict(zip(fields, values[5:]))}
cuobjdump = "/usr/local/cuda-13.2/bin/cuobjdump"
object_path = build / "t1_packed_mma_w1_pair128_u2_probe.cuda.o"
so_path = build / "t1_bf16_mma_w1_pair128_u2_v1.so"
sass = subprocess.run([cuobjdump, "--dump-sass", str(so_path)], check=True, text=True, capture_output=True).stdout
resource = subprocess.run([cuobjdump, "--dump-resource-usage", str(object_path)], check=True, text=True, capture_output=True).stdout
(run / "sass-unit-v1.txt").write_text(sass)
(run / "resource-usage-unit-v1.txt").write_text(resource)

def body(marker, text=sass):
    chosen = [part for part in re.split(r"\s*Function\s+:\s+", text) if marker in part.splitlines()[0]]
    assert len(chosen) == 1, marker
    return chosen[0]


def instructions(marker, text=sass):
    result = [line.strip() for line in body(marker, text).splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]
    assert result, marker
    return result


bodies = {kind: body(marker) for kind, marker in (
    ("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE"), ("finish", "w1_finish"), ("combine", "combine_one"))}
usage = {}
for match in re.finditer(r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", resource):
    symbol, regs, stack, shared, local = match.groups()
    kind = next((kind for kind, marker in (("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
                                           ("finish", "w1_finish"), ("combine", "combine_one")) if marker in symbol), None)
    if kind:
        assert kind not in usage
        usage[kind] = {"symbol": symbol, "registers": int(regs), "stack": int(stack), "shared": int(shared), "local": int(local)}
assert set(usage) == {"w1", "w2", "finish", "combine"}
parent_sass = (run.parent / "r053-t1-mma-w1-pair128/sass-unit-v1.txt").read_text()
comparison = {}
for kind, marker in (("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE")):
    actual, expected = instructions(marker), instructions(marker, parent_sass)
    comparison[kind] = {"actual_instruction_count": len(actual), "parent_instruction_count": len(expected),
                        "instruction_texts_equal": actual == expected,
                        "actual_instruction_sha256": hashlib.sha256("\n".join(actual).encode()).hexdigest(),
                        "parent_instruction_sha256": hashlib.sha256("\n".join(expected).encode()).hexdigest()}
vectors = [line.strip() for line in bodies["w1"].splitlines() if "LDG.E.128" in line]
pattern = re.compile(r"/\*([0-9a-f]+)\*/\s+HMMA\.16816\.F32\.BF16\s+(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;")
records, latest = [], {}
for line in bodies["w1"].splitlines():
    match = pattern.search(line)
    if not match:
        continue
    address, destination, a, b, c = match.groups()
    records.append({"sequence": len(records), "address": int(address, 16), "destination": destination,
                    "a": a, "b": b, "c": c, "straight_line_c_producer": latest.get(c), "instruction": line.strip()})
    latest[destination] = len(records) - 1
assert records, "W1 BF16 body is mandatory"
serials = [item["straight_line_c_producer"] for item in records] == [None] + list(range(len(records) - 1))
branches = []
for line in bodies["w1"].splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    branch = re.search(r"(@!?P\d+\s+)?BRA\s+(0x[0-9a-f]+)\s*;", line)
    if address and branch:
        branches.append({"address": int(address.group(1), 16), "target": int(branch.group(2), 16), "instruction": line.strip()})
backedges = [branch for branch in branches if branch["target"] <= records[0]["address"]]
loop_ok = len(backedges) == 1
backedge = backedges[0] if loop_ok else None
if loop_ok:
    loop_ok = all(backedge["target"] <= item["address"] <= backedge["address"] for item in records)
    loop_ok = loop_ok and all(records[index]["c"] == records[index - 1]["destination"] for index in range(1, len(records)))
    loop_ok = loop_ok and records[-1]["destination"] == records[0]["c"]
entry = []
if loop_ok:
    for line in bodies["w1"].splitlines():
        address = re.search(r"/\*([0-9a-f]+)\*/", line)
        zero = re.search(r"CS2R\s+(R\d+),\s+SRZ\s*;", line)
        if address and zero and int(address.group(1), 16) < backedge["target"]:
            entry.append({"address": int(address.group(1), 16), "destination_pair_base": zero.group(1), "instruction": line.strip()})
entry_matches = [item for item in entry if item["destination_pair_base"] == records[0]["c"]]
single_chain = serials and loop_ok and len(entry_matches) == 1
loop_chain = {"mma_count_per_unrolled_body": len(records), "straight_line_hmma_chain": list(range(len(records))),
              "entry_zero_initializer": entry_matches[0] if len(entry_matches) == 1 else None,
              "loop_backedge": backedge, "loop_carried_c_producer": len(records) - 1 if single_chain else None,
              "loop_carried_c_consumer": 0 if single_chain else None,
              "loop_carried_register_pair_base": records[0]["c"] if single_chain else None,
              "cross_iteration_chain": [len(records) - 1] + list(range(len(records) - 1)) if single_chain else None,
              "all_unrolled_hmma_instructions_covered": single_chain, "branches": branches, "entry_candidates": entry}
extract = [line for line in bodies["w1"].splitlines() if any(token in line for token in ("CS2R", "LDG.E.128", "HMMA.16816.F32.BF16", "BRA", "STG.E", "CTAID.Y"))]
(run / "w1-chain-v1.txt").write_text("Full authoritative SASS: sass-unit-v1.txt. Expected two-unroll/four-HMMA single chain.\n" + "\n".join(extract) + "\n")
gates = {
    "w1_exactly_two_real_128bit_loads": len(vectors) == 2,
    "w1_exactly_four_hmmas_one_loop_carried_accumulator_chain": len(records) == 4 and single_chain,
    "w1_actual_address_and_load_instruction_body_changed": not comparison["w1"]["instruction_texts_equal"],
    "w1_registers_at_most_measured_six_cta_budget": resources_api["w1"]["num_regs"] <= 42 and usage["w1"]["registers"] <= 42,
    "w1_theoretical_six_active_blocks_per_sm": resources_api["w1"]["theoretical_max_active_blocks_per_sm"] == 6,
    "no_stack_or_local_spill_any_kernel": all(item["stack"] == item["local"] == 0 for item in usage.values()),
    "api_local_and_static_shared_zero": all(item["local_bytes"] == item["static_shared_bytes"] == 0 for item in resources_api.values()),
    "w2_instruction_body_unchanged": comparison["w2"]["instruction_texts_equal"],
    "w1_partial_store_present": "STG.E" in bodies["w1"], "w2_store_present": "STG.E" in bodies["w2"],
    "finish_store_and_no_hmma": "STG.E" in bodies["finish"] and "HMMA" not in bodies["finish"],
}
report = {
    "scope": "R054 real SM120 compile/resource/SASS/static gate, no forward", "round": 54,
    "device_uuid": uuid, "device_sm": "SM120", "cuda_arch": "sm_120", "source_audit": "source-audit-v1.json",
    "sources": audit["canonical"], "source_sha256": audit["source_sha256"],
    "pair128_unchanged_except_w1_unroll_2": True, "w1_layout": "[E,K/32,N/8,32,2,4]",
    "parent_r053_cuda_sha256": audit["parent_r053_cuda_sha256"],
    "resources_api": resources_api, "cuobjdump_resource_usage": usage, "instruction_comparison": comparison,
    "w1_records": records, "w1_loop_chain": loop_chain, "w1_128bit_load_instructions": vectors,
    "independent_accumulator_chain_count": 1 if single_chain else None,
    "gates": gates, "passed": all(gates.values()), "resource_limit_is_theoretical_not_measured_occupancy": True,
    "no_hardware_counter_measured": True,
    "build": {**{key: str(path.relative_to(run)) for key, path in (("object", object_path), ("shared_object", so_path))},
              "object_bytes": object_path.stat().st_size, "object_sha256": sha(object_path),
              "shared_object_bytes": so_path.stat().st_size, "shared_object_sha256": sha(so_path),
              "sass": "sass-unit-v1.txt", "sass_sha256": sha(run / "sass-unit-v1.txt"),
              "resource": "resource-usage-unit-v1.txt", "resource_sha256": sha(run / "resource-usage-unit-v1.txt"),
              "w1_chain_extract": "w1-chain-v1.txt", "w1_chain_extract_sha256": sha(run / "w1-chain-v1.txt")},
    "forward_calls": 0, "unit_executed": False, "formal_correctness_records": 0, "formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None,
}
(run / "compile-resource-v1.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"passed": report["passed"], "gates": gates, "resources_api": resources_api, "resource_usage": usage,
                  "mma_count": len(records), "vector_loads": vectors, "loop_chain": loop_chain,
                  "correctness_records": 0, "timing_samples": 0, "official_peak_fraction": None}, indent=2))
if not report["passed"]:
    raise SystemExit(1)
