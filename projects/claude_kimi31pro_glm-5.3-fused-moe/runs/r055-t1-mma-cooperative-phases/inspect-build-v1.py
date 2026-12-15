"""Compile H27 and check the real fused object before any forward call."""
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
source = tools / "t1_packed_mma_cooperative_phases_probe.cu"
for key, frozen, canonical in (
        ("cuda_sha256", audit["frozen"]["cuda"], source),
        ("driver_sha256", audit["frozen"]["driver"], tools / "t1_packed_mma_cooperative_phases_probe.py"),
        ("unit_sha256", audit["frozen"]["unit"], root / "tests/test_t1_mma_cooperative_phases_probe.py")):
    assert sha(run / frozen) == sha(canonical) == audit["source_sha256"][key], frozen
for name in ("compile-resource-v1.json", "sass-unit-v1.txt", "resource-usage-unit-v1.txt",
             "elf-unit-v1.txt", "phase-sass-v1.txt"):
    assert not (run / name).exists(), name
build = run / "build-unit-v1"
build.mkdir()
probe = load(name="t1_bf16_mma_cooperative_phases_v1", sources=[str(source)],
             build_directory=str(build),
             extra_include_paths=[str(root / "third_party/cutlass-4.3.5/include")],
             extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo"], verbose=True)
values = probe.resource_probe()  # CUDA resource/capability query, no forward.
assert len(values) == 9
fields = ["num_regs", "theoretical_max_active_blocks_per_sm", "local_bytes",
          "static_shared_bytes", "max_threads_per_block", "cooperative_device",
          "multiprocessor_count", "cooperative_grid_blocks", "cooperative_grid_fits"]
resources_api = dict(zip(fields, values))
cuobjdump = "/usr/local/cuda-13.2/bin/cuobjdump"
object_path = build / "t1_packed_mma_cooperative_phases_probe.cuda.o"
so_path = build / "t1_bf16_mma_cooperative_phases_v1.so"
sass = subprocess.run([cuobjdump, "--dump-sass", str(so_path)], check=True,
                      text=True, capture_output=True).stdout
resource = subprocess.run([cuobjdump, "--dump-resource-usage", str(object_path)],
                          check=True, text=True, capture_output=True).stdout
elf = subprocess.run([cuobjdump, "--list-elf", str(so_path)], check=True,
                     text=True, capture_output=True).stdout
for name, text in (("sass-unit-v1.txt", sass), ("resource-usage-unit-v1.txt", resource),
                   ("elf-unit-v1.txt", elf)):
    (run / name).write_text(text)


def body(marker, text=sass):
    chosen = [part for part in re.split(r"\s*Function\s+:\s+", text)
              if marker in part.splitlines()[0]]
    assert len(chosen) == 1, (marker, len(chosen))
    return chosen[0]


fused_body = body("cooperative_phases")
usage = {}
for match in re.finditer(
        r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
        resource):
    symbol, regs, stack, shared, local = match.groups()
    if "cooperative_phases" in symbol:
        assert "fused" not in usage
        usage["fused"] = {"symbol": symbol, "registers": int(regs), "stack": int(stack),
                           "shared": int(shared), "local": int(local)}
assert set(usage) == {"fused"}
pattern = re.compile(
    r"/\*([0-9a-f]+)\*/\s+HMMA\.16816\.F32\.BF16\s+"
    r"(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;")
records = []
for line in fused_body.splitlines():
    match = pattern.search(line)
    if match:
        address, destination, a, b, c = match.groups()
        records.append({"sequence": len(records), "address": int(address, 16),
                        "destination": destination, "a": a, "b": b, "c": c,
                        "instruction": line.strip()})
branches = []
for line in fused_body.splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    branch = re.search(r"(@!?P\d+\s+)?BRA\s+(0x[0-9a-f]+)\s*;", line)
    if address and branch:
        branches.append({"address": int(address.group(1), 16),
                         "target": int(branch.group(2), 16), "instruction": line.strip()})
phase_chains = {}
for phase, start in (("w1", 0), ("w2", 4)):
    rows = records[start:start + 4]
    chain = len(rows) == 4
    chain = chain and all(rows[index]["c"] == rows[index - 1]["destination"]
                          for index in range(1, len(rows)))
    chain = chain and rows[-1]["destination"] == rows[0]["c"]
    loops = [branch for branch in branches
             if rows and branch["target"] <= rows[0]["address"]
             and branch["address"] >= rows[-1]["address"]]
    phase_chains[phase] = {
        "hmma_indices": list(range(start, start + 4)),
        "single_loop_carried_fp32_chain": chain,
        "loop_carried_register_pair_base": rows[0]["c"] if chain else None,
        "candidate_backedges": loops,
        "closed_loop_backedge_covering_all_four_hmmas": any(
            branch["target"] <= rows[0]["address"] and
            all(branch["target"] <= row["address"] <= branch["address"] for row in rows)
            for branch in loops) if rows else False,
    }
vectors = [line.strip() for line in fused_body.splitlines() if "LDG.E.128" in line]
barriers = [line.strip() for line in fused_body.splitlines()
            if any(token in line for token in ("BAR.SYNC", "MEMBAR", "RED.E.ADD", "ATOM.E.ADD"))]
extract = [line for line in fused_body.splitlines()
           if any(token in line for token in ("CS2R", "LDG.E.128", "HMMA.16816.F32.BF16",
                                               "BRA", "STG.E", "BAR.SYNC", "MEMBAR"))]
(run / "phase-sass-v1.txt").write_text(
    "Full authoritative fused SASS: sass-unit-v1.txt. Expected W1 four-HMMA and W2 four-HMMA chains.\n"
    + "\n".join(extract) + "\n")
first_four = phase_chains["w1"]
last_four = phase_chains["w2"]
distinct_chains = len(records) == 8 and records[0]["c"] != records[4]["c"]
gates = {
    "single_real_fused_cooperative_kernel": set(usage) == {"fused"},
    "actual_sm120_elf": "sm_120" in elf,
    "device_cooperative_launch": resources_api["cooperative_device"] == 1,
    "cooperative_grid_576_fits_api_capacity": (
        resources_api["cooperative_grid_blocks"] == 576
        and resources_api["cooperative_grid_fits"] == 1
        and resources_api["multiprocessor_count"] * resources_api["theoretical_max_active_blocks_per_sm"] >= 576),
    "fused_registers_at_most_preregistered_56": (
        resources_api["num_regs"] <= 56 and usage["fused"]["registers"] <= 56),
    "theoretical_at_least_four_cta_per_sm": resources_api["theoretical_max_active_blocks_per_sm"] >= 4,
    "no_stack_or_local_spill": usage["fused"]["stack"] == usage["fused"]["local"] == 0
                              and resources_api["local_bytes"] == 0,
    "small_route_weight_shared_storage_only": (
        resources_api["static_shared_bytes"] <= 1024 and usage["fused"]["shared"] <= 1024),
    "exactly_eight_real_bf16_hmma_in_two_phase_chains": (
        len(records) == 8 and all(item["single_loop_carried_fp32_chain"] for item in phase_chains.values())
        and all(item["closed_loop_backedge_covering_all_four_hmmas"] for item in phase_chains.values())
        and distinct_chains),
    "w1_exactly_two_real_128bit_b_loads": len(vectors) == 2,
    "partial_hidden_down_output_stores_present": sum("STG.E" in line for line in fused_body.splitlines()) >= 4,
    "compiled_grid_barrier_or_atomic_synchronization_present": len(barriers) >= 3,
}
report = {
    "scope": "R055 real SM120 fused compile/resource/SASS/static gate; no forward",
    "round": 55, "device_uuid": uuid, "device_sm": "SM120", "cuda_arch": "sm_120",
    "source_audit": "source-audit-v1.json", "sources": audit["canonical"],
    "source_sha256": audit["source_sha256"], "parent_r054_cuda_sha256": audit["parent_r054_cuda_sha256"],
    "resources_api": resources_api, "cuobjdump_resource_usage": usage,
    "fused_hmma_records": records, "phase_chains": phase_chains,
    "w1_128bit_load_instructions": vectors, "branch_records": branches,
    "barrier_and_atomic_instructions": barriers,
    "independent_w1_k_accumulator_groups_per_virtual_tile": 1,
    "physical_cooperative_grid": [576, 1, 1], "virtual_w1_grid": [576, 2, 1],
    "gates": gates, "passed": all(gates.values()),
    "resource_limit_is_theoretical_not_measured_occupancy": True,
    "no_hardware_counter_measured": True,
    "build": {**{key: str(path.relative_to(run)) for key, path in (
        ("object", object_path), ("shared_object", so_path))},
        "object_bytes": object_path.stat().st_size, "object_sha256": sha(object_path),
        "shared_object_bytes": so_path.stat().st_size, "shared_object_sha256": sha(so_path)},
    "forward_calls": 0, "unit_executed": False, "formal_correctness_records": 0,
    "formal_timing_samples": 0, "candidate_created": False, "official_peak_fraction": None,
}
for name in ("sass-unit-v1.txt", "resource-usage-unit-v1.txt", "elf-unit-v1.txt", "phase-sass-v1.txt"):
    report["build"][name] = {"bytes": (run / name).stat().st_size, "sha256": sha(run / name)}
(run / "compile-resource-v1.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"passed": report["passed"], "gates": gates, "resources_api": resources_api,
                  "resource_usage": usage, "hmma_count": len(records),
                  "phase_chains": phase_chains, "vector_loads": vectors,
                  "barrier_and_atomic_instruction_count": len(barriers),
                  "correctness_records": 0, "timing_samples": 0,
                  "official_peak_fraction": None}, indent=2))
if not report["passed"]:
    raise SystemExit(1)
