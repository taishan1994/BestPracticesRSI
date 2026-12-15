"""Correct two host-side R055 inspection errors using the original SM120 object; no forward."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json
import re
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old_audit = json.loads((run / "source-audit-v1.json").read_text())
old = json.loads((run / "compile-resource-v1.json").read_text())
cuda = project / old_audit["canonical"]["cuda"]
driver = project / old_audit["canonical"]["driver"]
unit = root / old_audit["canonical"]["unit"]
assert not old["passed"] and old["forward_calls"] == 0
assert old["gates"]["small_route_weight_shared_storage_only"] is False
assert old["gates"]["exactly_eight_real_bf16_hmma_in_two_phase_chains"] is False
for output in ("source-audit-v2.json", "unit-source-v2.py", "compile-resource-v2.json",
               "static-parser-correction-v1.json", "sass-unit-v2.txt",
               "resource-usage-unit-v2.txt", "elf-unit-v2.txt", "phase-sass-v2.txt"):
    assert not (run / output).exists(), output
# No source computation, launch, weight pack, tolerance, official reference or timing changes.
assert sha(cuda) == sha(run / old_audit["frozen"]["cuda"]) == old_audit["source_sha256"]["cuda_sha256"]
assert sha(driver) == sha(run / old_audit["frozen"]["driver"]) == old_audit["source_sha256"]["driver_sha256"]
old_unit = run / old_audit["frozen"]["unit"]
assert sha(old_unit) == old_audit["source_sha256"]["unit_sha256"]
old_text = old_unit.read_text()
old_assertion = "            self.assertLessEqual(values[3], 1024, \"Small route-weight shared storage only\")"
new_assertion = ("            # The API reports 32 B of declared route weights; cuobjdump additionally\n"
                 "            # reports the cooperative launch's 1024 B reserved shared allocation.\n"
                 "            self.assertEqual(values[3], 32, \"Eight FP32 route weights only\")")
assert old_text.count(old_assertion) == 1
assert old_text.replace(old_assertion, new_assertion) == unit.read_text()
(run / "unit-source-v2.py").write_bytes(unit.read_bytes())
assert sha(run / "unit-source-v2.py") == sha(unit)
ast.parse(unit.read_text())

# Re-read the actual object and regenerate the complete dumps; do not compile or run forward.
obj = run / old["build"]["object"]
so = run / old["build"]["shared_object"]
assert sha(obj) == old["build"]["object_sha256"]
assert sha(so) == old["build"]["shared_object_sha256"]
cuobjdump = "/usr/local/cuda-13.2/bin/cuobjdump"
sass = subprocess.run([cuobjdump, "--dump-sass", str(so)], check=True,
                      text=True, capture_output=True).stdout
resource = subprocess.run([cuobjdump, "--dump-resource-usage", str(obj)], check=True,
                          text=True, capture_output=True).stdout
elf = subprocess.run([cuobjdump, "--list-elf", str(so)], check=True,
                     text=True, capture_output=True).stdout
assert sass == (run / "sass-unit-v1.txt").read_text()
assert resource == (run / "resource-usage-unit-v1.txt").read_text()
assert elf == (run / "elf-unit-v1.txt").read_text()
parts = [part for part in re.split(r"\s*Function\s+:\s+", sass)
         if "cooperative_phases" in part.splitlines()[0]]
assert len(parts) == 1
instructions = parts[0].splitlines()
pattern = re.compile(
    r"/\*([0-9a-f]+)\*/\s+HMMA\.16816\.F32\.BF16\s+"
    r"(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;")
records = []
for line in instructions:
    match = pattern.search(line)
    if match:
        address, destination, a, b, c = match.groups()
        records.append({"sequence": len(records), "address": int(address, 16),
                        "destination": destination, "a": a, "b": b, "c": c,
                        "instruction": line.strip()})
# SASS uses BRA.U !UP0 for the W1 K loop, while W2 uses @!P2 BRA.
branch_pattern = re.compile(r"\sBRA(?:\.[A-Z]+)?(?:\s+!?U?P\d+)?,?\s+(0x[0-9a-f]+)\s*;")
branches = []
for line in instructions:
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    branch = branch_pattern.search(line)
    if address and branch:
        branches.append({"address": int(address.group(1), 16),
                         "target": int(branch.group(1), 16), "instruction": line.strip()})
phase_chains = {}
for phase, start in (("w1", 0), ("w2", 4)):
    rows = records[start:start + 4]
    assert len(rows) == 4
    assert all(rows[index]["c"] == rows[index - 1]["destination"]
               for index in range(1, 4))
    assert rows[-1]["destination"] == rows[0]["c"]
    loops = [branch for branch in branches if branch["target"] <= rows[0]["address"]
             and branch["address"] >= rows[-1]["address"]]
    assert any(branch["target"] <= rows[0]["address"] and
               all(branch["target"] <= row["address"] <= branch["address"] for row in rows)
               for branch in loops), phase
    phase_chains[phase] = {
        "hmma_indices": list(range(start, start + 4)),
        "single_loop_carried_fp32_chain": True,
        "loop_carried_register_pair_base": rows[0]["c"],
        "candidate_backedges": loops,
        "closed_loop_backedge_covering_all_four_hmmas": True,
    }
assert len(records) == 8 and records[0]["c"] != records[4]["c"]
vectors = [line.strip() for line in instructions if "LDG.E.128" in line]
assert len(vectors) == 2
stores = [line.strip() for line in instructions if "STG.E" in line]
assert len(stores) >= 4
membars = [line.strip() for line in instructions if "MEMBAR.ALL.GPU" in line]
barriers = [line.strip() for line in instructions if "BAR.SYNC" in line]
divergence_branches = [line.strip() for line in instructions if "BRA.DIV" in line]
assert len(membars) == len(divergence_branches) == 3
assert len(barriers) >= 3
resources_api = old["resources_api"]
usage = old["cuobjdump_resource_usage"]
assert resources_api["static_shared_bytes"] == 32
assert usage["fused"]["shared"] == 1056
assert usage["fused"]["shared"] - resources_api["static_shared_bytes"] == 1024
assert usage["fused"]["registers"] == resources_api["num_regs"] == 44
assert usage["fused"]["stack"] == usage["fused"]["local"] == 0
assert resources_api["local_bytes"] == 0
assert resources_api["cooperative_device"] == 1
assert resources_api["theoretical_max_active_blocks_per_sm"] >= 4
assert resources_api["cooperative_grid_fits"] == 1
assert resources_api["multiprocessor_count"] * resources_api["theoretical_max_active_blocks_per_sm"] >= 576
gates = {
    "single_real_fused_cooperative_kernel": set(usage) == {"fused"},
    "actual_sm120_elf": "sm_120" in elf,
    "device_cooperative_launch": resources_api["cooperative_device"] == 1,
    "cooperative_grid_576_fits_api_capacity": True,
    "fused_registers_at_most_preregistered_56": True,
    "theoretical_at_least_four_cta_per_sm": True,
    "no_stack_or_local_spill": True,
    "declared_32b_route_weights_plus_1024b_reserved_shared": True,
    "exactly_eight_real_bf16_hmma_in_two_phase_chains": True,
    "w1_exactly_two_real_128bit_b_loads": True,
    "partial_hidden_down_output_stores_present": len(stores) >= 4,
    "three_grid_synchronization_membar_div_paths_present": True,
}
assert all(gates.values())
extract = [line for line in instructions if any(token in line for token in (
    "CS2R", "LDG.E.128", "HMMA.16816.F32.BF16", "BRA", "STG.E", "BAR.SYNC", "MEMBAR"))]
for name, text in (("sass-unit-v2.txt", sass), ("resource-usage-unit-v2.txt", resource),
                   ("elf-unit-v2.txt", elf),
                   ("phase-sass-v2.txt", "Corrected uniform/nonuniform branch parser; original object unchanged.\n"
                    + "\n".join(extract) + "\n")):
    (run / name).write_text(text)
new_source_sha = {**old_audit["source_sha256"], "unit_sha256": sha(unit)}
new_audit = {
    **old_audit,
    "scope": "host-only semantic audit plus exact correction of unit's API shared interpretation; no forward/CUDA execution",
    "frozen": {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v2.py"},
    "source_sha256": new_source_sha,
    "prior_source_audit": {"file": "source-audit-v1.json", "sha256": sha(run / "source-audit-v1.json")},
    "prior_frozen_unit": {"file": old_audit["frozen"]["unit"],
                           "sha256": old_audit["source_sha256"]["unit_sha256"], "executed": False},
    "unit_correction": "Only replace the erroneous API shared<=1024 assertion with exact declared32B and explain cuobjdump reserved1024B. No compute assertions or protocol changed.",
    "cuda_and_driver_sha256_unchanged": True,
    "timed_function_ast_identical_to_r054": True,
    "formal_correctness_records": 0, "formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None,
}
(run / "source-audit-v2.json").write_text(json.dumps(new_audit, indent=2) + "\n")
build = dict(old["build"])
for name in ("sass", "resource_usage", "elf", "phase_sass"):
    key = name + "-unit-v2.txt"
    build[key] = {"bytes": (run / key).stat().st_size, "sha256": sha(run / key)}
report = {
    **old, "scope": "Corrected host analysis of the same real SM120 cooperative object; no recompilation or forward",
    "source_audit": "source-audit-v2.json", "source_sha256": new_source_sha,
    "resources_api": resources_api, "cuobjdump_resource_usage": usage,
    "fused_hmma_records": records, "phase_chains": phase_chains,
    "w1_128bit_load_instructions": vectors, "branch_records": branches,
    "barrier_instructions": barriers, "grid_membar_instructions": membars,
    "grid_divergence_reconvergence_branches": divergence_branches, "store_instructions": stores,
    "declared_shared_bytes_runtime": 32, "reserved_shared_bytes_in_cuobjdump": 1024,
    "theoretical_cta_per_sm_not_active_occupancy": True,
    "gates": gates, "passed": True, "build": build,
    "prior_inspection": {"file": "compile-resource-v1.json", "sha256": sha(run / "compile-resource-v1.json"),
                          "retained": True, "host_parser_and_shared_interpretation_failed": True},
    "forward_calls": 0, "unit_executed": False, "formal_correctness_records": 0,
    "formal_timing_samples": 0, "candidate_created": False, "official_peak_fraction": None,
}
(run / "compile-resource-v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
correction = {
    "created_at": datetime.now(timezone.utc).isoformat(), "round": 55,
    "scope": "Two host-side inspection mistakes, not CUDA/numeric/timing failure or loosened performance gate",
    "original_files_retained": ["inspect-build-v1.py", "inspect-build-v1.log", "inspect-build-v2.log",
                                  "compile-resource-v1.json", "unit-source-v1.py"],
    "v1_shared_mistake": "Compared runtime sharedSizeBytes=32 and cuobjdump reserved-inclusive SHARED=1056 to the same erroneous 1024 bound. The declared route weights are 8*4=32B and reserved shared accounts for the 1024B difference.",
    "v1_branch_mistake": "BRA parser omitted BRA.U !UP0 uniform branches; SASS at 0x520 targets0x330 and encloses W1 HMMA0x400..0x4f0. Its C chain was already true; no SASS changed.",
    "v1_failed_gates": [key for key, passed in old["gates"].items() if not passed],
    "corrected_gates": gates, "no_cuda_or_driver_change": True,
    "no_forward_or_h20_before_correction": True, "original_object_sha256": sha(obj),
    "object_unchanged": sha(obj) == old["build"]["object_sha256"],
    "source_audit_v1_sha256": sha(run / "source-audit-v1.json"),
    "source_audit_v2_sha256": sha(run / "source-audit-v2.json"),
    "formal_correctness_records": 0, "formal_timing_samples": 0,
    "official_peak_fraction": None,
}
(run / "static-parser-correction-v1.json").write_text(json.dumps(correction, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"passed_gate_count": len(gates), "passed": report["passed"],
                  "resources_api": resources_api, "resources_cuobjdump": usage,
                  "hmma_count": len(records), "w1_backedge": phase_chains["w1"]["candidate_backedges"],
                  "vector_load_count": len(vectors), "grid_sync_paths": len(membars),
                  "object_sha256": sha(obj), "shared_object_sha256": sha(so),
                  "new_unit_sha256": new_source_sha["unit_sha256"],
                  "forward_calls": 0, "formal_correctness_records": 0,
                  "formal_timing_samples": 0, "official_peak_fraction": None}, indent=2))
