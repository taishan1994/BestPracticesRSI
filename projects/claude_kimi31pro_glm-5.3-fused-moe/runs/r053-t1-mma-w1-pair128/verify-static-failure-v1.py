"""Verify and close R053's genuine resource-gate failure without running a forward or falsifying unit evidence."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v1.json").read_text())
report = json.loads((run / "compile-resource-v1.json").read_text())
launcher = json.loads((run / "compile-resource-v1.log.launcher.json").read_text())
assert report["passed"] is False and launcher["exit_code"] == 1
assert launcher["environment_overrides"] == {"CUDA_VISIBLE_DEVICES": "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36", "TORCH_CUDA_ARCH_LIST": "12.0"}
log = (run / "compile-resource-v1.log").read_text()
assert "-gencode=arch=compute_120,code=sm_120" in log and "-lineinfo" in log
assert '"passed": false' in log and '"num_regs": 44' in log
for kind in ("cuda", "driver", "unit"):
    path = (root if kind == "unit" else project) / audit["canonical"][kind]
    assert sha(path) == sha(run / audit["frozen"][kind]) == audit["source_sha256"][kind + "_sha256"], kind
for key in ("object", "shared_object", "sass", "resource", "w1_chain_extract"):
    path = run / report["build"][key]
    assert sha(path) == report["build"][key + "_sha256" if key != "w1_chain_extract" else key + "_sha256"], key
sass = (run / "sass-unit-v1.txt").read_text()
resource = (run / "resource-usage-unit-v1.txt").read_text()
def body(marker):
    selected = [part for part in re.split(r"\s*Function\s+:\s+", sass) if marker in part.splitlines()[0]]
    assert len(selected) == 1, marker
    return selected[0]


def instructions(marker, text=sass):
    selected = [part for part in re.split(r"\s*Function\s+:\s+", text) if marker in part.splitlines()[0]]
    assert len(selected) == 1, marker
    return [line.strip() for line in selected[0].splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]


w1 = body("mma_kernelILb1EEE")
w2 = body("mma_kernelILb0EEE")
finish = body("w1_finish")
vectors = [line.strip() for line in w1.splitlines() if "LDG.E.128" in line]
assert len(vectors) == 4 and vectors == report["w1_128bit_load_instructions"]
pattern = re.compile(r"/\*([0-9a-f]+)\*/\s+HMMA\.16816\.F32\.BF16\s+(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;")
records, latest = [], {}
for line in w1.splitlines():
    match = pattern.search(line)
    if not match:
        continue
    address, destination, a, b, c = match.groups()
    records.append({"sequence": len(records), "address": int(address, 16), "destination": destination,
                    "a": a, "b": b, "c": c, "straight_line_c_producer": latest.get(c), "instruction": line.strip()})
    latest[destination] = len(records) - 1
assert len(records) == 8 and records == report["w1_records"]
assert [item["straight_line_c_producer"] for item in records] == [None, 0, 1, 2, 3, 4, 5, 6]
branches = []
for line in w1.splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    branch = re.search(r"@!?P\d+\s+BRA\s+(0x[0-9a-f]+)\s*;", line)
    if address and branch:
        branches.append({"address": int(address.group(1), 16), "target": int(branch.group(1), 16), "instruction": line.strip()})
backedges = [branch for branch in branches if branch["target"] <= records[0]["address"]]
assert len(backedges) == 1 and backedges[0] == report["w1_loop_chain"]["loop_backedge"]
assert all(backedges[0]["target"] <= item["address"] <= backedges[0]["address"] for item in records)
assert records[7]["destination"] == records[0]["c"]
assert "STG.E" in w1 and "STG.E" in w2 and "STG.E" in finish and "HMMA" not in finish
parent_sass = (run.parent / "r052-t1-mma-w1-kmajor-fragment/sass-unit-v1.txt").read_text()
assert instructions("mma_kernelILb0EEE") == instructions("mma_kernelILb0EEE", parent_sass)
usage = {}
for match in re.finditer(r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", resource):
    symbol, regs, stack, shared, local = match.groups()
    kind = next((kind for kind, marker in (("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
                                           ("finish", "w1_finish"), ("combine", "combine_one")) if marker in symbol), None)
    if kind:
        usage[kind] = {"symbol": symbol, "registers": int(regs), "stack": int(stack), "shared": int(shared), "local": int(local)}
assert usage == report["cuobjdump_resource_usage"]
assert usage["w1"]["registers"] == report["resources_api"]["w1"]["num_regs"] == 44
assert report["resources_api"]["w1"]["theoretical_max_active_blocks_per_sm"] == 5
assert report["resources_api"]["w2"]["theoretical_max_active_blocks_per_sm"] == 6
assert all(item["stack"] == item["local"] == 0 for item in usage.values())
assert not report["gates"]["w1_registers_at_most_measured_six_cta_budget"]
assert not report["gates"]["w1_theoretical_six_active_blocks_per_sm"]
for name in ("unit-v1.log", "unit-v1-result.json", "probe-v1.json", "probe-build-result-v1.json"):
    assert not (run / name).exists(), name
result = {
    "round": 53, "status": "failed_static_resource_gate", "passed": False,
    "failure_stage": "static_w1_register_and_theoretical_cta_limit", "compile_succeeded": True,
    "failure_reasons": ["W1 is 44 registers, exceeding preregistered 42", "CUDA API theoretical W1 blocks per SM is 5, not required 6"],
    "gates": report["gates"], "resources_api": report["resources_api"], "resource_usage": usage,
    "w1_128bit_load_instruction_count": len(vectors), "w1_hmma_count": len(records),
    "w1_single_loop_carried_accumulator_chain": True, "w2_instruction_body_unchanged": True,
    "all_stack_local_zero": True, "resource_api_is_not_measured_active_occupancy": True,
    "unit_executed": False, "unit_pass_claimed": False, "formal_correctness_records": 0, "formal_timing_samples": 0,
    "candidate_created": False, "official_peak_fraction": None, "sm120_object_hashes": report["build"],
    "compile_log_sha256": sha(run / "compile-resource-v1.log"),
    "compile_launcher_sha256": sha(run / "compile-resource-v1.log.launcher.json"),
    "verification_script": "verify-static-failure-v1.py", "verification_script_sha256": sha(Path(__file__)),
    "knowledge_uses": [],
}
assert report["forward_calls"] == report["formal_correctness_records"] == report["formal_timing_samples"] == 0
assert report["candidate_created"] is False and report["official_peak_fraction"] is None
output = run / "static-verification-v1.json"
assert not output.exists()
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"status": result["status"], "failure_reasons": result["failure_reasons"],
                  "w1_128bit_loads": len(vectors), "w1_hmmas": len(records),
                  "formal_correctness_records": 0, "formal_timing_samples": 0}, indent=2))
