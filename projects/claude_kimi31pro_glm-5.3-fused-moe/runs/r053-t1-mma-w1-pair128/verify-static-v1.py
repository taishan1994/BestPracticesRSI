"""Revalidate R053's emitted SASS, resource data, source hashes and actual compile launcher; no CUDA import."""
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
log = (run / "compile-resource-v1.log").read_text()
assert launcher["exit_code"] == (0 if report["passed"] else 1)
assert launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == report["device_uuid"]
assert launcher["environment_overrides"]["TORCH_CUDA_ARCH_LIST"] == "12.0"
assert "-gencode=arch=compute_120,code=sm_120" in log
assert "-lineinfo" in log
assert Path(launcher["command"][-1]).samefile(run / "inspect-build-v1.py")
for kind in ("cuda", "driver", "unit"):
    root_path = root if kind == "unit" else project
    path = root_path / audit["canonical"][kind]
    assert sha(path) == sha(run / audit["frozen"][kind]) == report["source_sha256"][kind + "_sha256"], kind
for key in ("object", "shared_object", "sass", "resource", "w1_chain_extract"):
    path = run / report["build"][key]
    assert path.is_file() and sha(path) == report["build"][key + "_sha256"], key
    assert path.stat().st_size == report["build"][key + "_bytes"] if key in ("object", "shared_object") else True

sass = (run / report["build"]["sass"]).read_text()
resource = (run / report["build"]["resource"]).read_text()
def body(marker):
    parts = [part for part in re.split(r"\s*Function\s+:\s+", sass) if marker in part.splitlines()[0]]
    assert len(parts) == 1, marker
    return parts[0]


def instructions(marker):
    return [line.strip() for line in body(marker).splitlines() if re.match(r"^\*/|^\s*/\*[0-9a-f]+\*/", line)]


bodies = {key: body(marker) for key, marker in (
    ("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE"),
    ("finish", "w1_finish"), ("combine", "combine_one"))}
actual_vectors = [line.strip() for line in bodies["w1"].splitlines() if "LDG.E.128" in line]
assert actual_vectors == report["w1_128bit_load_instructions"]
assert actual_vectors, "uint4 source did not yield a real 128-bit SASS instruction"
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
assert records == report["w1_records"]
assert len(records) == 8
assert [item["straight_line_c_producer"] for item in records] == [None, 0, 1, 2, 3, 4, 5, 6]
branches = []
for line in bodies["w1"].splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    branch = re.search(r"(@!?P\d+\s+)?BRA\s+(0x[0-9a-f]+)\s*;", line)
    if address and branch:
        branches.append({"address": int(address.group(1), 16), "target": int(branch.group(2), 16), "instruction": line.strip()})
backedges = [branch for branch in branches if branch["target"] <= records[0]["address"]]
assert len(backedges) == 1 and backedges[0] == report["w1_loop_chain"]["loop_backedge"]
assert all(backedges[0]["target"] <= item["address"] <= backedges[0]["address"] for item in records)
assert records[7]["destination"] == records[0]["c"]
assert all(records[index]["c"] == records[index - 1]["destination"] for index in range(1, 8))
entry = []
for line in bodies["w1"].splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    zero = re.search(r"CS2R\s+(R\d+),\s+SRZ\s*;", line)
    if address and zero and int(address.group(1), 16) < backedges[0]["target"]:
        entry.append({"address": int(address.group(1), 16), "destination_pair_base": zero.group(1), "instruction": line.strip()})
assert [item for item in entry if item["destination_pair_base"] == records[0]["c"]] == [
    report["w1_loop_chain"]["entry_zero_initializer"]]
expected_chain = {
    "mma_count_per_unrolled_body": 8, "straight_line_hmma_chain": list(range(8)),
    "entry_zero_initializer": report["w1_loop_chain"]["entry_zero_initializer"],
    "loop_backedge": backedges[0], "loop_carried_c_producer": 7, "loop_carried_c_consumer": 0,
    "loop_carried_register_pair_base": records[0]["c"],
    "cross_iteration_chain": [7, 0, 1, 2, 3, 4, 5, 6], "all_unrolled_hmma_instructions_covered": True,
}
assert expected_chain == report["w1_loop_chain"]
usage = {}
for match in re.finditer(r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", resource):
    symbol, regs, stack, shared, local = match.groups()
    kind = next((kind for kind, marker in (("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
                                           ("finish", "w1_finish"), ("combine", "combine_one")) if marker in symbol), None)
    if kind:
        assert kind not in usage
        usage[kind] = {"symbol": symbol, "registers": int(regs), "stack": int(stack), "shared": int(shared), "local": int(local)}
assert usage == report["cuobjdump_resource_usage"]
assert all(item["stack"] == item["local"] == 0 for item in usage.values())
for kind, marker in (("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE")):
    actual = [line.strip() for line in bodies[kind].splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]
    parent_sass = (run.parent / "r052-t1-mma-w1-kmajor-fragment/sass-unit-v1.txt").read_text()
    parent_body = [part for part in re.split(r"\s*Function\s+:\s+", parent_sass) if marker in part.splitlines()[0]]
    assert len(parent_body) == 1
    expected = [line.strip() for line in parent_body[0].splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]
    comparison = report["instruction_comparison"][kind]
    assert len(actual) == comparison["actual_instruction_count"]
    assert len(expected) == comparison["parent_instruction_count"]
    assert (actual == expected) == comparison["instruction_texts_equal"]
    assert hashlib.sha256("\n".join(actual).encode()).hexdigest() == comparison["actual_instruction_sha256"]
    assert hashlib.sha256("\n".join(expected).encode()).hexdigest() == comparison["parent_instruction_sha256"]
required = {
    "w1_real_128bit_lanes_load_present": bool(actual_vectors),
    "w1_exactly_eight_hmmas_one_loop_carried_accumulator_chain": True,
    "w1_actual_address_and_load_instruction_body_changed": not report["instruction_comparison"]["w1"]["instruction_texts_equal"],
    "w1_registers_at_most_measured_six_cta_budget": usage["w1"]["registers"] <= 42 and report["resources_api"]["w1"]["num_regs"] <= 42,
    "w1_theoretical_six_active_blocks_per_sm": report["resources_api"]["w1"]["theoretical_max_active_blocks_per_sm"] == 6,
    "no_stack_or_local_spill_any_kernel": all(item["stack"] == item["local"] == 0 for item in usage.values()),
    "api_local_and_static_shared_zero": all(item["local_bytes"] == item["static_shared_bytes"] == 0 for item in report["resources_api"].values()),
    "w2_instruction_body_unchanged": report["instruction_comparison"]["w2"]["instruction_texts_equal"],
    "w1_partial_store_present": "STG.E" in bodies["w1"], "w2_store_present": "STG.E" in bodies["w2"],
    "finish_store_and_no_hmma": "STG.E" in bodies["finish"] and "HMMA" not in bodies["finish"],
}
assert report["gates"] == required and all(required.values())
output = run / "static-verification-v1.json"
assert not output.exists()
result = {
    "round": 53, "passed": True, "scope": "Static SASS/resource and build provenance verification only; no forward, timing, or official score",
    "verify_script": "verify-static-v1.py", "verify_script_sha256": sha(Path(__file__).resolve()),
    "compile_resource_report_sha256": sha(run / "compile-resource-v1.json"),
    "compile_log_sha256": sha(run / "compile-resource-v1.log"), "compile_launcher_sha256": sha(run / "compile-resource-v1.log.launcher.json"),
    "gates": required, "instruction_counts": {key: len([line for line in text.splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]) for key, text in bodies.items()},
    "w1_128bit_load_instruction_count": len(actual_vectors), "w1_hmma_count": len(records),
    "w1_single_loop_carried_chain": expected_chain, "w1_actual_address_instruction_body_changed": True,
    "w2_actual_instruction_body_unchanged": True, "resource_usage": usage, "resources_api": report["resources_api"],
    "resource_limit_semantics": "CUDA API theoretical only; no hardware-counter active occupancy/DRAM/cache measurement",
    "formal_correctness_records": 0, "formal_timing_samples": 0, "candidate_created": False,
    "official_peak_fraction": None, "knowledge_uses": [],
}
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"passed": True, "gates": required, "instruction_counts": result["instruction_counts"],
                  "w1_128bit_loads": len(actual_vectors), "w1_hmmas": len(records),
                  "formal_correctness_records": 0, "formal_timing_samples": 0}, indent=2))
