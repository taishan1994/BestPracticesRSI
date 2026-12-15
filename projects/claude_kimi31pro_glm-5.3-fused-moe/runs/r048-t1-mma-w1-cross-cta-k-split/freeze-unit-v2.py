"""Freeze real R048 v2 unit objects and analyze the compiled W1 C-use graph."""
from pathlib import Path
import hashlib
import json
import re
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
build = run / "build-unit-v2"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v3.json").read_text())
unit_launcher = json.loads((run / "unit-v2.log.launcher.json").read_text())
unit_log = (run / "unit-v2.log").read_text()
assert unit_launcher["exit_code"] == 0
assert unit_launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert re.search(r"\nRan 1 test in ([0-9.]+)s\n\nOK\n", unit_log)
assert "skipped=" not in unit_log
seconds = float(re.search(r"Ran 1 test in ([0-9.]+)s", unit_log).group(1))
for prefix, key in (
    ("unit-v1-", "unit_v2_source_sha256"),
):
    assert sha(root / "tests/test_t1_mma_w1_split_probe.py") == audit[key]
source_pairs = [
    (tools / "t1_packed_mma_w1_split_probe.cu", "v2_cuda_sha256"),
    (tools / "t1_packed_mma_w1_split_probe.py", "driver_source_sha256"),
    (root / "tests/test_t1_mma_w1_split_probe.py", "unit_v2_source_sha256"),
]
for path, key in source_pairs:
    assert sha(path) == audit[key], (path, key)
objects = sorted(build.glob("*.cuda.o"))
shared_objects = sorted(build.glob("*.so"))
assert len(objects) == 1 and len(shared_objects) == 1
obj, so = objects[0], shared_objects[0]
outputs = {
    name: run / name for name in (
        "resource-usage-unit-v2.txt", "sass-unit-v2.txt",
        "w1-single-chain-sass-unit-v2.txt", "sass-analysis-unit-v2.json",
        "unit-v2-result.json")
}
for name, path in outputs.items():
    assert not path.exists(), name
sandbox = "/usr/local/cuda-13.2/bin/cuobjdump"
resources = subprocess.check_output(
    [sandbox, "--dump-resource-usage", str(obj)], text=True)
assert "arch = sm_120" in resources and "REG" in resources
outputs["resource-usage-unit-v2.txt"].write_text(resources)
sass = subprocess.check_output(
    [sandbox, "--dump-sass", str(obj)], text=True)
assert "HMMA.16816.F32.BF16" in sass
outputs["sass-unit-v2.txt"].write_text(sass)
functions = re.split(r"\s*Function\s+:\s+", sass)
by_kind = {}
for kind, token in (
    ("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
    ("finish", "w1_finish"), ("combine", "combine_one"),
):
    selected = [part for part in functions if token in part.splitlines()[0]]
    assert len(selected) == 1, (kind, len(selected))
    by_kind[kind] = selected[0]
assert "HMMA.16816.F32.BF16" not in by_kind["finish"]
assert "STG.E" in by_kind["w1"]
selected = [line for line in by_kind["w1"].splitlines()
            if any(token in line for token in (
                "LDG.E", "HMMA.16816.F32.BF16", "STG.E", "S2R", "CTAID", ".L_x", "BRA", "GFADD"))]
outputs["w1-single-chain-sass-unit-v2.txt"].write_text(
    "Selected W1 v2 instructions. Authoritative complete SASS is sass-unit-v2.txt.\n"
    + "\n".join(selected) + "\n")

pattern = re.compile(
    r"HMMA\.16816\.F32\.BF16\s+(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;")
records = []
latest = {}
for line in by_kind["w1"].splitlines():
    match = pattern.search(line)
    if not match:
        continue
    destination, a, b, c = match.groups()
    produce_index = latest.get(c)
    sequence = len(records)
    records.append({"sequence": sequence, "destination": destination,
                    "a": a, "b": b, "c": c, "c_producer": produce_index,
                    "instruction": line.strip()})
    # SASS register renaming must not be mistaken for a new mathematical chain.
    latest[destination] = sequence
assert len(records) >= 4, len(records)
chains = []
for index in range(len(records)):
    if records[index]["c_producer"] is not None:
        continue
    chain = []
    for other in range(len(records) - 1, index, -1):
        if records[other]["c_producer"] == index:
            chain.append(other)
    chain.append(index)
    chains.append(chain)
assert len(chains) == 1, chains
assert len(chains[0]) == len(records), chains
assert "STG.E" in by_kind["w2"] and "STG.E" in by_kind["finish"]

usage = {}
for match in re.finditer(
        r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
        resources):
    symbol, registers, stack, shared, local = match.groups()
    kind = next((kind for kind, token in (
        ("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
        ("finish", "w1_finish"), ("combine", "combine_one")) if token in symbol), None)
    if kind:
        assert kind not in usage
        usage[kind] = {"symbol": symbol, "registers": int(registers),
                       "stack": int(stack), "shared": int(shared), "local": int(local)}
assert set(usage) == {"w1", "w2", "finish", "combine"}, usage
assert all(item["stack"] == 0 and item["local"] == 0 for item in usage.values())

analysis = {
    "kind": "r048_v2_compiled_w1_c_use_graph",
    "scope": "Static dependency/use evidence only, not latency, bandwidth, occupancy utilization, hardware counters or an official score.",
    "object": str(obj.relative_to(run)), "object_sha256": sha(obj),
    "sass_sha256": sha(outputs["sass-unit-v2.txt"]),
    "mma_opcode": "HMMA.16816.F32.BF16",
    "records": records,
    "chains": chains,
    "independent_chain_count": len(chains),
    "resource_usage": usage,
    "w1_partial_store_present": "STG.E" in by_kind["w1"],
    "finish_has_no_mma": "HMMA" not in by_kind["finish"],
    "runtime_grid_or_dram_proved_by_static_sass": False,
    "h20a_passed": None, "h20b_passed": None,
}
outputs["sass-analysis-unit-v2.json"].write_text(json.dumps(analysis, indent=2) + "\n")
result = {
    "status": "unit_passed_only_not_h20a_or_official_score",
    "test_count": 1, "seconds": seconds, "exit_code": 0, "skip": False,
    "unit_log_sha256": sha(run / "unit-v2.log"),
    "source_audit_version": 3,
    "sources": [{"path": str(path.relative_to(root)), "sha256": sha(path)}
                for path, key in source_pairs],
    "object": str(obj.relative_to(run)), "object_sha256": sha(obj), "object_bytes": obj.stat().st_size,
    "shared_object": str(so.relative_to(run)), "shared_object_sha256": sha(so), "shared_object_bytes": so.stat().st_size,
    "sass": outputs["sass-unit-v2.txt"].name,
    "sass_sha256": sha(outputs["sass-unit-v2.txt"]),
    "sass_analysis": outputs["sass-analysis-unit-v2.json"].name,
    "sass_analysis_sha256": sha(outputs["sass-analysis-unit-v2.json"]),
    "w1_independent_chains_in_compiled_body": 1,
    "resources": usage,
    "expected_uuid_asserted_in_unit": "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "sm_120_resource_dump": True,
    "engineering_tolerance_not_official": 0.002,
    "dynamic_routes_input_recompute_output_storage_and_half_k_partials_checked": True,
    "h20a_passed": None, "h20b_passed": None,
    "official_score": None, "candidate_created": False,
}
outputs["unit-v2-result.json"].write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in (
    "status", "test_count", "seconds", "exit_code", "skip", "object_sha256",
    "shared_object_sha256", "w1_independent_chains_in_compiled_body", "resources")}, indent=2))
