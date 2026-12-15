"""Preserve the rejected loop-unaware guard and analyze the actual W1 loop-carried C-use."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v5.json").read_text())
launcher = json.loads((run / "unit-v4.log.launcher.json").read_text())
log = (run / "unit-v4.log").read_text()
assert launcher["exit_code"] == 0
assert launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
seconds = float(re.search(r"\nRan 1 test in ([0-9.]+)s\n\nOK\n", log).group(1))
assert "skipped=" not in log
assert audit["version"] == 5 and audit["cuda_revision"] == 3
for path, key in ((tools / "t1_packed_mma_w1_split_probe.cu", "cuda_sha256"),
                  (tools / "t1_packed_mma_w1_split_probe.py", "driver_sha256"),
                  (root / "tests/test_t1_mma_w1_split_probe.py", "unit_sha256")):
    assert sha(path) == audit[key], (path, key)
assert sha(tools / "t1_packed_mma_w1_split_probe.cu") == sha(run / audit["cuda_frozen"])
assert sha(run / "unit-attempt-v3.py") == audit["unit_sha256"]
assert json.loads((run / "unit-v3-result.json").read_text())["source_sha256"] == audit["unit_v3_faulty_cuda_sha256"]
for name in ("resource-usage-unit-v4.txt", "sass-unit-v4.txt", "w1-single-chain-sass-unit-v4.txt"):
    assert (run / name).is_file(), name
for name in ("sass-analysis-unit-v4.json", "unit-v4-result.json",
             "sass-analysis-guard-v1.json", "w1-loop-carried-chain-sass-unit-v4.txt"):
    assert not (run / name).exists(), name
obj = next((run / "build-unit-v4").glob("*.cuda.o"))
so = next((run / "build-unit-v4").glob("*.so"))
assert len(list((run / "build-unit-v4").glob("*.cuda.o"))) == 1
assert len(list((run / "build-unit-v4").glob("*.so"))) == 1
resources = (run / "resource-usage-unit-v4.txt").read_text()
sass = (run / "sass-unit-v4.txt").read_text()
assert "arch = sm_120" in resources and "arch = sm_120" in sass
parts = re.split(r"\s*Function\s+:\s+", sass)
by_kind = {}
for kind, token in (("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
                    ("finish", "w1_finish"), ("combine", "combine_one")):
    selected = [part for part in parts if token in part.splitlines()[0]]
    assert len(selected) == 1, (kind, len(selected))
    by_kind[kind] = selected[0]
assert "HMMA.16816.F32.BF16" in by_kind["w1"]
assert "HMMA.16816.F32.BF16" not in by_kind["finish"]
assert "STG.E" in by_kind["w1"] and "STG.E" in by_kind["w2"] and "STG.E" in by_kind["finish"]

pattern = re.compile(
    r"/\*([0-9a-f]+)\*/\s+HMMA\.16816\.F32\.BF16\s+(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;")
records = []
latest = {}
for line in by_kind["w1"].splitlines():
    match = pattern.search(line)
    if not match:
        continue
    address, destination, a, b, c = match.groups()
    producer = latest.get(c)
    index = len(records)
    records.append({"sequence": index, "address": int(address, 16),
                    "destination": destination, "a": a, "b": b, "c": c,
                    "straight_line_c_producer": producer, "instruction": line.strip()})
    latest[destination] = index
assert len(records) == 4, records
assert [item["straight_line_c_producer"] for item in records] == [None, 0, 1, 2]
loop_branches = []
for line in by_kind["w1"].splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    branch = re.search(r"(@!?P\d+\s+)?BRA\s+(0x[0-9a-f]+)\s*;", line)
    if address and branch:
        loop_branches.append({"address": int(address.group(1), 16),
                              "target": int(branch.group(2), 16), "instruction": line.strip()})
carried = [item for item in loop_branches if item["target"] <= records[0]["address"]]
assert len(carried) == 1, loop_branches
backedge = carried[0]
body = [int(match.group(1), 16)
        for line in by_kind["w1"].splitlines()
        if (match := re.search(r"/\*([0-9a-f]+)\*/", line))
        and backedge["target"] <= int(match.group(1), 16) <= backedge["address"]]
assert sorted(item["address"] for item in records) == [
    address for address in sorted(body)
    if f"/*{address:04x}*/" in by_kind["w1"] and "HMMA." in next(
        line for line in by_kind["w1"].splitlines() if f"/*{address:04x}*/" in line)]
assert len([item for item in loop_branches
            if backedge["target"] <= item["address"] <= backedge["address"]]) == 1
initializers = []
for line in by_kind["w1"].splitlines():
    address = re.search(r"/\*([0-9a-f]+)\*/", line)
    zero = re.search(r"CS2R\s+(R\d+),\s+SRZ\s*;", line)
    if address and zero and int(address.group(1), 16) < backedge["target"]:
        initializers.append({"address": int(address.group(1), 16),
                             "destination_pair_base": zero.group(1), "instruction": line.strip()})
entry_matches = [item for item in initializers
                 if item["destination_pair_base"] == records[0]["c"]]
assert len(entry_matches) == 1, initializers
entry = entry_matches[0]
assert latest[records[0]["c"]] == records[-1]["sequence"]
assert records[-1]["c"] == records[-2]["destination"]
assert records[-1]["destination"] == records[0]["c"]
for index in range(1, len(records)):
    assert records[index]["c"] == records[index - 1]["destination"]
assert not any(item["address"] < backedge["target"] or item["address"] > backedge["address"]
               for item in records)
# One C-register pair is held across the backedge into the next iteration.
loop_chain = {
    "straight_line_hmma_chain": [0, 1, 2, 3],
    "entry_zero_initializer": entry,
    "loop_backedge": backedge,
    "loop_carried_c_producer": 3,
    "loop_carried_c_consumer": 0,
    "loop_carried_register_pair_base": records[0]["c"],
    "cross_iteration_chain": [3, 0, 1, 2],
    "all_four_unrolled_hmma_instructions_covered": True,
}
extract = [line for line in by_kind["w1"].splitlines()
           if any(token in line for token in (
               "CS2R R20, SRZ", "HMMA.16816.F32.BF16", "BRA", "STG.E", "CTAID.Y"))]
(run / "w1-loop-carried-chain-sass-unit-v4.txt").write_text(
    "Full authoritative SASS: sass-unit-v4.txt. Backedge links the final R20 destination to the next iteration's first C use.\n"
    + "\n".join(extract) + "\n")
usage = {}
for match in re.finditer(
        r"Function\s+(\S+):\s*\n\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", resources):
    symbol, registers, stack, shared, local = match.groups()
    kind = next((kind for kind, token in (("w1", "mma_kernelILb1EE"), ("w2", "mma_kernelILb0EE"),
                                           ("finish", "w1_finish"), ("combine", "combine_one")) if token in symbol), None)
    if kind:
        assert kind not in usage
        usage[kind] = {"symbol": symbol, "registers": int(registers), "stack": int(stack),
                       "shared": int(shared), "local": int(local)}
assert set(usage) == {"w1", "w2", "finish", "combine"}, usage
assert all(item["stack"] == 0 and item["local"] == 0 for item in usage.values())
assert usage["w1"]["registers"] == 44 and usage["w2"]["registers"] == 40
assert usage["finish"]["registers"] == 38 and usage["combine"]["registers"] == 37
previous_guard = {
    "analysis_script": "freeze-unit-v4.py", "exit_code": 1,
    "failure": "AssertionError at len(chains[0]) == len(records), observed chains=[[1, 0]]",
    "boundary": "Unit passed. The straight-line guard missed the loop-carried final R20 write into the next iteration's first HMMA C operand; no formal probe or timing had run.",
    "source_audit_version": 5, "object_sha256": sha(obj), "sass_sha256": sha(run / "sass-unit-v4.txt"),
    "h20a": None, "h20b": None, "official_timing_samples": 0,
}
(run / "sass-analysis-guard-v1.json").write_text(json.dumps(previous_guard, indent=2) + "\n")
analysis = {
    "analysis_version": 2, "kind": "r048_v3_compiled_w1_loop_carried_c_use_graph",
    "scope": "Static instruction and loop-carried use evidence only, not latency, bandwidth-occupancy-counter, runtime grid or a K-coalesced score.",
    "source": "analyze-unit-v4-sass-v2.py", "source_sha256": sha(Path(__file__)),
    "supersedes_failed_guard": "sass-analysis-guard-v1.json",
    "object": str(obj.relative_to(run)), "object_sha256": sha(obj),
    "sass": "sass-unit-v4.txt", "sass_sha256": sha(run / "sass-unit-v4.txt"),
    "resource_usage": usage,
    "mma_opcode": "HMMA.16816.F32.BF16", "records": records,
    "loop_chain": loop_chain, "independent_chain_count": 1,
    "w1_partial_store_present": True, "finish_has_no_mma": True,
    "runtime_grid_or_dram_proved_by_static_sass": False,
    "h20a_passed": None, "h20b_passed": None,
}
analysis_path = run / "sass-analysis-unit-v4.json"
analysis_path.write_text(json.dumps(analysis, indent=2) + "\n")
result = {
    "status": "unit_passed_only_not_h20a_or_official_score", "test_count": 1,
    "seconds": seconds, "exit_code": 0, "skip": False, "unit_log_sha256": sha(run / "unit-v4.log"),
    "source_audit_version": 5,
    "sources": [{"path": str((run / audit[name]).relative_to(root)), "sha256": sha(run / audit[name])}
                for name in ("cuda_frozen", "driver_frozen", "unit_frozen")],
    "object": str(obj.relative_to(run)), "object_sha256": sha(obj), "object_bytes": obj.stat().st_size,
    "shared_object": str(so.relative_to(run)), "shared_object_sha256": sha(so), "shared_object_bytes": so.stat().st_size,
    "sass": "sass-unit-v4.txt", "sass_sha256": analysis["sass_sha256"],
    "sass_analysis": analysis_path.name, "sass_analysis_sha256": sha(analysis_path),
    "sass_analysis_version": 2,
    "w1_independent_chains_in_compiled_body": 1,
    "loop_carried_chain_required": True,
    "resources": usage,
    "expected_uuid_asserted_in_unit": "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36",
    "sm_120_resource_dump": True, "engineering_tolerance_not_official": 0.002,
    "dynamic_routes_input_recompute_output_storage_and_half_k_partials_checked": True,
    "prior_cuda_address_and_partial_reference_failures_preserved": True,
    "h20a_passed": None, "h20b_passed": None,
    "official_score": None, "candidate_created": False,
}
(run / "unit-v4-result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"status": result["status"], "unit_seconds": seconds, "object_sha256": result["object_sha256"],
                  "shared_object_sha256": result["shared_object_sha256"], "independent_chain_count": 1,
                  "loop_carried_edge": "last HMMA R20 destination -> next iteration first C operand via BRA 0x2d0",
                  "resources": usage, "h20a": None, "h20b": None, "official_timing_samples": 0}, indent=2))
