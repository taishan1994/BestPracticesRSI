"""Locate the actual stack instructions behind the rejected R049 resource gate."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
report = json.loads((run / "compile-resource-v2.json").read_text())
log = json.loads((run / "compile-resource-v2.log.launcher.json").read_text())
assert report["passed"] is False and log["exit_code"] == 1
assert report["forward_calls"] == report["formal_correctness_records"] == report["formal_timing_samples"] == 0
assert sha(run / report["build"]["sass"]) == report["build"]["sass_sha256"]
assert not (run / "spill-analysis-v1.json").exists()
assert not (run / "spill-sass-v1.txt").exists()
sass = (run / report["build"]["sass"]).read_text()
parent_sass = (run.parent / "r048-t1-mma-w1-cross-cta-k-split/sass-unit-v4.txt").read_text()


def body(text):
    parts = re.split(r"\s*Function\s+:\s+", text)
    found = [part for part in parts if "mma_kernelILb1EEE" in part.splitlines()[0]]
    assert len(found) == 1
    return found[0]


actual = body(sass)
expected = body(parent_sass)
local_ops = [line.strip() for line in actual.splitlines() if re.search(r"\b(?:LDL|STL)(?:\.|\s)", line)]
parent_local_ops = [line.strip() for line in expected.splitlines() if re.search(r"\b(?:LDL|STL)(?:\.|\s)", line)]
assert local_ops and not parent_local_ops
loop_start = int(re.search(r"0x([0-9a-f]+)", report["w1_loop_chain"]["loop_backedge"]["instruction"]).group(1), 16)
loop_end = report["w1_loop_chain"]["loop_backedge"]["address"]
lines = actual.splitlines()
in_loop = []
for line in lines:
    match = re.match(r"\s*/\*([0-9a-f]+)\*/", line)
    if match and loop_start <= int(match.group(1), 16) <= loop_end:
        in_loop.append(line.strip())
(run / "spill-sass-v1.txt").write_text(
    "Local/stack instructions in rejected W1 object, followed by complete unrolled loop:\n"
    + "\n".join(local_ops + ["--- loop ---"] + in_loop) + "\n")
result = {
    "scope": "Static stack instruction localization for rejected W1 register-cap object",
    "object_sha256": report["build"]["object_sha256"],
    "stack_bytes": report["cuobjdump_resource_usage"]["w1"]["stack"],
    "cuda_api_local_size_bytes": report["resources_api"]["w1"]["local_bytes"],
    "stack_instructions": local_ops,
    "parent_stack_instructions": parent_local_ops,
    "stack_instructions_in_unrolled_loop": [line for line in in_loop if re.search(r"\b(?:LDL|STL)(?:\.|\s)", line)],
    "complete_loop": in_loop,
    "interpretation": "Compiler stack traffic is real in the compiled instructions, but no latency or DRAM attribution is claimed without counters.",
    "resource_gate_failed": True, "formal_unit_or_correctness_or_timing_executed": False,
    "official_peak_fraction": None,
}
(run / "spill-analysis-v1.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"stack_bytes": result["stack_bytes"], "api_local_bytes": result["cuda_api_local_size_bytes"],
                  "local_op_count": len(local_ops), "stack_instructions": local_ops,
                  "inside_loop_count": len(result["stack_instructions_in_unrolled_loop"]),
                  "parent_local_op_count": len(parent_local_ops),
                  "formal_unit_or_correctness_or_timing_executed": False}, indent=2))
