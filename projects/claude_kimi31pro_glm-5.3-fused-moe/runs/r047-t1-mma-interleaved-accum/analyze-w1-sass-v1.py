"""Parse the compiled W1 loop's accumulator-use graph from the frozen SASS."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
sass_path = run / "sass-unit-v2.txt"
sass = sass_path.read_text()
functions = [
    part for part in re.split(r"\s*Function\s+:\s+", sass)
    if "mma_kernelILb1EE" in part.splitlines()[0]
]
assert len(functions) == 1
loop = functions[0].split("BRA.U !UP0")[0]
records = []
pattern = r"HMMA\.16816\.F32\.BF16\s+(R\d+),\s+(R\d+),\s+(R\d+),\s+(R\d+)\s*;"
for match in re.finditer(pattern, loop):
    records.append({
        "sequence": len(records),
        "destination": match.group(1),
        "a": match.group(2),
        "b": match.group(3),
        "c": match.group(4),
        "instruction": match.group(0),
    })
assert len(records) == 8, records
for record in records:
    predecessors = [
        earlier["sequence"] for earlier in records[:record["sequence"]]
        if earlier["destination"] == record["c"]
    ]
    # Architectural registers are renamed; the last prior destination is the
    # producer visible to this C operand, not an earlier use of the same name.
    record["c_producer"] = predecessors[-1] if predecessors else None


def lineage(sequence):
    seen = []
    current = sequence
    while current is not None:
        seen.append(current)
        current = records[current]["c_producer"]
    return seen


chains = [lineage(index) for index in (6, 7)]
assert chains[0] == [6, 4, 2, 0], chains
assert chains[1] == [7, 5, 3, 1], chains
assert not (set(chains[0]) & set(chains[1]))
resources = (run / "resource-usage-unit-v2.txt").read_text()
resource_row = next(line for line in resources.splitlines()
                    if "Function " in line and "mma_kernelILb1EE" in line)
registers = int(re.search(r"REG:(\d+)", resources[resources.index(resource_row):]).group(1))
old_resources = (run.parent / "r046-t1-bf16-mma" / "resource-usage-unit-v3.txt")
assert old_resources.is_file()
old_text = old_resources.read_text()
old_row = next(line for line in old_text.splitlines()
               if "Function " in line and "mma_kernelILb1EE" in line)
old_registers = int(re.search(r"REG:(\d+)", old_text[old_text.index(old_row):]).group(1))
result = {
    "kind": "r047_compiled_w1_accumulator_use_graph",
    "object": "build-unit-v2/t1_packed_mma_ilp2_probe.cuda.o",
    "sass_path": sass_path.name,
    "sass_sha256": hashlib.sha256(sass_path.read_bytes()).hexdigest(),
    "mma_opcode": "HMMA.16816.F32.BF16",
    "records": records,
    "chains": chains,
    "independent_chain_count": len(chains),
    "w1_registers_r047_unit": registers,
    "w1_registers_r046_unit": old_registers,
    "stack_r047_unit": 0,
    "local_r047_unit": 0,
    "claim_scope": (
        "Static compiled-instruction dependency evidence for the unit build; "
        "not an official build, profiler counter, latency measurement or score."
    ),
}
output = run / "sass-analysis-unit-v2.json"
assert not output.exists(), output
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
