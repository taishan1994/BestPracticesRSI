"""Freeze the passing R047 unit sources and compiled-object evidence."""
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


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


audit = json.loads((run / "source-audit-v1.json").read_text())
pairs = [
    (tools / "t1_packed_mma_ilp2_probe.cu", "cuda_sha256",
     "t1_packed_mma_ilp2_probe-unit-v2.cu"),
    (tools / "t1_packed_mma_ilp2_probe.py", "driver_sha256",
     "t1_packed_mma_ilp2_probe-unit-v2.py"),
    (root / "tests/test_t1_mma_fragment_ilp2_probe.py", "unit_sha256",
     "test_t1_mma_fragment_ilp2_probe-unit-v2.py"),
]
source_hashes = {}
snapshots = []
for source, key, target_name in pairs:
    source_hash = sha(source)
    assert source_hash == audit[key]
    source_hashes[source.name] = source_hash
    target = run / target_name
    assert not target.exists(), target
    target.write_bytes(source.read_bytes())
    snapshots.append({"path": target_name, "sha256": sha(target)})

unit_launcher = json.loads((run / "unit-v2.log.launcher.json").read_text())
unit_log = (run / "unit-v2.log").read_text()
assert unit_launcher["exit_code"] == 0
assert re.search(r"\nRan 1 test in ([0-9.]+)s\n\nOK\n", unit_log)
assert "skipped=" not in unit_log
unit_seconds = float(re.search(r"Ran 1 test in ([0-9.]+)s", unit_log).group(1))

obj = build / "t1_packed_mma_ilp2_probe.cuda.o"
so = build / "t1_bf16_mma_fragment_ilp2_v1.so"
assert obj.is_file() and so.is_file()
outputs = [
    run / "resource-usage-unit-v2.txt",
    run / "sass-unit-v2.txt",
    run / "w1-dual-chain-sass-unit-v2.txt",
    run / "unit-v2-result.json",
]
for output in outputs:
    assert not output.exists(), output

cuobjdump = "/usr/local/cuda-13.2/bin/cuobjdump"
resources = subprocess.check_output(
    [cuobjdump, "--dump-resource-usage", str(obj)], text=True)
assert "REG" in resources
outputs[0].write_text(resources)

sass = subprocess.check_output([cuobjdump, "--dump-sass", str(obj)], text=True)
assert "HMMA.16816.F32.BF16" in sass
outputs[1].write_text(sass)
chunks = re.split(r"\s*Function\s+:\s+", sass)
functions = [part for part in chunks
             if "mma_kernelILb1EE" in part.splitlines()[0]]
assert len(functions) == 1
selected = [
    line for line in functions[0].splitlines()
    if any(token in line for token in
           ("LDG.E", "HMMA.16816.F32.BF16", ".L_x", "BRA", "GFADD"))
]
outputs[2].write_text(
    "Selected W1 instructions; complete disassembly is sass-unit-v2.txt.\n"
    + "\n".join(selected) + "\n"
)

result = {
    "status": "unit_passed_only_not_h19a_or_official_score",
    "test_count": 1,
    "seconds": unit_seconds,
    "exit_code": unit_launcher["exit_code"],
    "skip": False,
    "source_hashes": source_hashes,
    "source_snapshots": snapshots,
    "object": {
        "path": str(obj.relative_to(run)),
        "sha256": sha(obj),
        "bytes": obj.stat().st_size,
    },
    "shared_object": {
        "path": str(so.relative_to(run)),
        "sha256": sha(so),
        "bytes": so.stat().st_size,
    },
    "sass": {
        "contains_HMMA_16816_F32_BF16": True,
        "path": outputs[1].name,
        "sha256": sha(outputs[1]),
    },
    "scope": (
        "Engineering fragment/dynamic-route/fresh-computation checks with "
        "the project 0.002 test threshold, not official stress or a speed gate."
    ),
}
outputs[3].write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
