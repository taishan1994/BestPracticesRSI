"""Verify and freeze the actual R047 main-probe build and gate outcomes."""
from pathlib import Path
import hashlib
import json
import math
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
probe = json.loads((run / "probe-v1.json").read_text())
audit = json.loads((run / "source-audit-v1.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


records = probe["correctness_records"]
timing = probe["timing"]
assert len(records) == 18
assert all(record["passed"] and record["finite"]
           for record in records)
assert len({(record["implementation"], record["seed"], record["case"])
            for record in records}) == 18
assert timing["valid_rounds"] == 4
assert len(probe["rounds"]) == 5
assert timing["gemv_over_baseline_time_ratio"] <= 0.90
assert timing["gemv_median_ms"] > 0.35
assert probe["passed"] is False and probe["status"] == "completed"
assert all(item["valid"] == (item["before"] == item["after"])
           for item in probe["rounds"])
assert probe["rounds"][1]["before"] == [2362, 12481]
assert probe["rounds"][1]["after"] == [2392, 12481]
samples = [value for item in probe["rounds"]
           for measurement in item["measurements"].values()
           for value in measurement["samples"]]
assert len(samples) == 150 and all(math.isfinite(value) and value > 0
                                   for value in samples)
assert sha(project / "benchmarks/tools/t1_packed_mma_ilp2_probe.cu") == audit["cuda_sha256"] == probe["cuda_sha256"]
assert sha(project / "benchmarks/tools/t1_packed_mma_ilp2_probe.py") == audit["driver_sha256"] == probe["source_sha256"]
assert sha(root / "tests/test_t1_mma_fragment_ilp2_probe.py") == audit["unit_sha256"]
assert sha(project / "benchmarks/tools/t1_packed_mma_probe.cu") == "28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311"
assert sha(project / "benchmarks/tools/t1_packed_gemv_probe.py") == "99df30d3575345c3eb71aafa26d0fe6cf8172332f6bebd0fb93cc39c647bc994"

resources_path = run / "resource-usage-probe-v1.txt"
resources = resources_path.read_text()
function_marker = next(line for line in resources.splitlines()
                       if "Function " in line and "mma_kernelILb1EE" in line)
start = resources.index(function_marker)
end = resources.find("\n Function ", start + 1)
resource_block = resources[start:end if end >= 0 else None]
registers = int(re.search(r"REG:([0-9]+)", resource_block).group(1))
assert registers == 42
assert "STACK:0 SHARED:0 LOCAL:0" in resource_block
assert (run / "sass-probe-v1.txt").read_bytes() == (run / "sass-unit-v2.txt").read_bytes()

obj = run / "build-probe-v1/t1_packed_mma_ilp2_probe.cuda.o"
so = run / "build-probe-v1/t1_bf16_mma_fragment_ilp2_v1.so"
result = {
    "kind": "r047_main_build_verification",
    "source_hashes": {
        "cuda": audit["cuda_sha256"],
        "driver": audit["driver_sha256"],
        "unit": audit["unit_sha256"],
    },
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
    "main_sass_sha256": sha(run / "sass-probe-v1.txt"),
    "main_sass_identical_to_unit": True,
    "main_w1_registers": registers,
    "main_w1_stack": 0,
    "main_w1_local": 0,
    "r046_parent_sources_unchanged": True,
    "formal_numeric_record_count": len(records),
    "formal_timing_sample_count": len(samples),
    "valid_pair_count": timing["valid_rounds"],
    "raw_probe_sha256": sha(run / "probe-v1.json"),
    "raw_probe_log_sha256": sha(run / "probe-v1.log"),
    "raw_probe_launcher_sha256": sha(run / "probe-v1.log.launcher.json"),
    "official_score_claimed": False,
    "candidate_creation_allowed": False,
}
output = run / "probe-build-result-v1.json"
assert not output.exists(), output
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
