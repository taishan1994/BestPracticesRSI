"""Re-derive R052 static gates from frozen inputs and actual SASS; never perform a GPU launch."""
from pathlib import Path
import ast
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / "source-audit-v1.json").read_text())
for key in ("cuda", "driver", "unit"):
    target = root if key == "unit" else project
    canonical = target / audit["canonical"][key]
    frozen = run / audit["frozen"][key]
    assert sha(canonical) == sha(frozen) == audit["source_sha256"][key + "_sha256"], key
report = json.loads((run / "compile-resource-v1.json").read_text())
building = report["build"]
object_path = run / building["object"]
shared = run / building["shared_object"]
sass_path = run / building["sass"]
resource_path = run / building["resource"]
assert sha(object_path) == building["object_sha256"]
assert object_path.stat().st_size == building["object_bytes"]
assert sha(shared) == building["shared_object_sha256"]
assert shared.stat().st_size == building["shared_object_bytes"]
assert sha(sass_path) == building["sass_sha256"]
assert sha(resource_path) == building["resource_sha256"]
sass = sass_path.read_text()


def instructions(marker, text=sass):
    parts = re.split(r"\s*Function\s+:\s+", text)
    matches = [part for part in parts if marker in part.splitlines()[0]]
    assert len(matches) == 1, marker
    result = [line.strip() for line in matches[0].splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]
    assert result, marker
    return result


parent = run.parent / "r050-t1-mma-w1-compact-partial"
parent_sass = (parent / "sass-unit-v1.txt").read_text()
assert sha(parent / "evidence-manifest-v1.json") == audit["parent_r050_manifest_sha256"]
assert sha(run.parent / "r051-t1-mma-w1-launch-bound-ablation/cuda-source-v1.cu") == audit["parent_r051_cuda_sha256"]
instructions_actual = {name: instructions(marker) for name, marker in
                       (("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE"),
                        ("finish", "w1_finish"), ("combine", "combine_one"))}
instructions_parent = {name: instructions(marker, parent_sass) for name, marker in
                       (("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE"))}
w1_changed = instructions_actual["w1"] != instructions_parent["w1"]
w2_same = instructions_actual["w2"] == instructions_parent["w2"]
assert report["instruction_comparison"]["w1"]["instruction_texts_equal"] == (not w1_changed)
assert report["instruction_comparison"]["w2"]["instruction_texts_equal"] == w2_same
assert report["w1_loop_chain"]["mma_count_per_unrolled_body"] == 4
assert "STG.E" in "\n".join(instructions_actual["w1"])
assert "STG.E" in "\n".join(instructions_actual["w2"])
assert "STG.E" in "\n".join(instructions_actual["finish"])
assert "HMMA" not in "\n".join(instructions_actual["finish"])
assert "CS2R" in (run / building["w1_chain_extract"]).read_text()
assert "HMMA.16816.F32.BF16" in (run / building["w1_chain_extract"]).read_text()
assert "BRA" in (run / building["w1_chain_extract"]).read_text()
assert all(value["stack"] == value["local"] == 0 for value in report["cuobjdump_resource_usage"].values())
assert report["resources_api"]["w1"]["num_regs"] <= 42
assert report["resources_api"]["w1"]["theoretical_max_active_blocks_per_sm"] == 6
assert w1_changed and w2_same, "Verify that the actual address kernel changed and W2 was retained"
assert report["forward_calls"] == 0 and not report["unit_executed"]
assert report["formal_correctness_records"] == report["formal_timing_samples"] == 0
assert report["passed"] == all(report["gates"].values())
# GPU is not initialized by this verifier; any later unit/probe still needs
# separate numeric admission and does not inherit a correctness score here.
result = {"round": 52, "passed": report["passed"], "canonical_frozen_hashes_revalidated": True,
          "real_object_and_sass_hashes_revalidated": True,
          "w1_actual_address_instruction_body_changed": w1_changed,
          "w2_actual_instruction_body_unchanged": w2_same,
          "instruction_counts": {key: len(value) for key, value in instructions_actual.items()},
          "gates": report["gates"], "resources_api": report["resources_api"],
          "cuobjdump_resource_usage": report["cuobjdump_resource_usage"],
          "device_uuid": report["device_uuid"], "sm": report["device_sm"],
          "forward_calls": 0, "unit_executions": 0, "formal_correctness_records": 0,
          "formal_timing_samples": 0, "candidate_created": False, "official_peak_fraction": None,
          "smt120_or_arch_claim_from_disassembly": False,
          "hardware_counter_or_occupancy_utilization_claimed": False,
          "note": "Actual SASS comes from the real SM120 build; the key name above is deliberately not an architecture assertion. API theoretical blocks are not measured active occupancy."}
(run / "static-verification-v1.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
if not result["passed"]:
    raise SystemExit(1)
