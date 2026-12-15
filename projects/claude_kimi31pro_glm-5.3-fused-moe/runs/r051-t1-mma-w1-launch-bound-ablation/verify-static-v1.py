"""Verify all four kernel instruction bodies and the exact static rejection boundary for R051."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
root = run.parents[1].parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
static = json.loads((run / "compile-resource-v1.json").read_text())
parent = run.parent / "r050-t1-mma-w1-compact-partial"
parent_manifest = json.loads((parent / "evidence-manifest-v1.json").read_text())
audit = json.loads((run / "source-audit-v1.json").read_text())
assert static["passed"] is False and not static["gates"]["w1_theoretical_at_most_five_without_six_cta_target"]
assert static["forward_calls"] == 0 and not static["unit_executed"]
assert static["formal_correctness_records"] == static["formal_timing_samples"] == 0
assert not any(run.glob("probe-v*.json")) and not any(run.glob("unit-v*.log"))
assert not any(run.glob("unit-v*.log.launcher.json"))
assert not (run / "build-probe-v1").exists() and not (run / "build-c010-v1").exists()
for kind, key in (("cuda", "cuda_sha256"), ("driver", "driver_sha256"), ("unit", "unit_sha256")):
    assert sha(run / audit["frozen"][kind]) == sha(root / audit["canonical"][kind]) == audit["source_sha256"][key]
for relative, item in parent_manifest["files"].items():
    path = root / relative
    assert path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], relative
assert static["frozen_cap6_object_sha256"] == parent_manifest["build"]["probe_object_sha256"]
assert sha(parent / parent_manifest["build"]["probe_object"]) == static["frozen_cap6_object_sha256"]
cap_shared = parent / "build-probe-v1/t1_bf16_mma_w1_compact_v1.so"
assert sha(cap_shared) == parent_manifest["build"]["probe_shared_object_sha256"]
assert json.loads((run / "compile-resource-v7.log.launcher.json").read_text())["exit_code"] == 1
source = root / audit["canonical"]["cuda"]
assert '__launch_bounds__(THREADS)' in source.read_text() and 'First ? 6 : 1' not in source.read_text()


def instructions(sass, marker):
    parts = [part for part in re.split(r"\s*Function\s+:\s+", sass) if marker in part.splitlines()[0]]
    assert len(parts) == 1, marker
    body = parts[0]
    result = [line.strip() for line in body.splitlines() if re.match(r"^\s*/\*[0-9a-f]+\*/", line)]
    assert result, marker
    return result


current = (run / static["build"]["sass"]).read_text()
previous = (parent / "sass-unit-v1.txt").read_text()
all_instructions = {}
for kind, marker in (("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE"),
                     ("finish", "w1_finish"), ("combine", "combine_one")):
    now, before = instructions(current, marker), instructions(previous, marker)
    assert now == before, kind
    all_instructions[kind] = {"count": len(now), "all_instruction_texts_equal": True,
                              "instruction_text_sha256": hashlib.sha256("\n".join(now).encode()).hexdigest()}
for name, first in (("compile-resource-v1", "unit path precheck before any compilation"),
                    ("compile-resource-v2", "helper syntax correction before any compilation"),
                    ("compile-resource-v3", "unit path includes tests/; still before compilation"),
                    ("compile-resource-v4", "execution-path assertion before compilation"),
                    ("compile-resource-v5", "actual SM120 object compiled; stale .so dump filename failed"),
                    ("compile-resource-v6", "real dumps completed; analyzer report namespace failed"),
                    ("compile-resource-v7", "unchanged-byte resume; real theoretical-CTA gate failed")):
    launcher = json.loads((run / (name + ".log.launcher.json")).read_text())
    assert launcher["exit_code"] == 1 and launcher["log"] == str(run / (name + ".log")), name
    if name in ("compile-resource-v1", "compile-resource-v2", "compile-resource-v3", "compile-resource-v4"):
        assert "nvcc" not in (run / (name + ".log")).read_text(), name
result = {
    "round": 51, "status": "failed_preregistered_static_gate_no_formal_compute", "passed": False,
    "failed_gate": {"w1_theoretical_at_most_five_without_six_cta_target": False},
    "w1_no_cap_api": static["resources_api"]["w1"], "w1_cap6_api": [40, 6, 0, 0, 256],
    "all_stack_and_local_zero": True, "all_instruction_body_comparison": all_instructions,
    "only_instruction_bodies_not_whole_binary_or_sass_equal": True,
    "object": static["build"]["object"], "object_bytes": static["build"]["object_bytes"],
    "object_sha256": static["build"]["object_sha256"], "shared_object_sha256": static["build"]["shared_object_sha256"],
    "complete_sass_equal": static["build"]["complete_sass_match_parent"],
    "meaning": "The no-cap source compiled to exactly the same W1/W2/finish/combine instruction bodies and register/block limits as frozen R050 cap6. This blocks the planned launch-bound performance ablation; it does not establish a faster no-cap implementation.",
    "actual_unit_executions": 0, "formal_correctness_records": 0, "formal_timing_samples": 0,
    "forward_calls": 0, "no_probe_or_c010_rebuild_created": True,
    "candidate_created": False, "official_peak_fraction": None,
    "native54_completed": False, "memcheck_completed": False, "nine_audits_completed": False,
    "official_six_shape_completed": False,
    "parent_r050_files_revalidated": len(parent_manifest["files"]), "parent_r050_changed_files": [],
    "helper_attempts_and_compiler_boundary": {name: description for name, description in (
        ("v1-v4", "host template/path/namespace checks stopped before compilation; preserve raw logs and source"),
        ("v5", "generated actual SM120 object, no forward; cuobjdump pointed to old shared-object name"),
        ("v6", "dumped actual sass/resource, no forward; report namespace NameError"),
        ("v7", "all closed artifact bytes matched; final static API theoretical blocks=6 admission failed"))},
    "knowledge_uses": [], "other_models_or_website_optimization_traces_used": False,
}
assert sha(run / static["build"]["object"]) == static["build"]["object_sha256"]
assert sha(run / static["build"]["shared_object"]) == static["build"]["shared_object_sha256"]
assert not (run / "static-ablation-result-v1.json").exists()
(run / "static-ablation-result-v1.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
