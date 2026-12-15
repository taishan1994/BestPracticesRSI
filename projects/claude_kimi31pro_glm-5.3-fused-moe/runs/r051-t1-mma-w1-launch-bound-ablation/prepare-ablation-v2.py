"""Create the R051 one-line launch-bound variant, test and immutable source audit."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import py_compile


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parent = run.parent / "r050-t1-mma-w1-compact-partial"
manifest = json.loads((parent / "evidence-manifest-v1.json").read_text())
assert sha(parent / "evidence-manifest-v1.json") == "c10455564924b3b915a1ed4de9590816a5a7e08175e6731b314953392825874e"
assert manifest["passed"] is False and manifest["speed_gate"]["H16_speed_passed"] is False
assert json.loads((parent / "dashboard-validation-v1.json").read_text())["record_id_in_artifact_after"]
for relative, item in manifest["files"].items():
    source = root / relative
    assert source.stat().st_size == item["bytes"] and sha(source) == item["sha256"], relative
out = {"cuda": tools / "t1_packed_mma_w1_ablation_probe.cu",
       "driver": tools / "t1_packed_mma_w1_ablation_probe.py",
       "unit": root / "tests/test_t1_mma_w1_ablation_probe.py"}
assert out["driver"].is_file()
for name in ("cuda-source-v1.cu", "driver-source-v1.py", "unit-source-v1.py", "source-audit-v1.json"):
    assert not (run / name).exists(), name
source = (tools / "t1_packed_mma_w1_compact_partial_probe.cu").read_text()
assert sha(tools / "t1_packed_mma_w1_compact_partial_probe.cu") == manifest["source"]["hashes"]["cuda_sha256"]
old = "__global__ void __launch_bounds__(THREADS, First ? 6 : 1)"
assert source.count(old) == 1
cuda = source.replace(old, "__global__ void __launch_bounds__(THREADS)")
cuda = cuda.replace("// R050: retain W1's six-CTA target; use compact but exactly equivalent partial indexing.",
                    "// R051: remove only the six-CTA target; retain compact partial indexing.")
assert cuda.count("__launch_bounds__") == 1 and "__launch_bounds__(THREADS)" in cuda
assert "First ? 6 : 1" not in cuda
unit = (root / "tests/test_t1_mma_w1_compact_partial_probe.py").read_text()
assert sha(root / "tests/test_t1_mma_w1_compact_partial_probe.py") == manifest["source"]["hashes"]["unit_sha256"]
replacements = {
    "R050 W1 compact partial indexing, dynamic routes and numeric regression, fragment mapping, dynamic routes and numeric regression.":
        "R051 no-cap W1 compact partial mapping, frozen cap6 comparison, routes and numeric regression.",
    "import t1_packed_mma_w1_compact_partial_probe as probe":
        "import t1_packed_mma_w1_ablation_probe as probe",
    'project / "runs/r050-t1-mma-w1-compact-partial/build-unit-v1"':
        'project / "runs/r051-t1-mma-w1-launch-bound-ablation/build-unit-v1"',
    "R050_TEST_BUILD_DIR": "R051_TEST_BUILD_DIR",
    '"mma8w1kcompact")': "probe.VARIANT)",
    'self.assertLessEqual(values[0], 42, "W1 register target must fit the measured six-CTA budget")':
        'self.assertLessEqual(values[0], 44, "No-cap W1 must remain within its 44-register parent budget")',
    'self.assertEqual(values[1], 6, "CUDA API theoretical W1 CTA/SM limit")':
        'self.assertLessEqual(values[1], 5, "No-cap W1 should not retain cap6 register pressure")',
    'expected_refreshed = reference()[0]':
        'capped = cap_ext.forward(x, ids, route_weights, *packed, cap_workspace)\n'
        '            self.assertTrue(torch.equal(actual, capped), "launch bound must not change output")\n'
        '            self.assertTrue(torch.equal(workspace, cap_workspace), "all partial/hidden/down data must agree")\n'
        '            expected_refreshed = reference()[0]',
}
for old, new in replacements.items():
    assert unit.count(old) == 1, old
    unit = unit.replace(old, new)
needle = 'ext = probe.extension(os.environ.get("R051_TEST_BUILD_DIR", default_build), probe.VARIANT)'
assert unit.count(needle) == 1
unit = unit.replace(needle, needle + '\n'
    '        parent_run = project / "runs/r050-t1-mma-w1-compact-partial"\n'
    '        cap_manifest = json.loads((parent_run / "evidence-manifest-v1.json").read_text())\n'
    '        cap_ext = capped_driver.extension(parent_run / "build-unit-v1", "mma8w1kcompact")\n'
    '        cap_values = cap_ext.resource_probe()\n'
    '        self.assertEqual(cap_values[:7], [40, 6, 0, 0, 256, 40, 6])\n'
    '        self.assertEqual(cap_values[7:], [0, 0, 256])\n'
    '        self.assertEqual(cap_manifest["speed_gate"]["H16_speed_passed"], False)')
unit = unit.replace("import os\n", "import hashlib\nimport json\nimport os\n")
unit = unit.replace("import t1_packed_mma_w1_ablation_probe as probe\n",
                    "import t1_packed_mma_w1_ablation_probe as probe\n"
                    "import t1_packed_mma_w1_compact_partial_probe as capped_driver\n")
unit = unit.replace("cap_ext = capped_driver.extension(parent_run / \"build-unit-v1\", \"mma8w1kcompact\")",
    "assert (parent_run / cap_manifest['build']['probe_object']).is_file()\n"
    "        assert hashlib.sha256((parent_run / cap_manifest['build']['probe_object']).read_bytes()).hexdigest() == cap_manifest['build']['probe_object_sha256']\n"
    "        cap_ext = capped_driver.extension(parent_run / \"build-unit-v1\", \"mma8w1kcompact\")")
needle = "workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)"
assert unit.count(needle) == 1
unit = unit.replace(needle, needle + "\n            cap_workspace = torch.empty_like(workspace)")
assert "cap_workspace" in unit and "capped_driver" in unit
py_compile.compile(str(out["driver"]), cfile=str(run / "driver-check-v2.pyc"), doraise=True)
assert sha(out["driver"]) and out["driver"].is_file()
for kind, contents in (("cuda", cuda), ("unit", unit)):
    if out[kind].exists():
        assert out[kind].read_text() == contents, f"Refusing to replace different {kind} source"
    else:
        out[kind].write_text(contents)
py_compile.compile(str(out["unit"]), cfile=str(run / "unit-check-v2.pyc"), doraise=True)
assert out["driver"].read_text().count('"--rounds", type=int, default=5') == 1
assert '"retained_samples"] = 300' in out["driver"].read_text()
for kind, source_path in (("cuda", out["cuda"]), ("driver", out["driver"]), ("unit", out["unit"])):
    (run / (kind + "-source-v1." + ("cu" if kind == "cuda" else "py"))).write_bytes(source_path.read_bytes())
audit = {
    "created_at": datetime.now(timezone.utc).isoformat(), "round": 51,
    "hypothesis": "H23: isolate only __launch_bounds__ W1/cap6 on identical compact partial calculation",
    "parent_r050_manifest_sha256": sha(parent / "evidence-manifest-v1.json"),
    "parent_r050_files_revalidated": len(manifest["files"]), "parent_changed_files": [],
    "canonical": {kind: str(path.relative_to(root)) for kind, path in out.items()},
    "frozen": {kind: kind + "-source-v1." + ("cu" if kind == "cuda" else "py") for kind in out},
    "source_sha256": {kind + "_sha256": sha(path) for kind, path in out.items()},
    "cuda_single_change": "__launch_bounds__(THREADS, First ? 6 : 1) -> __launch_bounds__(THREADS)",
    "address_layout_and_computation_unchanged": True,
    "w2_source_unchanged": True, "unit_compare_no_cap_and_frozen_cap6": True,
    "primary_18_numeric_records_excluding_nine_cap6_records": True,
    "main_pair_five_rounds_150_samples": True, "cap6_diagnostic_pair_five_rounds_150_samples": True,
    "timing_samples_total": 300, "clock_boundaries_and_joint_valid_rounds_retained": True,
    "simultaneous_thresholds": {"time_ratio_at_most": 0.90, "candidate_median_ms_at_most": 0.350},
    "candidate_created": False, "official_peak_fraction": None,
    "unit_or_formal_probe_executed": False, "reference_or_tolerance_changed": False,
    "knowledge_cards_used": [], "other_models_or_website_optimization_traces_used": False,
}
(run / "source-audit-v1.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
