"""Create the isolated R049 source and inherited correctness/protocol from frozen R048."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
parent = run.parent / "r048-t1-mma-w1-cross-cta-k-split"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parent_audit = json.loads((parent / "source-audit-v5.json").read_text())
assert sha(parent / parent_audit["cuda_frozen"]) == parent_audit["cuda_sha256"]
assert sha(parent / parent_audit["driver_frozen"]) == parent_audit["driver_sha256"]
assert sha(parent / parent_audit["unit_frozen"]) == parent_audit["unit_sha256"]
assert sha(tools / "t1_packed_mma_w1_split_probe.cu") == parent_audit["cuda_sha256"]
outputs = {
    "cuda-source-v1.cu": None,
    "driver-source-v1.py": None,
    "unit-source-v1.py": None,
    "source-audit-v1.json": None,
    "build-unit-v1": None,
    "resource-probe-v1.json": None,
    "unit-v1.log": None,
    "probe-v1.json": None,
    "inspect-build-v1.py": None,
}
for name in outputs:
    assert not (run / name).exists(), f"refuse to overwrite {name}"
for path in (tools / "t1_packed_mma_w1_register_cap_probe.cu",
             tools / "t1_packed_mma_w1_register_cap_probe.py",
             root / "tests/test_t1_mma_w1_register_cap_probe.py"):
    assert not path.exists(), f"refuse to overwrite canonical {path}"

cuda = (parent / parent_audit["cuda_frozen"]).read_text()
cuda = cuda.replace(
    "// R048 diagnostic: two W1 CTAs split K; ordered FP32 finish; W2/combine math retained.",
    "// R049: only the W1 compile-time theoretical residency target changes to six.\n"
    "// Two W1 CTAs split K; ordered FP32 finish; W2/combine math retained.", 1)
old = "__global__ void __launch_bounds__(THREADS)\nmma_kernel"
new = "__global__ void __launch_bounds__(THREADS, First ? 6 : 1)\nmma_kernel"
assert cuda.count(old) == 1
cuda = cuda.replace(old, new)
needle = "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
probe_function = '''
std::vector<int64_t> mma_resource_probe() {
  cudaFuncAttributes w1{}, w2{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(
      &w1, reinterpret_cast<const void*>(&mma_kernel<true>)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(
      &w2, reinterpret_cast<const void*>(&mma_kernel<false>)));
  int w1_blocks = 0, w2_blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &w1_blocks, reinterpret_cast<const void*>(mma_kernel<true>), THREADS, 0));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &w2_blocks, reinterpret_cast<const void*>(mma_kernel<false>), THREADS, 0));
  return {w1.numRegs, w1_blocks, static_cast<int64_t>(w1.localSizeBytes),
          static_cast<int64_t>(w1.sharedSizeBytes), w1.maxThreadsPerBlock,
          w2.numRegs, w2_blocks, static_cast<int64_t>(w2.localSizeBytes),
          static_cast<int64_t>(w2.sharedSizeBytes), w2.maxThreadsPerBlock};
}

'''
assert cuda.count(needle) == 1
cuda = cuda.replace(needle, "\n" + probe_function + needle.lstrip("\n"))
cuda = cuda.replace('m.def("workspace_bytes", &workspace_bytes);',
                    'm.def("workspace_bytes", &workspace_bytes);\n'
                    '  m.def("resource_probe", &mma_resource_probe, "Theoretical launch-resource limits only");')
cuda = cuda.replace(
    '"R048 T=1 BF16 MMA, W1 two CTA K halves plus fixed-order FP32 finish"',
    '"R049 T=1 BF16 MMA, W1 six-CTA compile target, two K halves and fixed-order FP32 finish"')
assert "__launch_bounds__(THREADS, First ? 6 : 1)" in cuda

python = (parent / parent_audit["driver_frozen"]).read_text()
python = python.replace("R048 W1 two-CTA split-K", "R049 W1 six-CTA compile target and two-CTA split-K", 1)
python = python.replace('"mma8w1ksplit2": ("t1_packed_mma_w1_split_probe.cu", "t1_bf16_mma_w1_split_v1",',
                        '"mma8w1kcap6": ("t1_packed_mma_w1_register_cap_probe.cu", "t1_bf16_mma_w1_cap6_v1",')
python = python.replace('"w1_cross_cta_k_splits": 2,',
                        '"w1_cross_cta_k_splits": 2,\n'
                        '                  "w1_min_blocks_per_sm_compile_target": 6,\n'
                        '                  "w2_min_blocks_per_sm_compile_target": 1,')
python = python.replace('"mma8w1ksplit2"', '"mma8w1kcap6"')
python = python.replace('default="mma8w1ksplit2"', 'default="mma8w1kcap6"')
python = python.replace('if args.variant == "mma8w1kcap6"',
                        'if args.variant == "mma8w1kcap6"')
python = python.replace('"t1_bf16_mma_w1_cross_cta_split_probe" if args.variant == "mma8w1kcap6"',
                        '"t1_bf16_mma_w1_register_cap_probe" if args.variant == "mma8w1kcap6"')
assert "mma8w1ksplit2" not in python
assert 'default="mma8w1kcap6"' in python

unit = (parent / parent_audit["unit_frozen"]).read_text()
unit = unit.replace("R048 W1 cross-CTA K partials", "R049 W1 six-CTA resource target and cross-CTA K partials", 1)
unit = unit.replace("import t1_packed_mma_w1_split_probe as probe",
                    "import t1_packed_mma_w1_register_cap_probe as probe")
unit = unit.replace('runs/r048-t1-mma-w1-cross-cta-k-split/build-unit-v1',
                    'runs/r049-t1-mma-w1-resource-cap/build-unit-v1')
unit = unit.replace('os.environ.get("R048_TEST_BUILD_DIR", default_build), "mma8w1ksplit2"',
                    'os.environ.get("R049_TEST_BUILD_DIR", default_build), "mma8w1kcap6"')
unit = unit.replace('workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)',
                    '''values = ext.resource_probe()
            self.assertEqual(len(values), 10)
            self.assertLessEqual(values[0], 42, "W1 register target must fit the measured six-CTA budget")
            self.assertEqual(values[1], 6, "CUDA API theoretical W1 CTA/SM limit")
            self.assertEqual(values[2:4], [0, 0], "W1 local/static shared bytes")
            self.assertEqual(values[4], 256)
            self.assertEqual(values[7:9], [0, 0], "W2 local/static shared bytes")
            self.assertEqual(values[9], 256)
            workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)''', 1)
assert "R048_TEST_BUILD_DIR" not in unit
for text, filename in ((cuda, "t1_packed_mma_w1_register_cap_probe.cu"),
                       (python, "t1_packed_mma_w1_register_cap_probe.py"),
                       (unit, "test_t1_mma_w1_register_cap_probe.py")):
    compile_target = str(tools / filename) if not filename.startswith("test_") else str(root / "tests" / filename)
    if filename.endswith(".py"):
        compile(text, compile_target, "exec")

canonical_cuda = tools / "t1_packed_mma_w1_register_cap_probe.cu"
canonical_driver = tools / "t1_packed_mma_w1_register_cap_probe.py"
canonical_unit = root / "tests/test_t1_mma_w1_register_cap_probe.py"
canonical_cuda.write_text(cuda)
canonical_driver.write_text(python)
canonical_unit.write_text(unit)
for source, frozen in ((canonical_cuda, "cuda-source-v1.cu"),
                       (canonical_driver, "driver-source-v1.py"),
                       (canonical_unit, "unit-source-v1.py")):
    (run / frozen).write_bytes(source.read_bytes())

# Remove only the launch-bound attribute and host-only query to prove the computational prefix is inherited.
restored = cuda.replace(new, old, 1)
restored = restored.replace(probe_function, "", 1)
restored = restored.replace('  m.def("resource_probe", &mma_resource_probe, "Theoretical launch-resource limits only");\n', "")
for line in ("// R049: only the W1 compile-time theoretical residency target changes to six.\n",
             '"R049 T=1 BF16 MMA, W1 six-CTA compile target, two K halves and fixed-order FP32 finish"'):
    if line.startswith("//"):
        restored = restored.replace(line, "")
parent_cuda = (parent / parent_audit["cuda_frozen"]).read_text()
normalized_parent = parent_cuda.replace(
    "// R048 diagnostic: two W1 CTAs split K; ordered FP32 finish; W2/combine math retained.\n", "", 1)
normalized_candidate = restored.replace(
    "// Two W1 CTAs split K; ordered FP32 finish; W2/combine math retained.\n", "", 1)
normalized_candidate = normalized_candidate.replace(
    '"R049 T=1 BF16 MMA, W1 six-CTA compile target, two K halves and fixed-order FP32 finish"',
    '"R048 T=1 BF16 MMA, W1 two CTA K halves plus fixed-order FP32 finish"')
assert normalized_candidate == normalized_parent
parent_body = parent_cuda.split("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {", 1)[0]
audit = {
    "round": 49,
    "hypothesis": "H21b W1-only compile resource target",
    "parent": "r048-t1-mma-w1-cross-cta-k-split",
    "parent_audit": "source-audit-v5.json",
    "parent_audit_sha256": sha(parent / "source-audit-v5.json"),
    "parent_cuda_sha256": parent_audit["cuda_sha256"],
    "cuda_sha256": sha(canonical_cuda),
    "driver_sha256": sha(canonical_driver),
    "unit_sha256": sha(canonical_unit),
    "canonical": {
        "cuda": str(canonical_cuda.relative_to(root)),
        "driver": str(canonical_driver.relative_to(root)),
        "unit": str(canonical_unit.relative_to(root)),
    },
    "cuda_frozen": "cuda-source-v1.cu",
    "driver_frozen": "driver-source-v1.py",
    "unit_frozen": "unit-source-v1.py",
    "unchanged_computational_source_without_launch_bound_hash_matches_parent": True,
    "parent_pre_binding_prefix_sha256": hashlib.sha256(parent_body.encode()).hexdigest(),
    "launch_bounds": "THREADS=256, First ? 6 : 1",
    "host_resource_binding_only_addition": True,
    "w1_register_upper_budget_from_measured_capacity": 42,
    "w1_required_theoretical_blocks_per_sm": 6,
    "required_stack_and_local_bytes": 0,
    "k_routes_gemm_shared_expert_reduced": False,
    "workspace_bytes": 405504,
    "reference_or_tolerance_changed": False,
    "timing_protocol_changed": False,
    "unit_or_formal_probe_executed": False,
    "candidate_created": False,
    "official_peak_fraction": None,
}
(run / "source-audit-v1.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps({"created": audit["canonical"], "cuda_sha256": audit["cuda_sha256"],
                  "driver_sha256": audit["driver_sha256"], "unit_sha256": audit["unit_sha256"],
                  "source_change": "W1 only launch bounds; all other computational source text equals frozen R048",
                  "compiled_or_executed": False}, indent=2))
