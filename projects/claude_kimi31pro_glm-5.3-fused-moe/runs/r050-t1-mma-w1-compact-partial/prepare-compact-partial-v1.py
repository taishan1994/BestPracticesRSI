"""Prepare R050 by changing only R049's W1 partial address algebra; derive an independent static inspector."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
tools = project / "benchmarks/tools"
r048 = run.parent / "r048-t1-mma-w1-cross-cta-k-split"
r049 = run.parent / "r049-t1-mma-w1-resource-cap"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
r049_audit = json.loads((r049 / "source-audit-v1.json").read_text())
r049_manifest = json.loads((r049 / "evidence-manifest-v1.json").read_text())
assert r049_manifest["passed"] is False
assert sha(r049 / "evidence-manifest-v1.json") == "f8468eeadaac4aab3f9f50dd1a53ddf57989181c889e3614d446492a4fbb8085"
assert sha(r049 / "cuda-source-v1.cu") == r049_audit["cuda_sha256"]
assert sha(r049 / "driver-source-v1.py") == r049_audit["driver_sha256"]
assert sha(r049 / "unit-source-v1.py") == r049_audit["unit_sha256"]
for name in ("source-audit-v1.json", "inspect-build-v1.py", "compile-resource-v1.json", "compile-resource-v1.log",
             "build-unit-v1", "unit-v1.log", "probe-v1.json"):
    assert not (run / name).exists(), name

cuda = (r049 / "cuda-source-v1.cu").read_text()
old = '''      const int64_t offset = (static_cast<int64_t>(blockIdx.y) * (TOP_K + 1) + route) * HIDDEN
                             + local_m + 2 * lane;
'''
new = '''      // global_m already equals route * HIDDEN + local_m in this fixed grid.
      // The byte-identical half-K destination no longer keeps route alive here.
      const int offset = blockIdx.y * (TOP_K + 1) * HIDDEN + global_m + 2 * lane;
'''
assert cuda.count(old) == 1
cuda = cuda.replace(old, new)
assert cuda.count("__launch_bounds__(THREADS, First ? 6 : 1)") == 1
assert cuda.count("*reinterpret_cast<float2*>(partial + offset) = part;") == 1
cuda = cuda.replace(
    "// R049: only the W1 compile-time theoretical residency target changes to six.",
    "// R050: retain W1's six-CTA target; use compact but exactly equivalent partial indexing.", 1)
cuda = cuda.replace(
    '"R049 T=1 BF16 MMA, W1 six-CTA compile target, two K halves and fixed-order FP32 finish"',
    '"R050 T=1 BF16 MMA, W1 compact partial indexing, two K halves and fixed-order FP32 finish"')

python = (r049 / "driver-source-v1.py").read_text()
replacements = {
    'R049 W1 six-CTA compile target and two-CTA split-K': 'R050 W1 compact partial address and two-CTA split-K',
    '"mma8w1kcap6"': '"mma8w1kcompact"',
    'default="mma8w1kcap6"': 'default="mma8w1kcompact"',
    "t1_packed_mma_w1_register_cap_probe.cu": "t1_packed_mma_w1_compact_partial_probe.cu",
    "t1_bf16_mma_w1_cap6_v1": "t1_bf16_mma_w1_compact_v1",
    '"t1_bf16_mma_w1_register_cap_probe"': '"t1_bf16_mma_w1_compact_partial_probe"',
    '"w1_min_blocks_per_sm_compile_target": 6,': '"w1_min_blocks_per_sm_compile_target": 6,\n'
    '                  "w1_partial_offset": "blockIdx.y * 9 * 4096 + global_m + 2 * lane",',
}
for before, after in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
    assert before in python, before
    python = python.replace(before, after)
assert "mma8w1kcap6" not in python and "mma8w1kcompact" in python

unit = (r049 / "unit-source-v1.py").read_text()
unit = unit.replace("R049 W1 six-CTA resource target and cross-CTA K partials",
                    "R050 W1 compact partial indexing, dynamic routes and numeric regression", 1)
unit = unit.replace("import t1_packed_mma_w1_register_cap_probe as probe",
                    "import t1_packed_mma_w1_compact_partial_probe as probe")
unit = unit.replace("runs/r049-t1-mma-w1-resource-cap/build-unit-v1",
                    "runs/r050-t1-mma-w1-compact-partial/build-unit-v1")
unit = unit.replace('os.environ.get("R049_TEST_BUILD_DIR", default_build), "mma8w1kcap6"',
                    'os.environ.get("R050_TEST_BUILD_DIR", default_build), "mma8w1kcompact"')
assert "r049-t1-mma-w1-resource-cap" not in unit
paths = {
    "cuda": tools / "t1_packed_mma_w1_compact_partial_probe.cu",
    "driver": tools / "t1_packed_mma_w1_compact_partial_probe.py",
    "unit": root / "tests/test_t1_mma_w1_compact_partial_probe.py",
}
for kind, path in paths.items():
    text = {"cuda": cuda, "driver": python, "unit": unit}[kind]
    if kind != "cuda":
        compile(text, str(path), "exec")
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.write_text(text)
run_frozen = {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}
for kind, frozen in run_frozen.items():
    if (run / frozen).exists():
        assert (run / frozen).read_bytes() == paths[kind].read_bytes(), frozen
    else:
        (run / frozen).write_bytes(paths[kind].read_bytes())
# Verify the precise source transformation and full inherited W2 code independently of the copied comments.
base = (r049 / "cuda-source-v1.cu").read_text()
assert cuda == base.replace(old, new).replace(
    "// R049: only the W1 compile-time theoretical residency target changes to six.",
    "// R050: retain W1's six-CTA target; use compact but exactly equivalent partial indexing.", 1).replace(
    '"R049 T=1 BF16 MMA, W1 six-CTA compile target, two K halves and fixed-order FP32 finish"',
    '"R050 T=1 BF16 MMA, W1 compact partial indexing, two K halves and fixed-order FP32 finish"')
w1_w2_boundary = '  } else {\n      BF16 result[2]'
w2_end = "  }\n}\n\n__global__ void w1_finish"
assert cuda.split(w1_w2_boundary, 1)[1].split(w2_end, 1)[0] == base.split(w1_w2_boundary, 1)[1].split(w2_end, 1)[0]
base_r048 = r048 / "cuda-source-v3.cu"
assert sha(base_r048) == "823d117555f7d0b041426ffdfa957f8bb029538f66d86a3564322061eef2a67e"
audit = {
    "round": 50, "hypothesis": "H22 compact W1 partial indexing after rejected H21b",
    "parent_r049_cuda_sha256": r049_audit["cuda_sha256"],
    "parent_r049_manifest_sha256": sha(r049 / "evidence-manifest-v1.json"),
    "parent_r049_h20a_or_h20b_passed": None,
    "numeric_parent_r048_cuda_sha256": sha(base_r048),
    "canonical": {kind: str(path.relative_to(root)) for kind, path in paths.items()},
    "cuda_sha256": sha(paths["cuda"]), "driver_sha256": sha(paths["driver"]),
    "unit_sha256": sha(paths["unit"]),
    "cuda_frozen": "cuda-source-v1.cu", "driver_frozen": "driver-source-v1.py", "unit_frozen": "unit-source-v1.py",
    "old_partial_address": old, "new_partial_address": new,
    "address_equality": "blockIdx.y*9*4096+global_m+2*lane == (blockIdx.y*9+route)*4096+local_m+2*lane",
    "resource_target_unchanged_from_rejected_r049": "First ? 6 : 1",
    "w2_source_unchanged": True,
    "partial_layout": [2, 9, 4096], "workspace_bytes": 405504,
    "half_k_and_finish_unchanged": True, "w1_accumulation_order_unchanged": True,
    "k_routes_gemm_shared_expert_reduced": False, "reference_or_tolerance_changed": False,
    "timing_protocol_changed": False, "unit_or_formal_probe_executed": False,
    "candidate_created": False, "official_peak_fraction": None,
}
(run / "source-audit-v1.json").write_text(json.dumps(audit, indent=2) + "\n")

# Select the appropriate identifiers in the rigorously logged R049 inspector, retaining all static gates.
inspector = (r049 / "inspect-build-v2.py").read_text()
inspect_replacements = {
    "R049": "R050",
    "t1_packed_mma_w1_register_cap_probe.cu": "t1_packed_mma_w1_compact_partial_probe.cu",
    "t1_packed_mma_w1_register_cap_probe.py": "t1_packed_mma_w1_compact_partial_probe.py",
    "test_t1_mma_w1_register_cap_probe.py": "test_t1_mma_w1_compact_partial_probe.py",
    "t1_bf16_mma_w1_cap6_v1": "t1_bf16_mma_w1_compact_v1",
    "w1-loop-carried-chain-sass-unit-v2.txt": "w1-loop-carried-chain-sass-unit-v1.txt",
    "resource-usage-unit-v2.txt": "resource-usage-unit-v1.txt",
    "sass-unit-v2.txt": "sass-unit-v1.txt",
    "compile-resource-v2.json": "compile-resource-v1.json",
    "build-unit-v2": "build-unit-v1",
    '"only_device_code_intent": "W1 __launch_bounds__(256,6); unchanged K mapping, grid, partial/finish, W2/combine"':
        '"only_device_code_intent": "W1 compact equivalent partial address; inherited six-CTA target; K mapping/grid/finish/W2/combine unchanged"',
}
for before, after in sorted(inspect_replacements.items(), key=lambda item: len(item[0]), reverse=True):
    assert before in inspector, before
    inspector = inspector.replace(before, after)
assert 'build.mkdir()\n' in inspector
(run / "inspect-build-v1.py").write_text(inspector)
compile(inspector, str(run / "inspect-build-v1.py"), "exec")
print(json.dumps({"round": 50, "canonical": audit["canonical"],
                  "source_hashes": {key: audit[key] for key in ("cuda_sha256", "driver_sha256", "unit_sha256")},
                  "source_change": "Only W1 partial offset arithmetic plus labels; R049 W1 target inherited",
                  "static_gate": "SM120, W1 <=42 registers, theoretical 6 CTA/SM, zero stack/local, W2 exact instructions",
                  "compiled_or_executed": False, "official_peak_fraction": None}, indent=2))
