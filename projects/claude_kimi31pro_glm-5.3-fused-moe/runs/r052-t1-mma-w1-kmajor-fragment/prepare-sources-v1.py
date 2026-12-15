"""Create R052 W1 K-major sources and frozen identities before any GPU import."""
from pathlib import Path
import ast
import hashlib
import json
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
parent050 = run.parent / "r050-t1-mma-w1-compact-partial"
parent051 = run.parent / "r051-t1-mma-w1-launch-bound-ablation"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def once(text, old, new):
    assert text.count(old) == 1, (old[:160], text.count(old))
    return text.replace(old, new)


def resume_guard(path, content):
    if path.exists():
        assert path.read_bytes() == content.encode(), f"Refuse different existing source: {path}"
    else:
        path.write_text(content)


canonical = {"cuda": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.cu",
             "driver": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.py",
             "unit": "tests/test_t1_mma_w1_kmajor_probe.py"}
frozen = {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}

cuda = (parent051 / "cuda-source-v1.cu").read_text()
assert sha(parent051 / "cuda-source-v1.cu") == "2c9398a291c43457ad5392dcf1558c43d6ec0adb251c7b5f841a80182a2e726a"
cuda = once(cuda, "// R051: remove only the six-CTA target; retain compact partial indexing.",
            "// R052: W1 K-major fragments; compact partial and ordered accumulation retained.\n"
            "// R051 proved removing minBlocks alone does not change the inherited instruction bodies.")
cuda = once(cuda,
            "  // Fragment tile [N/8,K/16,32,4] => each lane reads 4 BF16 = 8 B.\n"
            "  // A warp's full 128 BF16 fragment is contiguous and consumed exactly once.\n"
            "  weights += static_cast<int64_t>(local_m / 8) * (K / 16) * 128 + lane * 4;",
            "  // W1 is [K/16,N/8,32,4]; W2 remains [N/8,K/16,32,4].\n"
            "  // Each lane still reads one exact 4-BF16 B fragment, with no numerical conversion.\n"
            "  weights += static_cast<int64_t>(local_m / 8) * (First ? 128 : (K / 16) * 128) + lane * 4;")
cuda = once(cuda,
            "    weights += static_cast<int64_t>(blockIdx.y) * ((K / 16) / 2) * 128;",
            "    weights += static_cast<int64_t>(blockIdx.y) * ((K / 16) / 2) * (HIDDEN / 8) * 128;")
cuda = once(cuda, "      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);\n      weights += 128;\n    }\n  } else {",
            "      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);\n"
            "      weights += (HIDDEN / 8) * 128;\n    }\n  } else {")
cuda = once(cuda,
            "  return view.permute({0, 5, 1, 6, 3, 2, 4}).contiguous()\n"
            "      .reshape({source.size(0), HIDDEN / 8, k / 16, 32, 4});",
            "  if (k == HIDDEN) {\n"
            "    // K-major W1 tiles keep the same per-fragment [column,pair,half,inner] ABI.\n"
            "    return view.permute({0, 1, 5, 6, 3, 2, 4}).contiguous()\n"
            "        .reshape({source.size(0), k / 16, HIDDEN / 8, 32, 4});\n"
            "  }\n"
            "  return view.permute({0, 5, 1, 6, 3, 2, 4}).contiguous()\n"
            "      .reshape({source.size(0), HIDDEN / 8, k / 16, 32, 4});")
cuda = once(cuda,
            "  const std::vector<int64_t> expected = {shared ? 1 : E, HIDDEN / 8, k / 16, 32, 4};",
            "  const std::vector<int64_t> expected = k == HIDDEN\n"
            "      ? std::vector<int64_t>{shared ? 1 : E, k / 16, HIDDEN / 8, 32, 4}\n"
            "      : std::vector<int64_t>{shared ? 1 : E, HIDDEN / 8, k / 16, 32, 4};")
cuda = once(cuda, '"R050 T=1 BF16 MMA, W1 compact partial indexing, two K halves and fixed-order FP32 finish"',
            '"R052 T=1 BF16 MMA, W1 K-major fragments, compact partial, two K halves and fixed-order FP32 finish"')
assert cuda.count("First ? 6 : 1") == 0
assert cuda.count("for (int k = k_begin; k < k_end; k += 16)") == 1
assert cuda.count("for (int k = 0; k < K; k += 16)") == 1
assert cuda.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == 1
assert cuda.count("source.size(0), k / 16, HIDDEN / 8, 32, 4") == 1


driver = (parent050 / "driver-source-v1.py").read_text()
assert sha(parent050 / "driver-source-v1.py") == "6fe112f1d069cfe47cf291ce4cc8faba74aa6603ff75892f55341535b8dd84a0"
driver = driver.replace("t1_packed_mma_w1_compact_partial_probe", "t1_packed_mma_w1_kmajor_probe")
driver = driver.replace("mma8w1kcompact", "mma8w1kkmajor")
driver = driver.replace("t1_bf16_mma_w1_compact_v1", "t1_bf16_mma_w1_kmajor_v1")
driver = driver.replace("R050", "R052")
driver = once(driver, '"w1_min_blocks_per_sm_compile_target": 6,', '"w1_min_blocks_per_sm_compile_target": None,')
driver = once(driver, '"w2_min_blocks_per_sm_compile_target": 1,', '"w2_min_blocks_per_sm_compile_target": None,')
driver = once(driver, '"layout": "[E/1,M/8,K/16,32,4] weight-only BF16 fragments",',
              '"w1_layout": "[E/1,K/16,N/8,32,4] weight-only BF16 K-major fragments",\n'
              '                  "w2_layout": "[E/1,N/8,K/16,32,4] weight-only BF16 fragments unchanged",')
assert driver.count('"rounds", type=int, default=5') == 0
assert driver.count('"--rounds", type=int, default=5') == 1
assert "flush.zero_()" in driver and "for _ in range(10)" in driver and "for _ in range(15)" in driver
assert "for seed in (42, 123, 456)" in driver
assert "torch.manual_seed(2026)" in driver
assert 'report["timing"]["gemv_over_baseline_time_ratio"] <= 0.90' in driver
assert 'report["timing"]["gemv_median_ms"] <= 0.35' in driver
unit = (root / "tests/test_t1_mma_w1_compact_partial_probe.py").read_text()
assert sha(root / "tests/test_t1_mma_w1_compact_partial_probe.py") == "1b26d60e55cc708a2c9c949d51a76ab3b3e393ffd08f1eac41ac4773bb06973b"
unit = unit.replace("R050", "R052").replace("r050-t1-mma-w1-compact-partial", "r052-t1-mma-w1-kmajor-fragment")
unit = unit.replace("t1_packed_mma_w1_compact_partial_probe", "t1_packed_mma_w1_kmajor_probe")
unit = unit.replace("mma8w1kcompact", "mma8w1kkmajor")
unit = once(unit, "(e, h // 8, h // 16, 32, 4)", "(e, h // 16, h // 8, 32, 4)")
unit = once(unit, "w1s[0, 32:48, 16:24]", "w1s[0, 32:48, 24:32]")
unit = once(unit, "packed[2][0, 2, 2]", "packed[2][0, 2, 3]")
unit = once(unit, "packed[2][0, 15, 127]", "packed[2][0, 127, 15]")
unit = once(unit, "packed[2][0, 32, 128]", "packed[2][0, 128, 32]")
unit = once(unit,
            "            # Independent all-lane coordinate test over the first W2 tile.",
            "            # W1 changes K/N tile order only. Verify non-origin, both halves,\n"
            "            # final K tile and a routed expert across every lane's four BF16 values.\n"
            "            for expert, tensor, k_tile, n_tile in ((13, packed[0], 255, 511),\n"
            "                                                    (13, packed[0], 127, 3),\n"
            "                                                    (0, packed[2], 128, 5),\n"
            "                                                    (0, packed[2], 2, 3)):\n"
            "                source = w1s if tensor is packed[2] else w1\n"
            "                original = source[expert, 16*k_tile:16*(k_tile+1), 8*n_tile:8*(n_tile+1)].float().reshape(2, 4, 2, 8)\n"
            "                expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)\n"
            "                self.assertTrue(torch.equal(tensor[expert, k_tile, n_tile].float(), expected_fragment),\n"
            "                                f'W1 K-major coordinate mismatch {expert}/{k_tile}/{n_tile}')\n\n"
            "            # Independent all-lane coordinate test over the first W2 tile.")
assert 'skipUnless(torch.cuda.is_available()' in unit
assert 'skipTest("requires exactly one masked GPU")' in unit
assert "expected_part = x[:, begin:begin + h // 2]" in unit
assert "for split in range(2)" in unit and "difference, 0.002" in unit

for key in canonical:
    ast.parse({"cuda": "", "driver": driver, "unit": unit}[key])
    resume_guard(project / canonical[key], {"cuda": cuda, "driver": driver, "unit": unit}[key])
    resume_guard(run / frozen[key], {"cuda": cuda, "driver": driver, "unit": unit}[key])
# Reuse the validated R050 real-object/static-chain analyzer, with explicit schema/path changes.
inspector_path = run / "inspect-build-v1.py"
assert not inspector_path.exists()
inspector = (parent050 / "inspect-build-v1.py").read_text()
inspector = inspector.replace("t1_packed_mma_w1_compact_partial_probe", "t1_packed_mma_w1_kmajor_probe")
inspector = inspector.replace("t1_bf16_mma_w1_compact_v1", "t1_bf16_mma_w1_kmajor_v1")
inspector = inspector.replace("R050", "R052")
inspector = inspector.replace('"r048-t1-mma-w1-cross-cta-k-split"', '"r050-t1-mma-w1-compact-partial"')
inspector = inspector.replace('"sass-unit-v4.txt"', '"sass-unit-v1.txt"')
for kind in ("cuda", "driver", "unit"):
    inspector = inspector.replace(f'audit["{kind}_frozen"]', f'audit["frozen"]["{kind}"]')
inspector = inspector.replace("audit[key]", 'audit["source_sha256"][key]')
inspector = inspector.replace(
    '"only_device_code_intent": "W1 compact equivalent partial address; inherited six-CTA target; K mapping/grid/finish/W2/combine unchanged",',
    '"only_device_code_intent": "W1 K-major tile layout and addressing; compact partial, full K order/finish/W2/combine retained; no cap target because R051 showed its inherited instruction body identical",\n'
    '    "parent_r051_no_cap_source_sha256": audit["parent_r051_cuda_sha256"],\n'
    '    "w1_layout": "[E/1,K/16,N/8,32,4]",\n'
    '    "w2_layout": "[E/1,N/8,K/16,32,4] unchanged",')
assert "audit[key]" not in inspector
ast.parse(inspector)
inspector_path.write_text(inspector)

audit_path = run / "source-audit-v1.json"
assert not audit_path.exists()
audit = {"round": 52, "hypothesis": "H24 W1 K-major fragment changes only weight layout/read addressing; all actual MMA math and order retained",
         "parent_r050_manifest_sha256": sha(parent050 / "evidence-manifest-v1.json"),
         "parent_r051_cuda_sha256": sha(parent051 / "cuda-source-v1.cu"),
         "canonical": canonical, "frozen": frozen,
         "source_sha256": {key + "_sha256": sha(project / canonical[key]) for key in canonical},
         "forward": "launch_bounds THREADS, W1 Kdim4096 K/N tile layout; W2 INTER2048 legacy layout; two FP32 partials; full routed/shared W2/combine",
         "formal_stages": ["real_sm120_sass_resource_and_zerospill", "unit", "18 correctness records", "150 same-clock ABBA samples"],
         "knowledge_uses": [], "other_optimization_traces_used": False}
audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"status": "sources_frozen_before_cuda_import", "source_sha256": audit["source_sha256"]}, indent=2))
