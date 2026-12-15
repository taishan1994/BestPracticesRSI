"""Create independent R047 W1 sources without modifying R046 or calling CUDA."""
import hashlib
import json
from pathlib import Path


root = Path(__file__).resolve().parents[4]
project = root / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE"
run = project / "runs/r047-t1-mma-interleaved-accum"
tools = project / "benchmarks/tools"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


source = tools / "t1_packed_mma_probe.cu"
assert sha(source) == "28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311"
text = source.read_text()
old = """  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  #pragma unroll 4
  for (int k = 0; k < K; k += 16) {
    // A row q = lane/4; K column 2*(lane%4) + 8*half. Only row zero is live.
    const int pair = 2 * (lane & 3);
    const uint32_t a0 = lane < 4
        ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
    const uint32_t a2 = lane < 4
        ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
    const uint2 b = __ldg(reinterpret_cast<const uint2*>(weights));
    mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);
    weights += 128;
  }
"""
new = """  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
  if constexpr (First) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < K; k += 32) {
      // Alternate whole 16-wide K tiles between two independent FP32 chains.
      // All original weights are read, not skipped or recombined as BF16.
      const int pair = 2 * (lane & 3);
      const uint32_t a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
      const uint32_t a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
      const uint32_t a1 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 16 + pair)) : 0u;
      const uint32_t a3 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 24 + pair)) : 0u;
      const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(weights));
      const uint2 b1 = __ldg(reinterpret_cast<const uint2*>(weights + 128));
      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b0.x, b0.y);
      mma_bf16(d0, d1, d2, d3, a1, 0u, a3, 0u, b1.x, b1.y);
      weights += 256;
    }
    // One extra FP32 chain join before the unchanged gate/up BF16 round-trip.
    c0 += d0;
    c1 += d1;
    c2 += d2;
    c3 += d3;
  } else {
    // Keep the R046 W2 accumulator source and schedule unchanged.
    #pragma unroll 4
    for (int k = 0; k < K; k += 16) {
      // A row q = lane/4; K column 2*(lane%4) + 8*half. Only row zero is live.
      const int pair = 2 * (lane & 3);
      const uint32_t a0 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + pair)) : 0u;
      const uint32_t a2 = lane < 4
          ? __ldg(reinterpret_cast<const uint32_t*>(input + k + 8 + pair)) : 0u;
      const uint2 b = __ldg(reinterpret_cast<const uint2*>(weights));
      mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);
      weights += 128;
    }
  }
"""
assert text.count(old) == 1
text = text.replace(old, new)
text = text.replace("// R046 diagnostic:",
                    "// R047 diagnostic: W1 two interleaved FP32 chains; W2/combine unchanged.")
text = text.replace("\"R046 real T=1 BF16 m16n8k16 probe\"",
                    "\"R047 T=1 BF16 MMA, W1 interleaved dual FP32 accumulators\"")
assert text.count("mma_bf16(c0, c1, c2, c3") == 2
assert text.count("mma_bf16(d0, d1, d2, d3") == 1

# The parent driver remains immutable. The derived file keeps its frozen
# numerical/timing protocol and only replaces variant metadata and selection.
driver = tools / "t1_packed_gemv_probe.py"
driver_hash = sha(driver)
assert driver_hash == "99df30d3575345c3eb71aafa26d0fe6cf8172332f6bebd0fb93cc39c647bc994"
py = driver.read_text()
start = py.index("VARIANTS = {")
end = py.index("\n}\n\n\ndef prepare_probe_packed_weights", start) + 2
variants = """VARIANTS = {
    "mma8ilp2": ("t1_packed_mma_ilp2_probe.cu", "t1_bf16_mma_fragment_ilp2_v1",
                 {"warps_per_group_matrix": 8, "threads": 256,
                  "raw_outputs_per_warp": 8, "raw_outputs_per_block": 64,
                  "mma_shape": [16, 8, 16], "live_a_rows": 1,
                  "zero_padded_a_rows": 15, "accumulators_per_lane": 4,
                  "w1_independent_fp32_accumulator_groups": 2,
                  "w2_independent_fp32_accumulator_groups": 1,
                  "w1_order": "even/odd 16-wide K tiles followed by FP32 chain addition",
                  "w2_order": "R046 single-chain order unchanged",
                  "layout": "[E/1,M/8,K/16,32,4] weight-only BF16 fragments"}),
}"""
py = py[:start] + variants + py[end:]
py = py.replace(
    "R044 real T=1 packed-BF16 GEMV versus the frozen C010 general GEMM path.",
    "R047 W1-interleaved dual FP32 accumulator BF16 MMA versus frozen C010.")
py = py.replace('variant == "mma8"', 'variant == "mma8ilp2"')
py = py.replace('"t1_bf16_mma_fragment_probe" if args.variant == "mma8ilp2"',
                '"t1_bf16_mma_interleaved_accum_probe" if args.variant == "mma8ilp2"')
py = py.replace('"numeric": "H18a" if args.variant == "mma8ilp2" else "legacy numeric gate"',
                '"numeric": "H19a"')
py = py.replace('"speed": "H18b" if args.variant == "mma8ilp2" else "legacy speed gate"',
                '"speed": "H19b"')
py = py.replace('"legacy_json_keys": "timing.H16_* retain the shared runner old key names; '
                'they are not an official R044 result"',
                '"legacy_json_keys": "timing.H16_* retain shared runner key names; '
                'this record is H19, not an R044 result"')
# Preserve the actual wording in the frozen parent, including its apostrophe,
# without imposing shell-string transformations on source code.
py = py.replace('"legacy_json_keys": "timing.H16_* retain the shared runner\'s old key names; '
                'they are not an official R044 result"',
                '"legacy_json_keys": "timing.H16_* retain shared runner key names; '
                'this record is H19, not an R044 result"')
py = py.replace('choices=tuple(VARIANTS), default="lane8"',
                'choices=tuple(VARIANTS), default="mma8ilp2"')
assert '"numeric": "H19a"' in py and '"speed": "H19b"' in py
assert '"mma8"' not in py
compile(py, "R047 derived driver", "exec")

unit_source = root / "tests/test_t1_mma_fragment_probe.py"
test = unit_source.read_text()
test = test.replace("R046 fragment mapping, dynamic routes and round-trip GPU regression.",
                    "R047 W1 dual-chain fragment mapping, dynamic routes and numeric regression.")
test = test.replace("import t1_packed_gemv_probe as probe",
                    "import t1_packed_mma_ilp2_probe as probe")
test = test.replace("runs/r046-t1-bf16-mma/build-unit-v2",
                    "runs/r047-t1-mma-interleaved-accum/build-unit-v1")
test = test.replace("R046_TEST_BUILD_DIR", "R047_TEST_BUILD_DIR")
assert test.count('"mma8"') == 1
test = test.replace('"mma8"', '"mma8ilp2"')
test = test.replace("part of the H18", "part of the H19")
compile(test, "R047 derived unit", "exec")

cuda_target = tools / "t1_packed_mma_ilp2_probe.cu"
driver_target = tools / "t1_packed_mma_ilp2_probe.py"
unit_target = root / "tests/test_t1_mma_fragment_ilp2_probe.py"
audit_target = run / "source-audit-v1.json"
for target in (cuda_target, driver_target, unit_target, audit_target):
    assert not target.exists(), f"Do not overwrite {target}"
cuda_target.write_text(text)
driver_target.write_text(py)
unit_target.write_text(test)
audit = {
    "status": "source_only_no_gathered_numeric_or_timing_results",
    "cuda_sha256": sha(cuda_target), "driver_sha256": sha(driver_target),
    "unit_sha256": sha(unit_target),
    "parent_driver_sha256_verified_unchanged": sha(driver) == driver_hash,
    "parent_cuda_sha256_verified_unchanged": sha(source) ==
        "28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311",
    "contract": {
        "bf16_weight_and_activation": True, "fp32_accumulator": True,
        "w1_even_odd_k16_chains": 2, "w2_source_schedule_unchanged": True,
        "all_eight_routed_plus_shared": True, "timing_started": False,
        "official_score_claimed": False,
    },
    "method": "The exact old K-loop appears in unchanged W2. Only W1 has the interleaved even/odd dual FP32 accumulator block and final FP32 chain addition. New driver and unit preserve the original numerical and timing adapters.",
    "shell_error_before_this_generator": "A prior Bash python -c generation command failed shell parsing because of an apostrophe. It did not run, create these source files, compile, call CUDA or time an implementation.",
}
audit_target.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
