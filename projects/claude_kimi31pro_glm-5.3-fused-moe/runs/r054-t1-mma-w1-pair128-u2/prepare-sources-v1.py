"""Create R054/H26 independent files from the frozen R053 pair128 source; no CUDA import."""
from pathlib import Path
import ast


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
parent = run.parent / "r053-t1-mma-w1-pair128"
cuda_replacements = [
    ("// R053: W1 aligned 128-bit loads for two K16 fragments; ordered accumulation retained.",
     "// R054: same paired K16 128-bit W1 loads, two-group unroll, one ordered FP32 chain."),
    ("""    #pragma unroll 4
    for (int k = k_begin; k < k_end; k += 32) {""",
     """    // R053 used unroll 4 and needed 44 registers. Only W1 unroll is reduced here.
    #pragma unroll 2
    for (int k = k_begin; k < k_end; k += 32) {"""),
    ('"R053 T=1 BF16 MMA, W1 paired K16 128-bit fragments, compact partial, two K halves and fixed-order FP32 finish"',
     '"R054 T=1 BF16 MMA, W1 paired K16 128-bit/unroll-2, compact partial and fixed-order FP32 finish"'),
]
source = (parent / "cuda-source-v1.cu").read_text()
for before, after in cuda_replacements:
    assert source.count(before) == 1, before
    source = source.replace(before, after)
assert source.count("#pragma unroll 2") == 1 and source.count("#pragma unroll 4") == 1
for text, expected_count in (
        ("const uint4 b = __ldg(reinterpret_cast<const uint4*>(weights));", 1),
        ("mma_bf16(c0, c1, c2, c3, a0, 0u, a2, 0u, b.x, b.y);", 2),
        ("mma_bf16(c0, c1, c2, c3, next_a0, 0u, next_a2, 0u, b.z, b.w);", 1)):
    assert source.count(text) == expected_count, (text, expected_count)
(run / "cuda-source-v1.cu").write_text(source)

driver = (parent / "driver-source-v1.py").read_text()
for before, after in (
    ('"""R053 aligned 128-bit two-K16 W1 loads, one serial FP32 chain, ordered finish versus frozen C010.',
     '"""R054 two-group W1 unroll with aligned 128-bit two-K16 loads and one serial FP32 chain versus C010.'),
    ("mma8w1pair128", "mma8w1pair128u2"),
    ("t1_packed_mma_w1_pair128_probe", "t1_packed_mma_w1_pair128_u2_probe"),
    ("t1_bf16_mma_w1_pair128_v1", "t1_bf16_mma_w1_pair128_u2_v1"),
    ('                  "w1_independent_fp32_accumulator_groups_per_cta": 1,',
     '                  "w1_independent_fp32_accumulator_groups_per_cta": 1,\n                  "w1_unroll_factor": 2,'),
):
    assert before in driver, before
    driver = driver.replace(before, after)
ast.parse(driver)
(run / "driver-source-v1.py").write_text(driver)
unit = (parent / "unit-source-v1.py").read_text()
for before, after in (
    ('"""R053 paired-K16', '"""R054 paired-K16-unroll2'),
    ("t1_packed_mma_w1_pair128_probe", "t1_packed_mma_w1_pair128_u2_probe"),
    ("r053-t1-mma-w1-pair128", "r054-t1-mma-w1-pair128-u2"),
    ("R053_TEST_BUILD_DIR", "R054_TEST_BUILD_DIR"),
    ("mma8w1pair128", "mma8w1pair128u2"),
):
    assert before in unit, before
    unit = unit.replace(before, after)
ast.parse(unit)
(run / "unit-source-v1.py").write_text(unit)

for name, contents, target in (
    ("cuda", source, project / "benchmarks/tools/t1_packed_mma_w1_pair128_u2_probe.cu"),
    ("driver", driver, project / "benchmarks/tools/t1_packed_mma_w1_pair128_u2_probe.py"),
    ("unit", unit, root / "tests/test_t1_mma_w1_pair128_u2_probe.py"),
):
    assert not target.exists(), target
    target.write_text(contents)
    frozen = {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}[name]
    assert target.read_bytes() == (run / frozen).read_bytes()
print("R054 frozen/canonical sources prepared; no CUDA import, no unit/correctness/timing execution")
