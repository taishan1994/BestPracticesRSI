"""Directly audit existing canonical/frozen sources without importing CUDA or repeating a generator chain."""
from pathlib import Path
import ast
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
parent050 = run.parent / "r050-t1-mma-w1-compact-partial"
parent051 = run.parent / "r051-t1-mma-w1-launch-bound-ablation"
canonical = {"cuda": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.cu",
             "driver": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.py",
             "unit": "tests/test_t1_mma_w1_kmajor_probe.py"}
frozen = {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
source_hashes = {}
for key in canonical:
    file = (root if key == "unit" else project) / canonical[key]
    ice = run / frozen[key]
    text = file.read_text()
    assert file.read_bytes() == ice.read_bytes(), key
    if key != "cuda":
        ast.parse(text)
    source_hashes[key + "_sha256"] = sha(file)
    assert not (run / "source-audit-v1.json").exists()
cuda = (run / "cuda-source-v1.cu").read_text()
assert '__launch_bounds__(THREADS)' in cuda and 'First ? 6 : 1' not in cuda
assert 'view.permute({0, 1, 5, 6, 3, 2, 4})' in cuda
assert 'view.permute({0, 5, 1, 6, 3, 2, 4})' in cuda
assert 'k / 16, HIDDEN / 8, 32, 4' in cuda
assert 'weights += (HIDDEN / 8) * 128;' in cuda
assert 'weights += static_cast<int64_t>(blockIdx.y) * ((K / 16) / 2) * (HIDDEN / 8) * 128;' in cuda
assert 'const int offset = blockIdx.y * (TOP_K + 1) * HIDDEN + global_m + 2 * lane;' in cuda
assert cuda.count('for (int k = k_begin; k < k_end; k += 16)') == 1
assert cuda.count('for (int k = 0; k < K; k += 16)') == 1
assert cuda.count('mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32') == 1
assert 'const float gate_fp32 = low[2 * col] + high[2 * col];' in cuda
assert 'const float up_fp32 = low[2 * col + 1] + high[2 * col + 1];' in cuda
assert 'sum += __bfloat162float(down[route * HIDDEN + col]) * route_weights[route];' in cuda
driver = (run / "driver-source-v1.py").read_text()
unit = (run / "unit-source-v1.py").read_text()
assert '"--rounds", type=int, default=5' in driver
assert 'for seed in (42, 123, 456)' in driver
assert 'torch.manual_seed(2026)' in driver
assert 'for _ in range(10)' in driver and 'for _ in range(15)' in driver
assert 'flush.zero_()' in driver
assert 'valid": before is not None and before == after' in driver
assert 'report["timing"]["gemv_over_baseline_time_ratio"] <= 0.90' in driver
assert 'report["timing"]["gemv_median_ms"] <= 0.35' in driver
assert '(e, h // 16, h // 8, 32, 4)' in unit and '(e, h // 8, i // 16, 32, 4)' in unit
assert '(13, packed[0], 255, 511)' in unit and '(13, packed[0], 127, 3)' in unit
assert '(0, packed[2], 128, 5)' in unit and '(0, packed[2], 2, 3)' in unit
assert 'for split in range(2)' in unit
assert 'expected_part = x[:, begin:begin + h // 2]' in unit
assert 'self.assertEqual(values[1], 6' in unit
assert 'ROOT / "tests/test_t1_mma_w1_kmajor_probe.py"' in (run / "inspect-build-v1.py").read_text().replace('root /', 'ROOT /')
audit = {"round": 52, "hypothesis": "H24 W1 K-major fragment; all actual BF16 MMA, K order, finish, routed/shared W2 and combine retained",
         "parent_r050_manifest_sha256": sha(parent050 / "evidence-manifest-v1.json"),
         "parent_r051_cuda_sha256": sha(parent051 / "cuda-source-v1.cu"),
         "canonical": canonical, "frozen": frozen, "source_sha256": source_hashes,
         "formal_stages": ["real_sm120_sass_resource_and_zerospill", "unit", "18 correctness records", "150 same-clock ABBA samples"],
         "knowledge_uses": [], "other_optimization_traces_used": False,
         "preparation_note": "Host-only source preparation failures precede this direct audit. No build directory, forward or timing exists before the true compile step."}
assert not any((run / name).exists() for name in ("build-unit-v1", "build-probe-v1", "probe-v1.json", "compile-resource-v1.json"))
(run / "source-audit-v1.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
print(json.dumps({"status": "verified_sources_no_gpu_forward", "source_sha256": source_hashes}, indent=2))
