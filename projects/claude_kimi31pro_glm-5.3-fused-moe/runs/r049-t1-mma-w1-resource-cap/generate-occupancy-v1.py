"""Generate an R049 diagnostic binding only; the complete pre-binding CUDA is immutable R048."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
parent = run.parent / "r048-t1-mma-w1-cross-cta-k-split"
parent_source = parent / "cuda-source-v3.cu"
source = parent_source.read_text()
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(parent_source) == "823d117555f7d0b041426ffdfa957f8bb029538f66d86a3564322061eef2a67e"
assert sha(tools / "t1_packed_mma_w1_split_probe.cu") == sha(parent_source)
assert source.count("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {") == 1
prefix, binding = source.split("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {", 1)
prefix_hash = hashlib.sha256(prefix.encode()).hexdigest()
query = r'''
std::vector<int64_t> mma_schedule_probe() {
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
  return {w1.numRegs, w1_blocks, w1.localSizeBytes, w1.sharedSizeBytes,
          w1.maxThreadsPerBlock,
          w2.numRegs, w2_blocks, w2.localSizeBytes, w2.sharedSizeBytes,
          w2.maxThreadsPerBlock};
}
'''
new_source = prefix + query + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {" + binding
retained = '\n  m.def("workspace_bytes", &workspace_bytes);'
assert retained in new_source
new_source = new_source.replace(retained,
    retained + '\n  m.def("mma_schedule_probe", &mma_schedule_probe, "Theoretical launch-resource limits only");', 1)
frozen = run / "occupancy-source-v1.cu"
canonical = tools / "t1_packed_mma_w1_schedule_probe.cu"
audit_path = run / "occupancy-source-audit-v1.json"
for path in (frozen, canonical, audit_path):
    assert not path.exists(), path
frozen.write_text(new_source)
canonical.write_text(new_source)
audit = {
    "round": 49, "scope": "Host-side CUDA resource API diagnostic added after complete R048 kernel/forward prefix; no forward or timing",
    "parent_source": str(parent_source.relative_to(project.parents[1])),
    "parent_sha256": sha(parent_source),
    "unchanged_pre_binding_prefix_sha256": prefix_hash, "unchanged_pre_binding_prefix_bytes": len(prefix.encode()),
    "canonical": str(canonical.relative_to(project.parents[1])),
    "frozen": str(frozen.relative_to(project.parents[1])),
    "generated_sha256": sha(frozen),
    "host_query_calls": ["cudaFuncGetAttributes", "cudaOccupancyMaxActiveBlocksPerMultiprocessor"],
    "max_active_blocks_is_theoretical_not_counter": True,
    "no_math_mapping_weight_route_or_pack_change": True,
    "no_formal_numeric_or_timing_result_yet": True,
}
audit_path.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
