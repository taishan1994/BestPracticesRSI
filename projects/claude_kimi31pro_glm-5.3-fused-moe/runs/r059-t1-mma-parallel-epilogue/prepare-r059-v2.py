"""Validate canonical H31 sources after v1's bytes/write_text host failure, then freeze them."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
parent = run.parent / 'r058-t1-mma-cooperative-w2-grid-lifetime'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
old_cuda = (parent / 'cuda-source-v1.cu').read_text()
old_driver = (parent / 'driver-source-v2.py').read_text()
old_unit = (parent / 'unit-source-v2.py').read_text()
parent_manifest = json.loads((parent / 'evidence-manifest-v1.json').read_text())
assert not parent_manifest['passed'] and parent_manifest['timing']['actual_samples'] == 150
new_cuda_name = 't1_packed_mma_parallel_epilogue_probe.cu'
new_driver_name = 't1_packed_mma_parallel_epilogue_probe.py'
new_unit_name = 'test_t1_mma_parallel_epilogue_probe.py'
outputs = [project / 'benchmarks/tools' / new_cuda_name,
           project / 'benchmarks/tools' / new_driver_name,
           root / 'tests' / new_unit_name]
# v1 left exactly these unexecuted texts before its freeze-only TypeError.
# Their expected content is regenerated below and compared without overwriting.

# Only the element-to-CTA mappings change; retain genuine full GEMM mathematics.
cuda = old_cuda
prefix_end = cuda.index('// Real T=1 BF16 m16n8k16 MMA')
cuda = ('// R059: R058 GEMMs and three grid.sync unchanged; parallel finish and combine.\n'
        '// 72 finish CTAs each own 256 hidden elements; 16 combine CTAs each own 256 outputs.\n'
        '// Every arithmetic operation, dynamic route, BF16 rounding and output is freshly computed.\n'
        + cuda[prefix_end:])
old = 'constexpr int W2_BLOCKS = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;'
new = '''constexpr int FINISH_BLOCKS_PER_ROUTE = INTER / THREADS;
constexpr int FINISH_BLOCKS = (TOP_K + 1) * FINISH_BLOCKS_PER_ROUTE;
constexpr int COMBINE_BLOCKS = HIDDEN / THREADS;
constexpr int W2_BLOCKS = (TOP_K + 1) * HIDDEN / OUTPUTS_PER_BLOCK;'''
assert cuda.count(old) == 1
cuda = cuda.replace(old, new)
old = 'static_assert(GEMV_WORKSPACE_BYTES == 626688, "W1/hidden/W2-half workspace is mandatory");'
new = old + '''
static_assert(FINISH_BLOCKS_PER_ROUTE == 8 && FINISH_BLOCKS == 72, "Every finish element has one CTA/thread owner");
static_assert(COMBINE_BLOCKS == 16 && COMBINE_BLOCKS * THREADS == HIDDEN, "Every output has one CTA/thread owner");'''
assert cuda.count(old) == 1
cuda = cuda.replace(old, new)
start = cuda.index('__device__ __forceinline__ void w1_finish(')
end = cuda.index('__device__ __forceinline__ void combine_one(', start)
old_finish = cuda[start:end]
new_finish = '''__device__ __forceinline__ void w1_finish(const float* partial, BF16* hidden_out, int route, int slice) {
  const float* low = partial + static_cast<int64_t>(route) * HIDDEN;
  const float* high = low + (TOP_K + 1) * HIDDEN;
  const int col = slice * THREADS + threadIdx.x;
  // The same low-half-then-high-half FP32 order and BF16 rounds for each element.
  const float gate_fp32 = low[2 * col] + high[2 * col];
  const float up_fp32 = low[2 * col + 1] + high[2 * col + 1];
  const float gate = __bfloat162float(__float2bfloat16(gate_fp32));
  const float up = __bfloat162float(__float2bfloat16(up_fp32));
  hidden_out[route * INTER + col]
      = __float2bfloat16(gate / (1.0f + expf(-gate)) * up);
}

'''
cuda = cuda[:start] + new_finish + cuda[end:]
start = cuda.index('__device__ __forceinline__ void combine_one(')
end = cuda.index('__global__ void __launch_bounds__', start)
old_combine = cuda[start:end]
new_combine = '''__device__ __forceinline__ void combine_one(const float* down, const BF16* weights, BF16* output, int block) {
  __shared__ float route_weights[TOP_K];
  if (threadIdx.x < TOP_K) route_weights[threadIdx.x] = __bfloat162float(weights[threadIdx.x]);
  __syncthreads();
  const int col = block * THREADS + threadIdx.x;
  // One output per thread; no change to down rounding or any addition order.
  float shared_down = down[TOP_K * HIDDEN + col]
                      + down[(TOP_K + 1 + TOP_K) * HIDDEN + col];
  float sum = __bfloat162float(__float2bfloat16(shared_down));
  for (int route = 0; route < TOP_K; ++route) {
    float low_plus_high = down[route * HIDDEN + col]
                          + down[(TOP_K + 1 + route) * HIDDEN + col];
    sum += __bfloat162float(__float2bfloat16(low_plus_high)) * route_weights[route];
  }
  output[col] = __float2bfloat16(sum);
}

'''
cuda = cuda[:start] + new_combine + cuda[end:]
old = 'if (blockIdx.x < TOP_K + 1) w1_finish(partial, hidden_out, blockIdx.x);'
new = '''if (blockIdx.x < FINISH_BLOCKS) {
    w1_finish(partial, hidden_out, blockIdx.x / FINISH_BLOCKS_PER_ROUTE,
              blockIdx.x % FINISH_BLOCKS_PER_ROUTE);
  }'''
assert cuda.count(old) == 1
cuda = cuda.replace(old, new)
old = 'if (blockIdx.x == 0) combine_one(down, expert_weights, output);'
new = 'if (blockIdx.x < COMBINE_BLOCKS) combine_one(down, expert_weights, output, blockIdx.x);'
assert cuda.count(old) == 1
cuda = cuda.replace(old, new)
assert cuda.count('cooperative_groups::this_grid().sync();') == 3
assert cuda.count('cudaLaunchCooperativeKernel(') == 1
mma_start_old = old_cuda.index('template <bool First>')
mma_start_new = cuda.index('template <bool First>')
assert old_cuda[mma_start_old:old_cuda.index('__device__ __forceinline__ void w1_finish(', mma_start_old)] == \
       cuda[mma_start_new:cuda.index('__device__ __forceinline__ void w1_finish(', mma_start_new)]
launch_start_old = old_cuda.index('torch::Tensor fragment_pack_one')
assert old_cuda[launch_start_old:] == cuda[cuda.index('torch::Tensor fragment_pack_one'):]

# Driver changes are identifiers/report metadata only. The execution tail is byte-identical.
driver = old_driver
old_doc = '''"""R058 full-coverage balanced-W2 with temporary cooperative grid handles.

The H20 timing/reference/tolerance protocol and all CUDA mathematics are
unchanged from R057. This shape-isolated probe never creates an official score
or production candidate.
"""'''
new_doc = '''"""R059 complete GEMMs with 72-CTA finish and 16-CTA combine epilogues.

The H20 timing/reference/tolerance protocol is unchanged. This shape-isolated
probe never creates an official score or production candidate.
"""'''
assert driver.count(old_doc) == 1
driver = driver.replace(old_doc, new_doc)
for old, new in (
        ('t1_packed_mma_cooperative_grid_lifetime_probe.cu', new_cuda_name),
        ('t1_bf16_mma_cooperative_grid_lifetime_v1', 't1_bf16_mma_parallel_epilogue_v1'),
        ('mma8coopgridtime', 'mma8parallelepilogue'),
        ('"kind": "t1_bf16_mma_cooperative_grid_lifetime_probe"',
         '"kind": "t1_bf16_mma_parallel_epilogue_probe"')):
    assert old in driver, old
    driver = driver.replace(old, new)
old = '"w2_fp32_partial_bytes": 294912, "workspace_bytes": 626688}),'
new = ('"w2_fp32_partial_bytes": 294912, "workspace_bytes": 626688,\n'
       '         "finish_ctas": 72, "finish_threads_per_cta": 256,\n'
       '         "finish_elements_per_thread": 1, "combine_ctas": 16,\n'
       '         "combine_elements_per_thread": 1}),')
assert driver.count(old) == 1
driver = driver.replace(old, new)
old = '            "workspace_bytes": 626688,\n'
new = ('            "workspace_bytes": 626688,\n'
       '            "finish_mapping": "9 routes*8 slices*256 threads; one element per thread",\n'
       '            "finish_ctas": 72, "combine_mapping": "16 CTAs*256 threads; one output per thread",\n'
       '            "combine_ctas": 16, "gemm_mapping_and_arithmetic_unchanged_from_r058": True,\n')
assert driver.count(old) == 1
driver = driver.replace(old, new)
marker = '        for seed in (42, 123, 456):'
assert driver[driver.index(marker):] == old_driver[old_driver.index(marker):]
for function in ('timed', 'stats', 'error_metrics'):
    def function_ast(text):
        tree = ast.parse(text)
        node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == function)
        return ast.dump(node, include_attributes=False)
    assert function_ast(driver) == function_ast(old_driver), function
ast.parse(driver, filename=new_driver_name)

unit = old_unit
unit = unit.replace('"""R058 balanced-W2 cooperative four-phase fragment, dependency, repeatability and dynamic-route checks."""',
                    '"""R059 parallel finish/combine with complete GEMM/reference, mapping and dynamic-route checks."""')
for old, new in (
        ('t1_packed_mma_cooperative_grid_lifetime_probe', 't1_packed_mma_parallel_epilogue_probe'),
        ('R058_TEST_BUILD_DIR', 'R059_TEST_BUILD_DIR'),
        ('runs/r058-t1-mma-cooperative-w2-grid-lifetime/build-unit-v2',
         'runs/r059-t1-mma-parallel-epilogue/build-unit-v1')):
    assert old in unit, old
    unit = unit.replace(old, new)
old = '        e, h, i = 256, 4096, 2048\n'
new = old + '''        finish_map = [(route, col) for route in range(9) for slice_index in range(8)
                      for col in range(slice_index * 256, (slice_index + 1) * 256)]
        self.assertEqual(len(finish_map), len(set(finish_map)))
        self.assertEqual(set(finish_map), {(route, col) for route in range(9) for col in range(2048)})
        combine_map = [block * 256 + thread for block in range(16) for thread in range(256)]
        self.assertEqual(len(combine_map), len(set(combine_map)))
        self.assertEqual(set(combine_map), set(range(4096)))
'''
assert unit.count(old) == 1
unit = unit.replace(old, new)
ast.parse(unit, filename=new_unit_name)

finish_map = [(block // 8, (block % 8) * 256 + thread)
              for block in range(72) for thread in range(256)]
assert len(finish_map) == len(set(finish_map)) == 18432
assert set(finish_map) == {(route, col) for route in range(9) for col in range(2048)}
combine_map = [block * 256 + thread for block in range(16) for thread in range(256)]
assert len(combine_map) == len(set(combine_map)) == 4096 and set(combine_map) == set(range(4096))

for path, contents in zip(outputs, (cuda, driver, unit)):
    if path.exists():
        assert path.read_text() == contents, f"v1 canonical mismatch: {path}"
    else:
        path.write_text(contents, encoding='utf-8')
canonical = {'cuda': 'benchmarks/tools/' + new_cuda_name,
             'driver': 'benchmarks/tools/' + new_driver_name,
             'unit': 'tests/' + new_unit_name}
frozen = {'cuda': 'cuda-source-v1.cu', 'driver': 'driver-source-v1.py', 'unit': 'unit-source-v1.py'}
source_hashes = {}
for kind in ('cuda', 'driver', 'unit'):
    path = (root if kind == 'unit' else project) / canonical[kind]
    frozen_path = run / frozen[kind]
    if frozen_path.exists():
        assert frozen_path.read_bytes() == path.read_bytes()
    else:
        frozen_path.write_bytes(path.read_bytes())
    assert sha(path) == sha(frozen_path)
    source_hashes[kind + '_sha256'] = sha(path)
report = {
    'created_at': datetime.now(timezone.utc).isoformat(), 'round': 59,
    'id': 't1_mma_parallel_epilogue',
    'hypothesis': 'Parallelize the independent finish/combine output elements over 72/16 CTAs while keeping both GEMMs and all arithmetic order unchanged.',
    'canonical': canonical, 'frozen': frozen, 'source_sha256': source_hashes,
    'parent_r058_cuda_sha256': sha(parent / 'cuda-source-v1.cu'),
    'parent_r058_driver_sha256': sha(parent / 'driver-source-v2.py'),
    'parent_r058_unit_sha256': sha(parent / 'unit-source-v2.py'),
    'parent_r058_manifest_sha256': sha(parent / 'evidence-manifest-v1.json'),
    'mma_and_packing_forward_regions_unchanged': True,
    'official_correctness_and_timing_regions_unchanged': True,
    'real_grid_sync_count': 3, 'temporary_grid_handle_per_sync': True,
    'cooperative_physical_grid': [1128, 1, 1], 'threads': 256,
    'w1_virtual_grid': [576, 2, 1], 'w2_virtual_grid': [576, 2, 1],
    'workspace_bytes': 626688, 'one_cuda_launch_cooperative_kernel': True,
    'finish_mapping': {'ctas': 72, 'threads': 256, 'unique_elements': len(finish_map),
                       'routes': 9, 'columns_per_route': 2048, 'bijection': True},
    'combine_mapping': {'ctas': 16, 'threads': 256, 'unique_outputs': len(combine_map), 'bijection': True},
    'finish_combine_rounding_and_fixed_route_order_unchanged': True,
    'ordinary_launch_or_early_sync_bypass': False,
    'preregistered_registers_maximum': 40, 'preregistered_stack_local': 0,
    'preregistered_theoretical_minimum_ctas_per_sm': 6,
    'scope': 'Host-only derivation, frozen source and full mapping/protocol audit; zero candidate forward calls',
    'forward_calls': 0, 'unit_executed': False, 'formal_correctness_records': 0,
    'formal_timing_samples': 0, 'candidate_created': False, 'official_peak_fraction': None,
    'knowledge_uses': [], 'other_models_or_website_optimization_traces_used': False,
}
(run / 'source-audit-v1.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

# Version the helpers independently; neither old object nor old failed logs are overwritten.
inspector = (parent / 'inspect-build-v2.py').read_text()
for old, new in (
        ('R058', 'R059'), ('H30', 'H31'),
        ('t1_packed_mma_cooperative_grid_lifetime_probe', new_cuda_name.removesuffix('.cu')),
        ('t1_bf16_mma_cooperative_grid_lifetime_v1', 't1_bf16_mma_parallel_epilogue_v1'),
        ("'round': 58", "'round': 59"),
        ('parent_r057_cuda_sha256', 'parent_r058_cuda_sha256'),
        ('r057-t1-mma-cooperative-balanced-w2/cuda-source-v1.cu',
         'r058-t1-mma-cooperative-w2-grid-lifetime/cuda-source-v1.cu')):
    assert old in inspector, old
    inspector = inspector.replace(old, new)
inspector = inspector.replace('-v2', '-v1')
ast.parse(inspector, filename='inspect-build-v1.py')
(run / 'inspect-build-v1.py').write_text(inspector)
semantic = (parent / 'verify-synchronization-paths-v5.py').read_text()
for old, new in (
        ('R058', 'R059'), ("'round': 58", "'round': 59"),
        ('compile-resource-v2.json', 'compile-resource-v1.json'),
        ('sass-unit-v2.txt', 'sass-unit-v1.txt'),
        ('synchronization-result-v5.json', 'synchronization-result-v1.json')):
    assert old in semantic, old
    semantic = semantic.replace(old, new)
ast.parse(semantic, filename='verify-synchronization-paths-v1.py')
(run / 'verify-synchronization-paths-v1.py').write_text(semantic)
for helper in ('prepare-r059-v2.py', 'inspect-build-v1.py', 'verify-synchronization-paths-v1.py'):
    ast.parse((run / helper).read_text(), filename=helper)
print(json.dumps({'passed': True, 'round': 59, 'source_sha256': source_hashes,
                  'finish_unique_elements': len(finish_map), 'combine_unique_outputs': len(combine_map),
                  'gemm_and_protocol_unchanged': True, 'forward_calls': 0, 'unit_executed': False,
                  'formal_correctness_records': 0, 'formal_timing_samples': 0,
                  'candidate_created': False, 'official_peak_fraction': None, 'knowledge_uses': []}, indent=2))
