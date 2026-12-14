"""Small real CUDA/WMMA mapping feasibility probe, NOT an NSA solution.

Every C[key, real_private_q] must be this pair's own COMPLETE all‑D dot
before any normalization. A union of allowed scopes is never itself permission.
No parent file, reference.py, benchmark.py or public solution.py is changed.
"""
from pathlib import Path
import hashlib
import json
import torch
from torch.utils.cpp_extension import load_inline

ROOT = Path('/workspace')
SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
using bf = __nv_bfloat16;
namespace wmma = nvcuda::wmma;

__global__ __launch_bounds__(32) void full_dot16x8(
    const bf* k, const bf* queries, float* out) {
    const int lane = threadIdx.x;
    __shared__ __align__(16) bf qmat[16 * 64];
    __shared__ float cmat[16 * 16];
    for (int ix = lane; ix < 16 * 64; ix += 32) {
        const int chunk = ix / (16 * 16);
        const int col = (ix / 16) % 16;
        const int within_dim = ix % 16;
        // Each B fragment is column-major with ldm16 within its own 16-D block:
        // per-column address [chunk*16 + column*16 + in_chunk_dimension].
        // [global_dim*16 + q] would be row-major and is a wrong authority map.
        // B columns are actual independent private queries, not qmean/padded entities.
        qmat[ix] = (col < 8)
            ? queries[col * 64 + chunk * 16 + within_dim]
            : __float2bfloat16(0.0f);
    }
    __syncwarp();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> result;
    wmma::fill_fragment(result, 0.0f);
#pragma unroll
    for (int dim = 0; dim < 64; dim += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf, wmma::col_major> b;
        wmma::load_matrix_sync(a, k + dim, 64);
        wmma::load_matrix_sync(b, qmat + dim * 16, 16);
        wmma::mma_sync(result, a, b, result);
    }
    wmma::store_matrix_sync(cmat, result, 16, wmma::mem_row_major);
    __syncwarp();
    for (int key = 0; key < 16; ++key) {
        for (int q = 0; q < 8; ++q) out[key * 8 + q] = cmat[key * 16 + q];
    }
}

torch::Tensor probe(torch::Tensor keys, torch::Tensor queries) {
    TORCH_CHECK(keys.is_cuda() && queries.is_cuda());
    TORCH_CHECK(keys.is_contiguous() && queries.is_contiguous());
    TORCH_CHECK(keys.scalar_type() == at::kBFloat16 && queries.scalar_type() == at::kBFloat16);
    TORCH_CHECK(keys.dim() == 2 && queries.dim() == 2);
    TORCH_CHECK(keys.size(0) == 16 && keys.size(1) == 64);
    TORCH_CHECK(queries.size(0) == 8 && queries.size(1) == 64);
    auto out = torch::empty({16, 8}, keys.options().dtype(at::kFloat));
    full_dot16x8<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const bf*)keys.data_ptr(), (const bf*)queries.data_ptr(), out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("probe", &probe);}
'''

digest = hashlib.sha256(SRC.encode()).hexdigest()[:16]
build = ROOT / 'build' / ('full-d-probe-' + digest)
build.mkdir(parents=True, exist_ok=True)
module = load_inline(
    name='fulldprobe' + digest,
    cpp_sources='',
    cuda_sources=SRC,
    build_directory=str(build),
    extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math',
                       '-gencode=arch=compute_120,code=sm_120'],
    verbose=False,
)

torch.manual_seed(2026)
q = ((torch.arange(8 * 64) % 5) - 2).to(torch.bfloat16).reshape(8, 64).cuda()
k = ((torch.arange(16 * 64) % 3) - 1).to(torch.bfloat16).cuda().reshape(16, 64)
answer = module.probe(k, q)
expected = (k.float() @ q.float().T)
err = (answer.float() - expected).abs()
print('COMPLETE_D_EXACT_MAXERR =', err.max().item(), flush=True)
if err.max().item() != 0:
    print('PER_PRIVATE_QUERY_ERROR_MAX', err.max(dim=0).values.tolist(), flush=True)
    print('PER_PHYSICAL_KEY_ERROR_MAX', err.max(dim=1).values.tolist(), flush=True)
    print('CPU_FIRST_KEY', expected[0].tolist(), flush=True)
    print('GPU_FIRST_KEY', answer[0].tolist(), flush=True)
    print('CPU_FIRST_QUERY', expected[:, 0].tolist(), flush=True)
    print('GPU_FIRST_QUERY', answer[:, 0].tolist(), flush=True)
    worst = int(err.argmax().item())
    print('WORST_CELL_KEY_QUERY_EXPECTED_GPU',
          worst // 8, worst % 8,
          expected[worst // 8, worst % 8].item(),
          answer[worst // 8, worst % 8].item(), flush=True)
assert err.max().item() < 1e-5, 'one key×private-Q full-D product or row/column mislayout'

# Independent global max/denom normalization baseline used solely on CPU as an
# invariant audit. Every key and every query must keep its completed dot exactly.
m = expected.max(dim=0, keepdim=True).values
print('Q_PRIVATE_MAX_SHAPE =', tuple(m.shape), flush=True)

# No data from another query may contaminate qj's completed product.
q_changed = q.clone()
q_changed[0, :8] += 1
changed_answer = module.probe(k, q_changed)
other_unchanged = changed_answer[:, 1:] - answer[:, 1:]
assert other_unchanged.abs().max().item() == 0.0, 'private query isolation violated'
changed_expected = k.float() @ q_changed.float().T
changed_err = (changed_answer.float() - changed_expected).abs().max().item()
assert changed_err < 1e-5, 'perturbed total-D qk product has an incorrect normalized matrix slot'
print('COMPLETE_D_CHANGED_MAXERR =', changed_err)

# Local-window eligibility is intersection, not the union of readable keys.
def local_permitted(key, times):
    """Each actual active query owns the key in its own last64 causal range."""
    if not times:
        return False
    return all(max(0, t - 63) <= int(key) <= t for t in times)

queries_t = [64,65,66,67,68,69,70,71]
# latest t71 last64 begins at 8: intersection is keys 8..15, not 0..15.
for key in range(8, 16):
    assert local_permitted(key, queries_t), (key, queries_t)
for key in range(8):
    assert not local_permitted(key, queries_t), (key, queries_t)
# Each individual owner covers the shared keys8..15 in its actual local64;
# however the union of these ownership ranges alone never licenses other keys.
assert all(local_permitted(key, [t]) for key in range(8, 16) for t in queries_t)
# Explicit ownership bounds: a given individual q may still own an older key;
# that fact alone does not entitle every newer query in the batch to reuse it.
# A separately chosen, fully causal block is not fabricated as this local mode.
assert local_permitted(0, [63])
assert not local_permitted(0, [64])
assert local_permitted(2, [64, 65])
assert not local_permitted(2, [64, 66])
for key in (0, 1, 4, 7):
    assert local_permitted(key, [63])
    assert not local_permitted(key, [71])
assert local_permitted(0, [] ) == False
assert local_permitted(0, [64,65]) == False  # key0 is excluded for latest query t=65
assert local_permitted(72, queries_t) == False  # key72 is future for earliest q t=64
assert local_permitted(75, queries_t) == False  # also no future padding at the back
assert local_permitted(63, [64,127,128]) == False  # key63 drops out of the latest query t128's last64 (start65); no joint-local window authorization.

# Explicit negative gate proof: an arbitrary union of local reads must not be
# promoted into scalar ownership without the per-Q assertion above.
def common_selected_block(block, chosen_mask, qtimes):
    # selected bit must truly belong to each actual q; full 64 tokens must be
    # causal for that q, not inferred late-query window/coarser block visibility.
    for qi, t in enumerate(qtimes):
        if not chosen_mask.get((qi, block), False):
            return False
        if block * 64 + 63 > t:
            return False
    return True

assert common_selected_block(1, {(qi,1):True for qi in range(8)}, [127,128,129,130,131,132,133,134])
assert not common_selected_block(1, {(qi,1):True for qi in range(8)}, [64,65,66,67,68,69,70,71])
# Block2 [128,191] is fully causal at every t==191, not a future block.
assert common_selected_block(2, {(qi,2):True for qi in range(8)}, [191]*8)
not_all_owned = {(qi,2): (qi != 3) for qi in range(8)}
assert not common_selected_block(2, not_all_owned, [191]*8)
assert not common_selected_block(2, {(qi,2):True for qi in range(8)}, [190]*8)

# The perturbation observation above changes q0 only; every other Q column stays
# unchanged bit‑identically across the two WMMA invocations. Actual scores only
# use the corresponding original-private-Q values once all 64 dims completed.
print('WMMA_MAPPING_FULL_D_AND_QUERY_ISOLATION_AND_GATES_PASS', flush=True)
print('compiled_module_source_sha256_prefix', digest, flush=True)
