from pathlib import Path
import ast, hashlib, json, sys
import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

ROOT=Path('/workspace')
PROBLEM=ROOT/'upstream/kernelbench/benchmarks/cuda/problems-rtxpro6000/02_deepseek_nsa'
sys.path.insert(0,str(PROBLEM))
import reference, shapes

parent=ROOT/'kernels/deepseek_nsa/candidates/r45-balanced-d64-queryfill/solution.py'
parent_source_sha=hashlib.sha256(parent.read_bytes()).hexdigest()
EXPECTED='6d4e1a9f90c66dbfd3e3134ff3fcce3657ef3d5b7c83a533868a29d0440c7d13'
assert parent_source_sha==EXPECTED
cuda=None
for obj in ast.parse(parent.read_text(encoding='utf-8')).body:
    if isinstance(obj,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCE' for t in obj.targets):
        cuda=ast.literal_eval(obj.value)
        break
assert cuda
assert cuda.count('torch::Tensor nsa(')==1
prefix=cuda[:cuda.index('torch::Tensor nsa(')]
assert prefix.count('__global__ void mean_kernel')==1
assert prefix.count('select_tile_kernel')>=1

# Diagnostic ONLY: use parent's original block mean and top-8 block chooser.
# This is not a full-attention score and cannot replace real full benchmark.
cpp=prefix+r'''
torch::Tensor selected_blocks(torch::Tensor q,torch::Tensor k) {
  TORCH_CHECK(q.is_cuda()&&q.is_contiguous()&&q.scalar_type()==at::kBFloat16);
  TORCH_CHECK(k.is_cuda()&&k.is_contiguous()&&k.scalar_type()==at::kBFloat16);
  TORCH_CHECK(q.sizes()==k.sizes());
  const int B=q.size(0),H=q.size(1),S=q.size(2),D=q.size(3);
  TORCH_CHECK(D==64,"analysis is D64-only");
  const int nb=(S+63)/64;
  auto mean=torch::empty({B,H,nb,D},q.options().dtype(at::kFloat));
  auto masks=torch::empty({B,H,S,2},q.options().dtype(at::kLong));
  auto stream=at::cuda::getCurrentCUDAStream();
  dim3 mg(nb,H,B),sg((S+7)/8,H,B);
  mean_kernel<<<mg,D,0,stream>>>((const bf*)k.data_ptr(),mean.data_ptr<float>(),S,D,H);
  select_tile_kernel<64><<<sg,32,0,stream>>>((const bf*)q.data_ptr(),
      (const bf*)k.data_ptr(),mean.data_ptr<float>(),S,H,(Mask2*)masks.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return masks;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("selected_blocks",&selected_blocks);}
'''
key='r47cover'+hashlib.sha256(cpp.encode()).hexdigest()[:16]
bd=ROOT/'build'/key
bd.mkdir(parents=True,exist_ok=True)
module=load_inline(name=key,cpp_sources='',cuda_sources=cpp,build_directory=str(bd),
  extra_cuda_cflags=['-O3','-std=c++17','--use_fast_math','-gencode=arch=compute_120,code=sm_120'],
  verbose=False)

def chosen(low,high,b):
    if b<64:
        return bool((low>>b)&1)
    return bool((high>>(b-64))&1)

def coverage(i, spec):
    reference.B=spec['B'];reference.H=spec['H'];reference.S=spec['S'];reference.D=spec['D']
    init=reference.get_init_inputs()
    _unused=reference.Model(*init).to('cuda').eval()
    # R45 constructor too only initialises a zero dummy, without consuming RNG.
    dummy=torch.zeros(1,dtype=torch.bfloat16,device='cuda')
    torch.manual_seed(2026)
    q,k,v=[t.to('cuda') for t in reference.get_inputs()]
    assert q.shape==k.shape==v.shape
    B,H,S,D=q.shape
    assert D==64
    masks=module.selected_blocks(q,k).cpu().numpy().astype(np.uint64)
    B,H=masks.shape[:2]
    nb=(S+63)//64
    chosen_pairs=0
    parent_full=0
    common_blocks=0
    common_query_pairs=0
    groups=0
    groups_with_common=0
    histogram={}
    for b in range(B):
        for h in range(H):
            lows=masks[b,h,:,0];highs=masks[b,h,:,1]
            for t in range(S):
                low=int(lows[t]);high=int(highs[t])
                for block in range(nb):
                    if chosen(low,high,block):
                        chosen_pairs+=1
                    if chosen(low,high,block) and block*64+63<=t:
                        parent_full+=1
            for base in range(0,S,16):
                n=min(16,S-base)
                assert n>0
                groups+=1
                common_low=int(np.bitwise_and.reduce(lows[base:base+n]))
                common_high=int(np.bitwise_and.reduce(highs[base:base+n]))
                eligible_now=0
                for block in range(nb):
                    if chosen(common_low,common_high,block) and block*64+63<=base:
                        eligible_now+=1
                if eligible_now:
                    common_blocks+=eligible_now
                    common_query_pairs+=eligible_now*n
                    groups_with_common+=1
                    histogram[str(eligible_now)]=histogram.get(str(eligible_now),0)+1
    fraction=common_query_pairs/parent_full if parent_full else 0.0
    result={
      'shape_index':i,'shape':spec,'source_seed_per_shape':2026,
      'source_of_bits':'literal R45 mean/select CUDA prefix, raw underlyingMask2 fields unchanged',
      'selected_query_block_pairs':chosen_pairs,
      'parent_current_full_selected_query_block_pairs':parent_full,
      'query_groups_up_to_16':groups,
      'groups_with_at_least_one_eligible_common_fullblock':groups_with_common,
      'eligible_common_fullblock_count':common_blocks,
      'common_selected_query_block_pairs_weighted_by_active_q':common_query_pairs,
      'weighted_common_coverage_fraction_of_parent_fullblocks':fraction,
      'eligible_common_blocks_histogram_per_group':histogram,
      'union_tile_authorization_used':False,
      'D128_other_family':'untouched own scalar complete-D, not part of this tentative D64 mapper',
      'operator_math_contract':'actual selected physical j always needs full 64D q·K of every corresponding private q before its own m/den/normalized output V dimensions; common-selected independent bits and causal end only, not by union readability',
      'diagnostic_not_time_or_canonical':True,
      'strict_external_goal_geomean_beforeClaimMustBe_lt_ms':0.072,
    }
    print(json.dumps(result,ensure_ascii=False))
    return result

records=[]
for idx,spec in enumerate(shapes.SHAPES):
    if spec['D']!=64:
        print(json.dumps({'excluded_D128':spec,'reason':'keep scalar whole-128D fallback; D64 16private-Q idea unrelated'}))
    else:
        records.append(coverage(idx,spec))

payload={
 'parent_source_sha256':parent_source_sha,
 'selector_prefix_sha256':hashlib.sha256(prefix.encode()).hexdigest(),
 'selector_compile_key':key,
 'shape_rng_contract':'For each shape assign reference B/H/S/D, instantiate reference.Model(.to(cuda)) once, then torch.manual_seed(2026) before reference.get_inputs() q then k then v CPU .to(cuda), exactly original benchmark call order; no output rebuilt here.',
 'records':records,
 'not_actual_performance_or_canonical':True,
 'no_tile_union_memory_authorization':True,
 'hard_attention_requirement':'Selected actual physical key complete own full-D dot before private-query max/denominator and distinct V-D normalized accumulators. Do not join D chunks from different physical keys or share normalization across output channels. All active q columns need own selected bit for common full block and all64 tokens <=first activeq. Else parent full-D fallback and no union.',
 'global_target_ms_lt':0.072,'global_completed':False,
}
if records:
    sums={key:sum(r[key] for r in records) for key in
      ['selected_query_block_pairs','parent_current_full_selected_query_block_pairs',
       'query_groups_up_to_16','groups_with_at_least_one_eligible_common_fullblock',
       'eligible_common_fullblock_count','common_selected_query_block_pairs_weighted_by_active_q']}
    sums['weighted_common_fraction_of_parent_full_selected']=sums['common_selected_query_block_pairs_weighted_by_active_q']/sums['parent_current_full_selected_query_block_pairs']
    payload['totals']=sums
out=ROOT/'runs/r47/evidence/coverage.json'
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
print('TOTALS',json.dumps(payload.get('totals',{}),ensure_ascii=False))
print('DIAGNOSTIC_COMPLETE: DOES NOT PROMOTE OR CLAIMS HELPED CABLE UPD/MORE_FFT. Legal parent R45 unchanged.')
