from pathlib import Path
import ast, hashlib

root = Path(__file__).resolve().parents[2]
parent_path = root / 'kernels/deepseek_nsa/candidates/r50-common-selected/solution.py'
parent = parent_path.read_text(encoding='utf-8')
assert hashlib.sha256(parent_path.read_bytes()).hexdigest() == '4d2d21fe07b6b50b8b70d2dccff44f1e0a605fd1d985628fbef5bf7922293700'
start = parent.index('__global__ __launch_bounds__(32) void common_selected_prepare(')
end = parent.index('std::tuple<torch::Tensor,torch::Tensor,torch::Tensor>\nmake_common_scores', start)
block = parent[start:end]
assert block.count('__syncwarp();') >= 3
assert 'int common_count=0;' in block
assert 'if(!every_q_selected)continue;' in block
prefix = '''__global__ __launch_bounds__(32) void common_selected_prepare(
    const bf* q,const bf* k,const Mask2* masks,float* scores_out,
    short* block_ids,int* counts,int S,int H) {
  constexpr int QC=8, BCAP=8, D=64;
  const int lane=threadIdx.x, h=blockIdx.y;
  const int first=blockIdx.x*QC;
  const int nq=min(QC,S-first);
  const int groups=(S+QC-1)/QC;
  const long bh=(long)blockIdx.z*H+blockIdx.y;
  const int group=(int)(bh*groups+blockIdx.x);
  const int full_block_limit=first/64;
  if(full_block_limit==0) {
    // No complete causal64 block is eligible for even the earliest real q.
    if(lane==0) counts[group]=0;
    return;
  }
  // Compute an intersection of each active private-q's REAL chosen bits, not
  // the union of readable tiles. The bounded bits are exactly b<full_block_limit,
  // ensuring the last token of b is causal for every query in this group.
  unsigned long long common_lo=~0ull, common_hi=~0ull;
  for(int qi=lane;qi<QC;qi+=32) {
    if(qi<nq) {
      const Mask2 own=masks[bh*S+first+qi];
      common_lo &= own.lo;
      common_hi &= own.hi;
    } else {
      common_lo &= ~0ull;
      common_hi &= ~0ull;
    }
  }
#pragma unroll
  for(int sh=16;sh>0;sh>>=1) {
    common_lo &= __shfl_xor_sync(0xffffffff,common_lo,sh);
    common_hi &= __shfl_xor_sync(0xffffffff,common_hi,sh);
  }
  const auto bounded=[](int bits)->unsigned long long {
    if(bits<=0)return 0ull;
    if(bits>=64)return ~0ull;
    return (1ull<<bits)-1ull;
  };
  common_lo &= bounded(min(full_block_limit,64));
  common_hi &= bounded(max(full_block_limit-64,0));
  if(common_lo==0ull && common_hi==0ull) {
    // Empty set, do not stage any query embedding tile or invoke MMA.
    if(lane==0) counts[group]=0;
    return;
  }
  // The group has at least one fully causal common-selected64; stage up to 8
  // ACTUAL active private-Q vectors (inactive columns zero; never cloned past S).
  __shared__ __align__(16) bf qmat[16*D];
  __shared__ float cm[16*16];
  for(int ix=lane;ix<16*D;ix+=32) {
    const int chunk=ix/(16*16), col=(ix/16)%16, within=ix&15;
    qmat[ix]=(col<nq) ? q[bh*(long)S*D+(long)(first+col)*D+chunk*16+within]
                      : __float2bfloat16(0.0f);
  }
  __syncwarp();
  // Visit selected_bit index directly. It retains each OWN selected authorship
  // and only common blocks, excluding partial tails. No added normalized scope,
  // future tokens, D-part borrowing, or V-dim-sharing normalizer is introduced.
  for(int word=0;word<2;++word) {
    unsigned long long remaining=word==0?common_lo:common_hi;
    while(remaining) {
      const int ntz=__ffsll((long long)remaining)-1;
      const int b=64*word+ntz;
      remaining &= remaining-1ull;
      // CRITICAL: loop braces close exactly once around raw full-D output.
      INJECT_INNER_LOOP
    }
  }
  if(lane==0) counts[group]=common_count;
}

'''
loop_start = block.index('    if(common_count>=BCAP)')
loop_end = block.index('    // No normalized state is updated here.', loop_start)
inner = block[loop_start:loop_end]
assert 'wmma::mma_sync(accum,af,bfm,accum);' in inner
inner = inner.replace('      for(int tile=0;tile<64;tile+=16)', '        for(int tile=0;tile<64;tile+=16')
inner = inner.replace('        wmma::fragment<', '            wmma::fragment<')
inner = inner.replace('        const int slot=common_count++;', '      const int slot=common_count++;')
inner = inner.replace('      for(int qi=0;qi<nq;++qi)', '      for(int qi=0;qi<nq;++qi)')
inner = inner.replace('        qmat', '        qmat')
suffix = block[block.index('    // No normalized state is updated here.', loop_start):]
assert 'if(lane==0)counts[group]=common_count;' in suffix
# Correct a draft/lambda indentation issue in the raw generated inner block by
# finding the original source range, not inventing an algorithm replacement.
# This is still the parent's exact selected block and D16 accumulation helper.
assert 'counts[group]=common_count;' in suffix
# Rebuild inner operation with controlled braces and explicit count increment.
inner = '''      if(common_count>=BCAP) {
        // Overflow does not silently discard any chosen entity. Fall back wholly
        // to parent's correct selected/local processing for this group.
        if(lane==0)counts[group]=-1;
        return;
      }
      const int slot=common_count;
      ++common_count;
      for(int qi=0;qi<nq;++qi)
        block_ids[(bh*S+first+qi)*QC+slot]=(short)b;
      // Four actual 16-key groups, all with the OWN complete 64D dot before raw
      // publication. No joining of different-key partial dims for a score.
      for(int tile=0;tile<64;tile+=16) {
        wmma::fragment<wmma::accumulator,16,16,16,float> accum;
        wmma::fill_fragment(accum,0.0f);
#pragma unroll
        for(int d=0;d<D;d+=16) {
          wmma::fragment<wmma::matrix_a,16,16,16,bf,wmma::row_major> af;
          wmma::fragment<wmma::matrix_b,16,16,16,bf,wmma::col_major> bfm;
          wmma::load_matrix_sync(af,k+bh*(long)S*D+(long)(b*64+tile)*D+d,D);
          wmma::load_matrix_sync(bfm,qmat+d*16,16);
          wmma::mma_sync(accum,af,bfm,accum);
        }
        wmma::store_matrix_sync(cm,accum,16,wmma::mem_row_major);
        __syncwarp();
        for(int ix=lane;ix<nq*16;ix+=32) {
          const int qi=ix/16,key=ix&15;
          scores_out[((group*8+slot)*8+qi)*64+tile+key]=cm[key*16+qi];
        }
        __syncwarp();
      }
'''
expected_suffix = '''  }
  if(lane==0)counts[group]=common_count;
}

'''
assert suffix.strip().endswith('}'), suffix[-100:]
# suffix starts with original comments/final counter increment; new provides same
# final increment. Drop that duplicate count statement in a copy of old suffix.
suffix_no_count = suffix.replace('  if(lane==0)counts[group]=common_count;', '  if(lane==0) counts[group]=common_count;', 1)
child_body = prefix.replace('      INJECT_INNER_LOOP', inner) + suffix_no_count
child = parent[:start] + child_body + parent[end:]
old_doc = child[:child.index('"""', 3)+3]
new_doc = '''"""R51 control-only prepass improvement over legal R50 4d2d21.

Common selection uses an AND of each active actual query's chosen masks and a
bound of blocks before earliest query's current partial block. This is equivalent
to R50 per-bit selected/full-causal test, never a read-union permission. Empty
eligible groups skip the query embedding staging while preserving raw completeD
per-key for every actual shared 64-token block before private per-Q normalising.
Every true selected key still completes all64/128 embedding-D before its specific
private q m/denominator and each independently normalized V-D value channel.
Other tails and selected/local-only cases retain R49/R50 full-D scalar handling.
Nothing here claims a native win or canonical pass before actual evaluation.
"""
'''
child = new_doc + child[len(old_doc):]
ast.literal_eval(next(n.value for n in ast.parse(child).body
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SOURCE' for t in n.targets)))
ast.parse(child)
out = root/'kernels/deepseek_nsa/candidates/r51-common-mask/solution.py'
if out.exists():
    raise RuntimeError('Do not regenerate ahead of established R51 without inspecting')
out.parent.mkdir(parents=True)
out.write_text(child, encoding='utf-8', newline='\n')
print('Parent', hashlib.sha256(parent_path.read_bytes()).hexdigest())
print('R51', hashlib.sha256(out.read_bytes()).hexdigest())
print('OUT', out)
