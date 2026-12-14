from pathlib import Path
import hashlib
parent=Path('kernels/deepseek_nsa/candidates/r44-d64-mma/solution.py')
s=parent.read_text(encoding='utf-8')
old='''  if constexpr(D==64)for(int part=0;part<D;part+=16) {
    for(int col=l;col<16;col+=32) {
#pragma unroll
      for(int dim=0;dim<16;++dim)
        qdup[part*16+col*16+dim]=q[off+(long)t*D+part+dim];
    }
  }'''
new='''  if constexpr(D==64) {
    // Distribute all sixteen duplicated columns of each embedding chunk
    // across all 32 lanes, rather than deactivating half of the warp.
    // Addresses and value contents are identical to R44.
    for(int jc=l;jc<D;jc+=32) {
      const int part=(jc>>4)*16, col=jc&15;
#pragma unroll
      for(int dim=0;dim<16;++dim)
        qdup[part*16+col*16+dim]=q[off+(long)t*D+part+dim];
    }
  }'''
assert s.count(old)==1
s=s.replace(old,new)
target=Path(  'kernels/deepseek_nsa/candidates/r45-balanced-d64-queryfill/solution.py')
target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(s,encoding='utf-8')
print('PARENT_SHA',hashlib.sha256(parent.read_bytes()).hexdigest())
print('CHILD_SHA',hashlib.sha256(target.read_bytes()).hexdigest())
