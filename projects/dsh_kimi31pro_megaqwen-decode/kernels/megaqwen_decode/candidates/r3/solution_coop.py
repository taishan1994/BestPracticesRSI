"""Own four-layer cooperative GPU decoder with independent state and inputs."""
from pathlib import Path
import torch
import torch.nn as nn

SOURCE = Path(__file__).with_name("cooperative_step.cu")
HIDDEN, INTERMEDIATE, NUM_Q, NUM_KV, HEAD_DIM, NUM_LAYERS, EPS = 1024, 3072, 16, 8, 128, 4, 1e-6
_ext = None

def _extension():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        _ext = load_inline(
            name="rsi_r3_cooperative_v1",
            cpp_sources="",
            cuda_sources=SOURCE.read_text(encoding="utf-8"),
            extra_cuda_cflags=["-O3", "-std=c++17", "-arch=sm_120a", "--expt-relaxed-constexpr"],
            verbose=True,
        )
    return _ext

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_ln=nn.Parameter(torch.ones(HIDDEN,dtype=torch.bfloat16))
        self.q_proj=nn.Parameter(torch.empty(NUM_Q*HEAD_DIM,HIDDEN,dtype=torch.bfloat16))
        self.k_proj=nn.Parameter(torch.empty(NUM_KV*HEAD_DIM,HIDDEN,dtype=torch.bfloat16))
        self.v_proj=nn.Parameter(torch.empty(NUM_KV*HEAD_DIM,HIDDEN,dtype=torch.bfloat16))
        self.q_norm=nn.Parameter(torch.ones(HEAD_DIM,dtype=torch.bfloat16))
        self.k_norm=nn.Parameter(torch.ones(HEAD_DIM,dtype=torch.bfloat16))
        self.o_proj=nn.Parameter(torch.empty(HIDDEN,NUM_Q*HEAD_DIM,dtype=torch.bfloat16))
        self.post_ln=nn.Parameter(torch.ones(HIDDEN,dtype=torch.bfloat16))
        self.gate_proj=nn.Parameter(torch.empty(INTERMEDIATE,HIDDEN,dtype=torch.bfloat16))
        self.up_proj=nn.Parameter(torch.empty(INTERMEDIATE,HIDDEN,dtype=torch.bfloat16))
        self.down_proj=nn.Parameter(torch.empty(HIDDEN,INTERMEDIATE,dtype=torch.bfloat16))
        for p in (self.q_proj,self.v_proj,self.o_proj,self.gate_proj,self.up_proj,self.down_proj,self.k_proj):
            nn.init.normal_(p,std=0.02)

class Model(nn.Module):
    def __init__(self,num_layers=NUM_LAYERS,max_seq=131072):
        super().__init__()
        assert num_layers == NUM_LAYERS
        self.num_layers,self.max_seq=num_layers,max_seq
        self.blocks=nn.ModuleList([Block() for _ in range(NUM_LAYERS)])
        self._packed_version=None

    def _owners(self,device):
        self._ext_w=[]
        for block in self.blocks:
            self._ext_w += [block.input_ln,block.q_proj,block.k_proj,block.v_proj,block.q_norm,block.k_norm,block.o_proj,block.post_ln,block.gate_proj,block.up_proj,block.down_proj]
        fp=lambda n: torch.empty(n,device=device,dtype=torch.float32)
        b16=lambda n: torch.empty(n,device=device,dtype=torch.bfloat16)
        self._spaces=[fp(1024),b16(1024),b16(1024),fp(1024),fp(2048),fp(1024),fp(1024),fp(2048),fp(1024),fp(3072),fp(4)]
        self._coop_device=torch.empty(52,device=device,dtype=torch.int64)
        self._spaces.append(self._coop_device)
        self._coop_host=torch.empty(52,dtype=torch.int64).pin_memory()
        positions=torch.arange(self.max_seq,device=device,dtype=torch.float32)
        angles=positions[:,None]/(10000.0**(torch.arange(64,device=device,dtype=torch.float32)/64.0))
        self._cos,self._sin=angles.cos().contiguous(),angles.sin().contiguous()

    def _packed(self):
        versions=tuple((p.data_ptr(),p._version,p.device,p.dtype) for b in self.blocks for p in b.parameters())
        device=self.blocks[0].q_proj.device
        if self._packed_version != versions:
            self._owners(device)
            self._packed_version=versions
        return self._ext_w,self._spaces

def _hidden_pairs(seed,count,device):
    g=torch.Generator(device="cpu")
    g.manual_seed(seed)
    return torch.randn((count,HIDDEN),generator=g,dtype=torch.bfloat16).to(device)

def _empty(model,device):
    return ([torch.zeros(NUM_KV,model.max_seq,HEAD_DIM,device=device,dtype=torch.bfloat16) for _ in range(NUM_LAYERS)],
            [torch.zeros(NUM_KV,model.max_seq,HEAD_DIM,device=device,dtype=torch.bfloat16) for _ in range(NUM_LAYERS)])

@torch.no_grad()
def prefill(model,ctx_len,seed,device=None):
    device=device or model.blocks[0].q_proj.device
    assert 0 < ctx_len <= model.max_seq
    model.to(device).eval()
    g=torch.Generator(device="cpu")
    g.manual_seed(seed)
    h=torch.randn(HIDDEN,generator=g,dtype=torch.bfloat16).to(device)
    keys,values=_empty(model,device)
    model._coop_k,model._coop_v=keys,values
    weights,spaces=model._packed()
    ext=_extension()
    for t,fresh in enumerate(_hidden_pairs(seed+1,ctx_len,device)):
        ext.step(weights,spaces,h,fresh,keys,values,model._cos,model._sin,t,model.max_seq,model._coop_host,model._coop_device)
    return h,keys,values

@torch.no_grad()
def decode_steps(model,hidden,k_caches,v_caches,start_pos,n_steps,seed):
    if n_steps == 0:
        return hidden,k_caches,v_caches
    weights,spaces=model._packed()
    ext=_extension()
    h=hidden
    model._coop_k,model._coop_v=k_caches,v_caches
    for i,fresh in enumerate(_hidden_pairs(seed+2,n_steps,hidden.device)):
        ext.step(weights,spaces,h,fresh,k_caches,v_caches,model._cos,model._sin,start_pos+i,model.max_seq,model._coop_host,model._coop_device)
    return h,k_caches,v_caches

@torch.no_grad()
def run(ctx_len,decode_steps,seed,model=None,max_seq=None):
    model=Model(NUM_LAYERS,max_seq or max(ctx_len+decode_steps,512)) if model is None else model
    if model.max_seq < ctx_len+decode_steps: raise ValueError("model max_seq too short for complete round")
    model.to("cuda:0").eval()
    h,k,v=prefill(model,ctx_len,seed)
    h,k,v=decode_steps(model,h,k,v,ctx_len,decode_steps,seed)
    return {"last_hidden":h.detach(),"ctx_len":ctx_len,"decode_steps":decode_steps}
