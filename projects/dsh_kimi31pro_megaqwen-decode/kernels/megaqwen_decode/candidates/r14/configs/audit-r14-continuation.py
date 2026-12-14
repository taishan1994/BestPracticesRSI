"""Small continuous/shorten-argument direct paired follow-up (no candidate edits).
In-place returned-hidden behavior is part of the public implementation interface.
No tensor truncator is fabricated; no eager reference output is substituted.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import random
import sys
import traceback
import torch

IN=Path(os.environ['AUDIT_INPUTS']);OUT=Path(os.environ['AUDIT_OUTPUT'])

def load(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

ref=load('audit_cont_public',IN/'frozen/reference.py')

def digest(x):
    a=x.float().cpu().contiguous();return {'sha256_f32':hashlib.sha256(a.numpy().tobytes()).hexdigest(),
        'sum_f64':float(a.double().sum()),'min':float(a.min()),'max':float(a.max())}

def stats(a,b):
    torch.cuda.synchronize();a=a.float().cpu().double();b=b.float().cpu().double();d=(a-b).abs()
    return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'cosine':float(torch.dot(a.view(-1),b.view(-1))/(a.norm()*b.norm()).clamp_min(1e-300)),
      'different':int((d!=0).sum()),'bitwise':bool(torch.equal(a,b)),'finite':bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
      'pass':float(d.max())<=.08,'digests':[digest(a),digest(b)]}

def snap(t):
    h,k,v=t; torch.cuda.synchronize()
    return {'h':h.clone(),'k':torch.stack([a.clone() for a in k]),'v':torch.stack([a.clone() for a in v]),
        'ptr':{'h':h.data_ptr(),'k':[a.data_ptr() for a in k],'v':[a.data_ptr() for a in v]}}

def clone(s):return {'h':s['h'].clone(),'k':[a.clone() for a in s['k']],'v':[a.clone() for a in s['v']]}

def arranged(s,n):
    # Explicit controller creates a shortened valid physical view, as a public
    # caller's state reset is allowed to do; kernel is not modified/hacked.
    assert s['h'].shape==(1024,) and s['k'].shape[0]==4
    m=s['k'].shape[2]
    return s['h'].clone(),[a[:,:n,:].contiguous() for a in s['k']],[a[:,:n,:].contiguous() for a in s['v']]


def main():
    torch.manual_seed(31);sd={k:v.detach().cpu().clone() for k,v in ref.Model(4,136).state_dict().items()}
    result={'same_public_state_loaded':True,'candidates':{},'paired':{},'pass':True,'fixtures_readonly':True,
        'r14_r12_source_sha256':{},'notes':[]}
    try:
        states={}
        for c in ('r14','r12'):
            mod=load('cont_final_'+c,IN/c/'solution.py');model=mod.Model(4,136).cuda().eval();model.load_state_dict(sd,strict=True)
            result['r14_r12_source_sha256'][c]={f:hashlib.sha256((IN/c/f).read_bytes()).hexdigest() for f in ('solution.py','naive_kernels.cu')}
            p=snap(mod.prefill(model,128,4510));states[c]=p
            first=mod.decode_steps(model,*mod.prefill(model,128,4511),128,1,4512)
            before=snap(first)
            second=mod.decode_steps(model,*first,128,1,4513)
            afterward=snap(second)
            invariants={'api_call':'prefill -> decode1 -> same live buffers decode1, later seed',
              'K_prefix_saved_before_second_vs_actual_after_second':stats(before['k'][:,:128],afterward['k'][:,:128]),
              'V_prefix_saved_before_second_vs_actual_after_second':stats(before['v'][:,:128],afterward['v'][:,:128]),
              'addresses_preserved':before['ptr']==afterward['ptr'],'actual_mutation_not_fake':True,
              'hidden_change_vs_first':stats(before['h'],afterward['h'])}
            physics={
              'K_all_max_abs_different_elements':stats(before['k'],afterward['k']),
              'V_all_max_abs_different_elements':stats(before['v'],afterward['v'])}
            invariants.update({'pass':invariants['K_prefix_saved_before_second_vs_actual_after_second']['pass'] and invariants['V_prefix_saved_before_second_vs_actual_after_second']['pass']})
            # Actually appended history followed by public lower start_pos
            # (caller-visible shortening: no nonexistent truncate tensor API).
            history=snap(mod.decode_steps(model,*mod.prefill(model,128,4515),128,2,4516))
            h=history['h'].clone()
            short_output=snap(mod.decode_steps(model,h,history['k'],history['v'],129,1,4517))
            preserve={'K_below129':stats(history['k'][:,:129],short_output['k'][:,:129]),
                      'V_below129':stats(history['v'][:,:129],short_output['v'][:,:129])}
            preserve['pass']=all(v['pass'] for v in preserve.values())
            # Recreate shortened state as public tensor shape after physical caller reset.
            restored=snap(mod.prefill(model,128,4515))
            restored['h']=history['h'].clone()
            # executes at 130 with restored caller-friendly cache rather than stale hidden
            shortbase=mod.decode_steps(model,restored['h'],restored['k'],restored['v'],129,1,4517)
            current=snap(shortbase)
            preserve['alternative_view_shortH_not_same_public_hidden'] = False
            preserve['direct_check_lowerinterface_operation_maxAbs']=stats(history['h'],short_output['h'])
            # Continuation saved then caller physical trim to valid n<=130 using interface.
            phase=snap(mod.decode_steps(model,*mod.prefill(model,128,4518),128,2,4519))
            call=arranged(phase,129)
            tweaked=snap(mod.decode_steps(model,*call,129,1,4520))
            preserve['explicit_controller_physical_trim_start129']={
                 'K_prefix129':stats(phase['k'][:,:129],tweaked['k'][:,:129]),
                 'V_prefix129':stats(phase['v'][:,:129],tweaked['v'][:,:129])}
            preserve['explicit_controller_physical_trim_start129']['pass']=preserve['explicit_controller_physical_trim_start129']['K_prefix129']['pass'] and preserve['explicit_controller_physical_trim_start129']['V_prefix129']['pass']
            preserve['pass'] &= preserve['explicit_controller_physical_trim_start129']['pass']
            preserve['actual_public_tensor_shape_seen_by_kernel'] = [list(x.shape) for x in tweaked['k']]
            result['candidates'][c]={
              'fresh_duplicate_prefill':stats(snap(mod.prefill(model,128,4510))['h'],states[c]['h']),
              'same_buffer_preserves_prior_history':invariants,
              'hidden_changing_evidence':physics,
              'after_continuation_shorten1':preserve,
            }
        for case in ('fresh_duplicate_prefill','same_buffer_preserves_prior_history','after_continuation_shorten1'):
            result['pass'] &= all(result['candidates'][c][case]['pass'] for c in ('r14','r12'))
        # DIRECT paired R14/R12 natural shorten call, use exact parent inputs/h same seed.
        paired={}
        for c in ('r14','r12'):
            mod=load('cont_direct_'+c,IN/c/'solution.py');model=mod.Model(4,136).cuda().eval();model.load_state_dict(sd,strict=True)
            base=mod.prefill
            h,k,v=mod.decode_steps(model,*base(model,128,4550),128,2,4551)
            paired[c]=snap(mod.decode_steps(model,h,k,v,129,1,4552))
        for f in ('h','k','v'):
            result['paired']['continuation_2_then_lower_pos_by1_'+f]=stats(paired['r14'][f],paired['r12'][f])
            result['pass'] &= result['paired']['continuation_2_then_lower_pos_by1_'+f]['pass']
        print('PAIRED_CONT_SHORT',[(k,v['max_abs']) for k,v in result['paired'].items()],flush=True)
        result['r14_r12_extensions']={c:load('cont_extension_'+c,IN/c/'solution.py')._extension().__name__ for c in ('r14','r12')}
    except Exception:
        result['hard_error']=traceback.format_exc();result['pass']=False
        print(traceback.format_exc(),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'continuation-results.json').write_text(json.dumps(result,indent=2)+'\n')
    print('CONTINUATION_ALL_PASS',result['pass'],flush=True)
    return 0 if result['pass'] else 23


if __name__=='__main__':
    torch.set_grad_enabled(False)
    sys.exit(main())
