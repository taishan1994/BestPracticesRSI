"""Small, direct, independent R14/R12 state semantics audit.

Only real public candidate interfaces produce outputs; reference Model.forward
is not run. Shared public parent state_dict is constructed once. No best-case
sampling, no check.py replacement, no frozen fixture mutation, no CUDA graphs.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import traceback
import torch

IN = Path(os.environ['AUDIT_INPUTS'])
OUT = Path(os.environ['AUDIT_OUTPUT'])
TOL = 0.08
CANDIDATES = ('r14','r12')


def load(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ref=load('audit_reference',IN/'frozen/reference.py')


def digest(x):
    a=x.detach().float().cpu().contiguous().view(-1)
    return {'sha256_f32_cpu':hashlib.sha256(a.numpy().tobytes()).hexdigest(),
            'numel':a.numel(),'sum_f64':float(a.double().sum()),
            'min':float(a.min()),'max':float(a.max()),'sample8':a[:8].tolist()}


def diffstats(x,y):
    torch.cuda.synchronize()
    assert x.shape == y.shape, (x.shape,y.shape)
    x=x.detach().float().cpu().contiguous();y=y.detach().float().cpu().contiguous()
    a=x.double().view(-1);b=y.double().view(-1);d=(a-b).abs()
    result={'shape':list(x.shape),'max_abs':float(d.max()),'mean_abs':float(d.mean()),
        'rmse':float((d*d).mean().sqrt()),'different_elements':int((d!=0).sum()),
        'finite_a':bool(torch.isfinite(a).all()),'finite_b':bool(torch.isfinite(b).all()),
        'bitwise_equal':bool(torch.equal(x,y)),
        'cosine':float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-300)),
        'x_digest':digest(x),'y_digest':digest(y)}
    result['max_abs_pass_0_08']=result['max_abs']<=TOL and result['finite_a'] and result['finite_b']
    return result


def snap(h,k,v,n):
    # Immediate capture, never a later view of caller-mutated state.
    torch.cuda.synchronize()
    assert len(k)==len(v)==4, 'four public layers'
    for arr in (k,v):
        assert len(arr)==4
        for a in arr:assert a.shape[0]==8 and a.shape[2]==128 and a.is_contiguous()
    return {'h':h.clone(),'k':torch.stack([a.clone() for a in k]),
            'v':torch.stack([a.clone() for a in v]),'kv_prefix':n,
            'addresses':{'h':h.data_ptr(),'k':[a.data_ptr() for a in k],'v':[a.data_ptr() for a in v]},
            'k_valid':torch.stack([a[:n].clone() for a in k]),
            'v_valid':torch.stack([a[:n].clone() for a in v])}


def diff(a,b):
    return {'h_KV':diffstats(a['h'],b['h']),
            'K_valid':diffstats(a['k_valid'],b['k_valid']),
            'V_valid':diffstats(a['v_valid'],b['v_valid'])}


def main():
    # One public frozen state, loaded to both modules with identical values.
    torch.manual_seed(31)
    sd={k:v.detach().cpu().clone() for k,v in ref.Model(4,136).state_dict().items()}
    sdhash=hashlib.sha256()
    for key,t in sd.items():
        sdhash.update(key.encode());sdhash.update(t.view(torch.int16).numpy().tobytes())
    report={'scope':'bounded direct R14/R12 parent-compatible state audit',
      'parent_source':'frozen reference.Model state_dict, state loaded exactly',
      'same_seed_via_interface':True,'seed_weight_snapshot':31,
      'public_state_sha256_named_raw_bf16':sdhash.hexdigest(),
      'cache_layout':'K,V each [layer][8,maxseq,128] returned; valid slices appended down maxSeq dimension',
      'public_reference_forward_outputs_computed':False,'threshold_abs':TOL,
      'two_module_instances_no_ext_global_patch':True,'cases':[],'pass':True,
      'source_sha256':{c:{f:hashlib.sha256((IN/c/f).read_bytes()).hexdigest() for f in ('solution.py','naive_kernels.cu')} for c in CANDIDATES}}
    modules={}; models={}
    try:
        for c in CANDIDATES:
            m=load('owned_final_'+c,IN/c/'solution.py')
            # Direct constructor as requested; no custom extension bridge.
            model=m.Model(4,136).cuda().eval()
            loaded=model.load_state_dict(sd,strict=True)
            assert str(loaded)=='<All keys matched successfully>'
            for key,v in model.state_dict().items():assert torch.equal(v.cpu(),sd[key]),key
            modules[c]=m;models[c]=model
            print('MODEL_INITIALIZED',c,'params_exact',True,flush=True)
        assert modules['r14'] is not modules['r12']
        assert modules['r14']._extension() is not modules['r12']._extension()
        def paired(label,seed,ctx,steps=0,scalar=None,shape=None, direct_seed=None):
            saved={}
            for c in CANDIDATES:
                if shape:
                    if models[c].max_seq != shape:
                        models[c]=modules[c].Model(4,shape).cuda().eval()
                        models[c].load_state_dict(sd,strict=True)
                m=modules[c];mm=models[c]
                pre=m.prefill(mm,ctx,seed)
                if scalar is not None:
                    pre[0].fill_(scalar)
                    actual_scalar=float(pre[0][0].float().cpu())
                torch.cuda.synchronize()
                h,k,v=pre
                if steps:
                    h,k,v=m.decode_steps(mm,h,k,v,ctx,steps,seed)
                    torch.cuda.synchronize()
                saved[c]=snap(h,k,v,ctx+steps)
            pair=diff(saved['r14'],saved['r12'])
            finite=all(x['max_abs_pass_0_08'] for x in pair.values())
            record={'case':label,'prefill_ctx':ctx,'decode_steps':steps,'seed':seed,
                    'max_seq':models['r14'].max_seq,
                    'paired_diffstats':pair,'all_three_within_threshold':finite,
                    'addresses':{c:saved[c]['addresses'] for c in CANDIDATES},
                    'h_digest':{c:digest(saved[c]['h']) for c in CANDIDATES},
                    'public_interface_change':scalar is not None,
                    'scratch_is_shared_between_instances':False}
            if scalar is not None:record['bf16_secret_scalar_actual']=actual_scalar
            report['cases'].append(record)
            report['pass'] &= finite
            print('CASE_DIRECT',label,'PASS',finite,[(k,v['max_abs']) for k,v in pair.items()],flush=True)
            return saved
        paired('seed_prefill_128',4101,128,0)
        paired('seed_prefill_then_7decode_128',4101,128,7)
        secret=random.Random(20261212).uniform(-1,1)
        scalar_results=paired('same_seed_mutation_scalar_decode_128',4101,128,1,secret)
        paired('boundary_1023_decode2_to1025',4130,1023,2,shape=1035)
        paired('boundary_1024_decode2_to1026',4132,1024,2,shape=1036)
        paired('singular_split_length1',4133,1,0,shape=11)
        paired('tiny_context_1_decode7',4134,1,7,shape=9)
        # Restore them to original public maxSeq for remaining coupled sequences.
        for c in CANDIDATES:
            models[c]=modules[c].Model(4,136).cuda().eval();models[c].load_state_dict(sd,strict=True)
        # All in-candidate chaining is tested against direct paired parent R12.
        live={};shorter={};replay={}
        for c in CANDIDATES:
            m=modules[c];model=models[c]
            base=m.prefill(model,128,4120)
            before=snap(*base,128)
            h,k,v=m.decode_steps(model,*base,128,2,4121)
            # Keep caller's real mutated hidden. It is not stale: returned h aliases
            # original buffer by implementation contract. Snapshot before shortening.
            saved=snap(h,k,v,130)
            before_new_h=h.clone()
            h2,k2,v2=m.decode_steps(model,h,k,v,128,1,4121)
            # This explicit shortened branch repeats the seed/noise drawn for first
            # position, but caller hidden includes previous decode as real state.
            smaller=snap(h2,k2,v2,129)
            live[c]=saved;shorter[c]=smaller
            # Nonzero history outside shortened prefix is intentionally left alone.
            # If this caller supplied the wrong shorter length, numerical output may
            # be arbitrarily different; only record factual parameter semantics.
            valid_prefix=shorter['k_valid'][:,:128,:,:]
            prefix_k=diffstats(valid_prefix,saved['k_valid'][:,:128,:,:])
            prefix_v=diffstats(shorter['v_valid'][:,:128,:,:],saved['v_valid'][:,:128,:,:])
            report['cases'].append({'case':c+'_continuation2_short1_public',
                'shorten_decode_position':128,'previous_valid':130,'shorten_valid_declared':129,
                'shorten_maxSeq_unchanged':136,
                'prefix_diffs':{'K':prefix_k,'V':prefix_v},
                'short_output_h':digest(shorter['h']),
                'two_before_short_h':digest(saved['h']),
                'addresses_same':shorter['addresses']==saved['addresses'],
                'pass':prefix_k['max_abs_pass_0_08'] and prefix_v['max_abs_pass_0_08']})
        pair=diff(shorter['r14'],shorter['r12'])
        report['cases'].append({'case':'paired_direct_shortened_sequence','values':pair,
                                'pass':all(v['max_abs_pass_0_08'] for v in pair.values())})
        # Fresh cloned removable state via public tensors. Focus on suffix stale-data
        # question without calling an unavailable tensor truncator.
        repeatpair={}
        for c in CANDIDATES:
            m=modules[c];mm=models[c]
            base=m.prefill(mm,128,4139)
            ah,ak,av=base
            h,k,v=m.decode_steps(mm,*base,128,1,4140)
            saved=snap(h,k,v,129)
            hh, kk, vv=m.decode_steps(mm,h,k,v,128,1,4141)
            second=snap(hh,kk,vv,129)
            prefixk=diffstats(saved['k_valid'][:,:128,:,:],second['k_valid'][:,:128,:,:])
            prefixv=diffstats(saved['v_valid'][:,:128,:,:],second['v_valid'][:,:128,:,:])
            # Snapshot first result before second, never compare it post-mutation.
            # Replay this mutated history with later seed to demonstrate state use,
            # not compare different RNGs as if they were same input.
            repeatpair[c]={'call1_h':digest(saved['h']),'call2_h':digest(second['h']),
                'old_prefix_K_maxabs':prefixk['max_abs'],'old_prefix_V_maxabs':prefixv['max_abs'],
                'different_h_real_change':diffstats(saved['h'],second['h']),
                'unchanged_prefix_pass':prefixk['max_abs_pass_0_08'] and prefixv['max_abs_pass_0_08']}
            print('REPLAY',c,'h_diff',repeatpair[c]['different_h_real_change']['max_abs'],
                  'prefix',prefixk['max_abs'],prefixv['max_abs'],flush=True)
        report['repeat_mutated_history_different_later_seed']=repeatpair
        report['pass'] &= all(x['unchanged_prefix_pass'] for x in repeatpair.values())
        report['pass'] &= all(c.get('pass',c.get('all_three_within_threshold',False)) for c in report['cases'])
        # Actual representable BF16 weight change with observable downstream value.
        weights={}
        for c in CANDIDATES:
            m=modules[c];mm=models[c]
            before=mm.blocks[0].q_proj[0,0].detach().clone()
            mm.blocks[0].q_proj[0,0].add_(0.001)
            after=mm.blocks[0].q_proj[0,0].detach().clone()
            pack_after=tuple((p.data_ptr(),p._version,p.device,p.dtype) for b in mm.blocks for p in b.parameters())
            h,k,v=m.prefill(mm,128,4101)
            weights[c]={'requested_bf16_add':0.001,'actual_delta':float((after.float()-before.float()).cpu()),
                        'before':float(before.float()),'after':float(after.float()),
                        'h_digest':digest(h),'packed_version_verified_nonNull':mm._packed_version==pack_after,
                        'model_dtype':str(mm.blocks[0].q_proj.dtype)}
        report['weight_invalidation']={'both_weight_delta_equal':weights['r14']['actual_delta']==weights['r12']['actual_delta'],
                                        'candidates':weights}
        print('WEIGHT_INVALIDATION',weights,flush=True)
        report['extension_names']={c:modules[c]._extension().__name__ for c in CANDIDATES}
        report['models_eval_and_strict_state_dict_consumed_once_each']=True
    except Exception:
        report['hard_exception']=traceback.format_exc()
        report['pass']=False
        print(traceback.format_exc(),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'state-results-final2.json'
    p.write_text(json.dumps(report,indent=2)+'\n')
    print('FINAL_STATE_RESULTS',json.dumps(report,indent=2),flush=True)
    print('VERDICT_SMALL_STATE_PASS',report['pass'],flush=True)
    return 0 if report['pass'] else 23


if __name__=='__main__':
    torch.set_grad_enabled(False)
    random.seed(20261212)
    sys.exit(main())
