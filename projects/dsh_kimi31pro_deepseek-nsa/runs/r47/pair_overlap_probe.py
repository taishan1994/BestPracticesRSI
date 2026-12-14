from pathlib import Path
import json, numpy as np

ROOT=Path('/workspace')
# Reuse the already audited D64 mean/select diagnostic, including its exact
# original reference RNG and C++ launch prefix. No attention-forward job here.
source_probe=(ROOT/'runs/r47/coverage_probe.py').read_text(encoding='utf-8')
launcher=source_probe.split('\ndef chosen(',1)[0]
assert 'dstream' not in launcher or False
exec(compile(launcher,'coverage_selector_prefix.py','exec'),globals())

def has_bit(mask,b):
    if b<64:
        return bool((int(mask[0])>>b)&1)
    return bool((int(mask[1])>>(b-64))&1)

prior=json.loads((ROOT/'runs/r47/evidence/coverage.json').read_text())
parent_full={int(x['shape_index']):x['parent_current_full_selected_query_block_pairs'] for x in prior['records']}
out=[]

for i,spec in enumerate(shapes.SHAPES):
    if spec['D']!=64:
        continue
    # Exactly original benchmark setup; no q/k/v alterations.
    reference.B=spec['B'];reference.H=spec['H'];reference.S=spec['S'];reference.D=spec['D']
    arguments=reference.get_init_inputs()
    unused=reference.Model(*arguments).to('cuda').eval()
    dummy=torch.zeros(1,dtype=torch.bfloat16,device='cuda')
    torch.manual_seed(2026)
    q,k,v=[t.to('cuda') for t in reference.get_inputs()]
    assert q.shape==k.shape==v.shape==tuple(spec[x] for x in ['B','H','S','D'])
    B,H,S,D=q.shape
    raw_masks=module.selected_blocks(q,k).cpu().numpy().astype(np.uint64
)
    nb=(S+63)//64
    parent_tot=0
    adjacent_shared=0
    adjacent_equal=0
    adjacent_nonempty=0
    disjoint_shared=0
    disjoint_equal=0
    sliding_denominator=0
    disjoint_denominator=0
    for hb in range(B*H):
        b,h=divmod(hb,H)
        m=raw_masks[b,h]
        full=[]
        for t in range(S):
            selected=tuple(block for block in range(nb) if has_bit(m[t],block) and block*64+63<=t)
            full.append(frozenset(selected))
        own=sum(len(s) for s in full)
        parent_tot+=own
        for t in range(1,S):
            shared=full[t-1].intersection(full[t])
            inter=len(shared)
            adjacent_shared+=inter
            sliding_denominator+=len(full[t-1])+len(full[t])
            if full[t-1] and full[t-1]==full[t]:
                adjacent_equal+=1
                adjacent_nonempty+=1
        for t in range(0,S-1,2):
            shared=full[t].intersection(full[t+1])
            nshared=len(shared)
            disjoint_shared+=nshared
            disjoint_denominator+=len(full[t])+len(full[t+1])
            if full[t] and full[t]==full[t+1]:
                disjoint_equal+=1
    assert parent_tot==parent_full[i],(i,parent_tot,parent_full[i])
    report={
        'shape_index':i,'shape':spec,
        'underlyingsource_R45_SHA256':'6d4e1a9f90c66dbfd3e3134ff3fcce3657ef3d5b7c83a533868a29d0440c7d13',
        'parent_full_selected_q_block_pairs':parent_tot,
        'adjacent_pairs_total':B*H*(S-1),
        'adjacent_shared_fullblock_ids_total_paired':adjacent_shared,
        'adjacent_nonempty_exact_full_selected_set_match_count':adjacent_equal,
        'adjacent_selected_block_pair_denominator':sliding_denominator,
        'adjacent_shared_fraction_of_both_parent_slots':adjacent_shared/sliding_denominator if sliding_denominator else 0,
        'disjoint_nonoverlapping_pairs_total':B*H*(S//2),
        'disjoint_shared_fullblock_ids_total_paired':disjoint_shared,
        'disjoint_nonempty_exact_full_selected_set_match_count':disjoint_equal,
        'disjoint_equal_ratio':disjoint_equal/(B*H*(S//2)),
        'disjoint_shared_fraction_of_both_parent_slots':disjoint_shared/disjoint_denominator if disjoint_denominator else 0,
        'mode_is_content_statistics_ONLY_not_native_timing_or_canonical':True,
        'union_read_not_used_as_authorization':True,
        'full_selected_set_definition':"The query's OWN chosen bit for this block AND block*64+63 <= query t, meaning all64 tokens are physically present and causal. Partial/local blocks that lack a full selected bit are excluded from this reuse class. No joint-global softmax is implied.",
    }
    print(json.dumps(report,ensure_ascii=False))
    out.append(report)

pool={'is_difference_of_only_actual_fullchosen_blockSets':True,
      'upperbound_to_real_optimization':False,
      'no_future_score':True,
      'parent_unchanged':parent_source_sha,
      'note':'If a future kernel exploited any common block, each selected physical key would still require its own complete64D dot for its original private query before that private query m/denom and distinct V-D accumulators update; shared selected-set identity does NOT authorize cross-query m/denom or partial-dim stitching. D128 stays unchanged scalar full-D. Any partial/ineligible group falls back to exact current parent semantics.',
      'results':out}
summary={
 'parent_full_selected_q_block_pairs':sum(r['parent_full_selected_q_block_pairs'] for r in out),
 'disjoint_shared_fullblock_ids_total_paired':sum(r['disjoint_shared_fullblock_ids_total_paired'] for r in out),
 'disjoint_nonempty_exact_full_selected_set_match_count':sum(r['disjoint_nonempty_exact_full_selected_set_match_count'] for r in out),
 'disjoint_nonoverlapping_pairs_total':sum(r['disjoint_nonoverlapping_pairs_total'] for r in out),
 'adjacent_shared_fullblock_ids_total_paired':sum(r['adjacent_shared_fullblock_ids_total_paired'] for r in out),
 'adjacent_nonempty_exact_full_selected_set_match_count':sum(r['adjacent_nonempty_exact_full_selected_set_match_count'] for r in out),
 'adjacent_selected_block_pair_denominator':sum(r['adjacent_selected_block_pair_denominator'] for r in out),
}
summary['disjoint_exact_set_ratio']=summary['disjoint_nonempty_exact_full_selected_set_match_count']/summary['disjoint_nonoverlapping_pairs_total']
summary['adjacent_shared_fraction']=summary['adjacent_shared_fullblock_ids_total_paired']/summary['adjacent_selected_block_pair_denominator']
pool['totals']=summary
(ROOT/'runs/r47/evidence/pair-overlap.json').write_text(json.dumps(pool,indent=2,ensure_ascii=False)+'\n')
print('PAIR_TOTALS',json.dumps(summary,ensure_ascii=False))
print('NO_PROPOSED_ROW_NORMALIZATION_MIXING_OR_FUTURE_SCORE; DIAGNOSTIC_ONLY')
