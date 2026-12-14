# R43 hypothesis: WMMA over 16 real selected keys, one query per warp

## Parent and premise

Start from validated R37 (`cb88a729dad4eafa4d9cb07fbb21e89791c903d6a70a30da28566e8082ae48fb`). **Do not** move to WMMA with incomplete physically-selected entities as the historical R31 query-union velocity model. The actual scoring relationship must remain explicit: for each current query, and every permitted physical key `j`, first produce its own raw complete D=64 or128 inner product using this query, before max/denom and independent output channel V weighted normalization.

Candidate new attention does **NOT** merge different physical keys' D fragments, share a denominator across V-D channels, substitute block mean score for selected key full-D sum, use a faster TF32 route or invoke alternative frameworks. Only `nvcuda::wmma` BF16 M16,N16,K16 with FP32 accumulators is proposed for the *64 genuinely selected causal key block*.

## Why A and B map to independent per-key full D

For every group i=0..15 of a selected 64-token block:

- A (16 keys × 16 embedding dims) is row-major with D stride. A[i*D+d] is **actual physically allowed key K[firstGroup+i, embedding d]**. This maps physical key IDs one-to-one to output rows.
- B (16 dims × 16 copied queries) is column-major with stride16. For d range and column z, `Qdup[d*16+z] = q[t, d]` — every B column repeats **the same current query**, not other queries, and every dimension d appears exactly once. The memory's columns via stride16 refer to physical row d of original embedding.
- A valid instantiation is one M16K16N16 `wmma::matrix_a` row_major BF16 plus `wmma::matrix_b` col_major BF16 to FP32 accumulator.
- mma_sync uses same C accumulator across all D/16 chunks (zero once at start of each actual 16 physical-key group). So for any column z, including 0, C_ij gets sum_d K_(physical key i,d)×Q_q(d). **Accumulating all D chunks eliminates any16-dim‑only score problem.** The physical remainder of B repeated private q leaves C `  i*16+z unaffected by z choice.
- Store_matrix_sync row-major to scoreBuff[256] stride16 then mirrored Warp. `scoreBuff[i*16]` is therefore **that physical key i's completed entire ** raw 64/128 D q·k of current query. It is NOT the mean of physical blocks, NOT qmean dot (BT.reduce mean), NOT different-key D partial combined into that row.

Every row gets a private `score*rsqrt(D)` (parent round sqrtD); m,nm, old denom c and new score e follow exact R37 `c=denom==0?0:expf(m-nm),e=expf(s-nm)` and `denom=c*denom+e`. Do these separately for each real key i. The current q acc[2r] and acc[2r+1] remain independent accumulator pair for that row's `vp` at the corresponding physical key normalized same `pexp eval[j]`, *not group-pool norm. Do not just use the j group's maximum before sum D or divide every V channel by a shared different row denom. Underlying V read base is selected current group's first actual `vp`, offset physical i*D plus R block r*64 +2*l and components 0/1. All j must first complete D evaluation before the corresponding V update.

Each group pointer advances by `16*D` **only after all 16 keys have valid individual full 64/128 D scores and same‑row independently (per D) weighted V state update**, not before reading the group's V rows. Next selected block begins at its computed `first` anew; no inter-block mixing/carryover other than this current row online-softmax accumulator/m and denominator already computed from actual allowed key's full result.

## Branch authorization

GPU branch is allowed **only** when `selected && (end-first)==64` and `b*64+63<=t`. For chosen=1/top8 means front cap id R34-specific proportions: `first=b*64` selected, `end=min(b*64+64,t+1)`, only true full 64 permitted actual key set. In that case zero padding isn't required; every A row represents current actual allowed K byte vector--not future i,t padding and no artificial causal bits. Selection/source rank (importance, block-index tie increasingly higher index) and true partial causal mean n unchanged.
For tail/local-only (`selected==false`) and `end-first<64`, execute **existing exact R37 per-key reduction/normalization**, no padded K[future>t] anywhere. No batch 16 path may speculate by using the mere length of a bit union as permission of selected block. Top8 flag `selected` selects source of first same as R34, tail flags cannot synthesize selected group in a local-only semimask.

For each block, retain existing `remaining[]=chosen|local_lo|local_hi`, but avoid repeating `__ffsll` shifts inside selected/causal partial basic loops. Search top8 globally ex-index implies selected flag exactly R37 relationship; local-only previous max(t‑63,b64) preserved **without** using WMMA. All allowed j pointers remain K/V descriptor() at b/first of current row. *** No stage virt mask to allow earlier than legit K data and no race across block iteration.*** `Qdup` build once per warp for a single t, synchronised before every group read. One temporary score buffer per warp/group, written before any lanes consume; __syncwarp before global score read and after to prevent obsolete group C causing next iteration contamination. Fill_fragment / read loader data portable types exactly (bf alias to __nv_bfloat16 parent).

## Cost rationale, not proof

Hypothesis: m16n16k16 operations may produce many full‑key D dots with fewer warp shuffles than scalar per实体 full64/chunk-loop. It could nevertheless regress by Qdup compiler/loading overhead and lane fragment bookkeeping/shared-memory traffic. R31 was symptomatic of a different larger multiquery union ownership/unnormalized partial state design and can't substitute validation in this narrower layout model. No claim benchmark or canonical PASS/performance/leaders is forthcoming.

Only two files will be authored: new `kernels/deepseek_nsa/candidates/r43-mma-keybatch/solution.py` and this `runs/r43/diagnosis-before.md`. **No GPU jobs or evaluator rewrite** will be issued in this delegated source design step. Lead must actually build/test first; full original canonical can only be contemplated after native improvement and matching source identity/context memory cleanup, and external `<0.072ms` target stays unfinished.
