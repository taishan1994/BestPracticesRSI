# Graph R4 comparison audit (development, GPU5)

The original `check.py` passes on the exact graph wrapper and unchanged mathematical R2 `.cu` code. In a separate independent comparison (both ordinary R2 and graph R4 run on physical GPU5 with freshly created internal K/V state) the following measured hidden deltas were printed and assert-bound:

- `first_decode {"max_abs":0.0,"mean_abs":0.0}`
- `prefill_reset_new_buffers {"hidden":{"max_abs":0.0,"mean_abs":0.0},"old_decode_repeat":{"max_abs":0.0,"mean_abs":0.0}}`
- `two_consecutive_calls {"max_abs":0.0,"mean_abs":0.0}`

This demonstrates that the graph slot overwrite and continued-caller-state handling match the direct sequence for the exercised case (C128, intermediate C131, three BF16 GPU steps). It is not the whole authorized score and it is not proof of raw type or device mutation at every context threshold. No grader/reference edits are allowed.

## Performance is not promoted

The independent original benchmark of graph replay nevertheless yields much slower first contexts than R2: 1056.741 and 923.496 tok/s at 2k/8k vs parent's 2549.705 and 2215.651. At 32k, graph=698.152, parent=1641.226. Math correctness and state consistency cannot be translated into a speedup. Final ctx128k pending at time of the first state-audit report.

This remains an **in-run negative-gain observation**, not leaderboard position or globally accepted classification. More real input/source-address/rounderchecks and source/clock bindings remain requirements before publishing any best-current candidate.
