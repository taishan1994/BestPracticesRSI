"""Own R6 parallel key tiles for DeepSeek NSA, no external traces/solutions.

New attention performs a complete score into shared per row, then V sum with
fixed output-channel ownership. Unlike failed R4 big per-query score table,
this uses 128 threads and 32 selected keys at once, so one tile K,V is reused by
all lane groups. Selection is unchanged R0 and reads the fully causal mean.
"""
# placeholder fixed below
