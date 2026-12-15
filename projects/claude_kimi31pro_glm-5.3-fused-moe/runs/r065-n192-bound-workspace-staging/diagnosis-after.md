# R065 / H38: direct forward completed; observation lost before saving

The launcher used the required GPU UUID and frozen N192 SO, explicitly supplied the independently
poisoned workspace to `solution._ext.forward`, completed synchronization and printed AFTER once.
It then attempted `cursor = xg_bytes + hidden_bytes + down_bytes` before those variables were
defined; they're defined below the inserted metadata block. The resulting NameError precedes every
stage clone/file write and reference checker call. No route metadata or BF16 bit files were saved.
Consequently no stage count, finite-output result or numeric explanation is admitted for this run.
It must not be portrayed as a successful staging control or a new N192 numeric score.

The raw failed host traceback, exit 1 and driver remain unchanged. No timing occurred, and there
is no candidate promotion, cache-wrapper correctness admission, memcheck, native54, score or C011.
A separately preregistered R066 is allowed only to repair the simple staging driver and perform
one direct-SO forward, retaining outputs before any optional host check. It is not a performance
rerun. The CUDA source/object, reference, evaluator, timing protocol and official trajectory stay
unchanged. No lock deletion, external traces or commit/push. `knowledge_uses=[]`.
