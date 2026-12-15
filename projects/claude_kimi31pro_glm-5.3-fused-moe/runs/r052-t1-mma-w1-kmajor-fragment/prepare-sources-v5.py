"""Allow an identical preexisting analyzer, while keeping every content guard and no-overwrite rule."""
from pathlib import Path
import ast

run = Path(__file__).resolve().parent
source = (run / "prepare-sources-v4.py").read_text()
old = "assert not inspector_path.exists()\n"
assert source.count(old) == 1
code = source.replace(old, "")
ast.parse(code)
# The parent analyzer's unittest filename has a different prefix from its CUDA source.
old_name = 'test_t1_mma_w1_compact_partial_probe.py'
new_name = 'test_t1_mma_w1_kmajor_probe.py'
code = code.replace(
    'inspector = inspector.replace("R050", "R052")',
    f'inspector = inspector.replace("R050", "R052")\ninspector = inspector.replace({old_name!r}, {new_name!r})')
# The generated analyzer still has the direct unconditional write. The wrapper
# prevalidates existing content instead of passing an unknown generated blob.
template = (run.parent / "r050-t1-mma-w1-compact-partial/inspect-build-v1.py").read_text()
template = template.replace("t1_packed_mma_w1_compact_partial_probe", "t1_packed_mma_w1_kmajor_probe")
template = template.replace("t1_bf16_mma_w1_compact_v1", "t1_bf16_mma_w1_kmajor_v1")
template = template.replace("R050", "R052")
template = template.replace('"r048-t1-mma-w1-cross-cta-k-split"', '"r050-t1-mma-w1-compact-partial"')
template = template.replace('"sass-unit-v4.txt"', '"sass-unit-v1.txt"')
for kind in ("cuda", "driver", "unit"):
    template = template.replace(f'audit["{kind}_frozen"]', f'audit["frozen"]["{kind}"]')
template = template.replace("audit[key]", 'audit["source_sha256"][key]')
template = template.replace(
    '"only_device_code_intent": "W1 compact equivalent partial address; inherited six-CTA target; K mapping/grid/finish/W2/combine unchanged",',
    '"only_device_code_intent": "W1 K-major tile layout and addressing; compact partial, full K order/finish/W2/combine retained; no cap target because R051 showed its inherited instruction body identical",\n'
    '    "parent_r051_no_cap_source_sha256": audit["parent_r051_cuda_sha256"],\n'
    '    "w1_layout": "[E/1,K/16,N/8,32,4]",\n'
    '    "w2_layout": "[E/1,N/8,K/16,32,4] unchanged",')
ast.parse(template)
if (run / "inspect-build-v1.py").exists():
    assert (run / "inspect-build-v1.py").read_text() == template
exec(compile(code, "prepare-sources-v5.py", "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})
