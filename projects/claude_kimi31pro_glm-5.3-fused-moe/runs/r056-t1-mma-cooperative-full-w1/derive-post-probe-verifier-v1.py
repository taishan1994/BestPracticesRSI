"""Derive the R056 post-probe verifier from the already verified R055 host-only verifier."""
from pathlib import Path
import ast
import difflib


run = Path(__file__).resolve().parent
source = (run.parent / 'r055-t1-mma-cooperative-phases/verify-probe-v1.py').read_text()
target = run / 'verify-probe-v1.py'
assert not target.exists()
replacements = [
    ('Independently recompute R055 H20', 'Independently recompute R056 H20'),
    ('source-audit-v2.json', 'source-audit-v1.json'),
    ('mma8cooperativephases', 'mma8coopfullw1'),
    ('t1_packed_mma_cooperative_phases_probe', 't1_packed_mma_cooperative_full_w1_probe'),
    ('t1_bf16_mma_cooperative_phases_v1', 't1_bf16_mma_cooperative_full_w1_v1'),
    ('physical_grid"] == [576, 1, 1]', 'physical_grid"] == [1128, 1, 1]'),
    ('sass-unit-v2.txt', 'sass-unit-v1.txt'),
    ('"round": 55', '"round": 56'),
    ('"H27 single cooperative four-phase kernel with three real grid-wide boundaries"',
     '"H28 1128 resident CTAs cover all 1152 original W1 virtual tiles in one real cooperative kernel"'),
]
for old, new in replacements:
    assert old in source, old
    source = source.replace(old, new)
old = '''assert static["passed"] is True and static["forward_calls"] == 0
records = raw["correctness_records"]'''
new = '''assert static["passed"] is True and static["forward_calls"] == 0
assert static["resources_api"]["num_regs"] == 40
assert static["resources_api"]["theoretical_max_active_blocks_per_sm"] == 6
assert static["resources_api"]["cooperative_grid_blocks"] == 1128
assert static["resources_api"]["cooperative_grid_fits"] == 1
assert len(static["grid_membar_instructions"]) == 3
assert static["gates"]["additional_div_paths_do_not_introduce_grid_boundaries_or_early_exit"]
correction = json.loads((run / "static-parser-correction-v1.json").read_text())
assert correction["passed"] and correction["source_and_cuda_object_unchanged"]
records = raw["correctness_records"]'''
assert source.count(old) == 1
source = source.replace(old, new)
ast.parse(source, filename=str(target))
target.write_text(source)
print(''.join(difflib.unified_diff((run.parent / 'r055-t1-mma-cooperative-phases/verify-probe-v1.py').read_text().splitlines(True),
                                   source.splitlines(True), fromfile='r055-verifier', tofile='r056-verifier')))
