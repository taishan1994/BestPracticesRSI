"""Derive a narrowly corrected R058 host parser; preserve failed v2 and the object."""
from pathlib import Path
import ast


run = Path(__file__).resolve().parent
source = (run / 'verify-synchronization-paths-v2.py').read_text()
old = """def operation(line):
    value = re.sub(r'^\\s*/\\*[0-9a-f]+\\*/\\s*', '', line).split(';', 1)[0].strip()
    if value.startswith('@'):
        value = value.split(maxsplit=1)[1]
    return value.split(maxsplit=1)[0]
"""
new = """def statement(line):
    value = re.sub(r'^\\s*/\\*[0-9a-f]+\\*/\\s*', '', line).split(';', 1)[0].strip()
    if value.startswith('@'):
        value = value.split(maxsplit=1)[1]
    return ' '.join(value.split())


def operation(line):
    return statement(line).split(maxsplit=1)[0]
"""
assert source.count(old) == 1
source = source.replace(old, new)
old = """expected_ops = ['BSSY', 'MOV', 'MOV', 'MOV', 'WARPSYNC.COLLECTIVE.ALL',
                'SHF.L.U32', 'LOP3.LUT', 'BAR.SYNC.DEFER_BLOCKING',
                'SHF.R.U32', 'ENDCOLLECTIVE', 'BSYNC', 'BRA']
"""
new = """expected_ops = ['BSSY', 'CS2R', 'MOV', 'WARPSYNC.COLLECTIVE.ALL',
                'SHF.L.U32', 'LOP3.LUT', 'BAR.SYNC.DEFER_BLOCKING',
                'SHF.R.U32', 'ENDCOLLECTIVE', 'BSYNC', 'BRA']
"""
assert source.count(old) == 1
source = source.replace(old, new)
old = """    assert [operation(row) for row in rows] == expected_ops, (hex(source), [operation(row) for row in rows])
    ret = int(re.search(r'0x([0-9a-f]+)\\s*;', rows[-1]).group(1), 16)
"""
new = """    assert [operation(row) for row in rows] == expected_ops, (hex(source), [operation(row) for row in rows])
    assert len(rows) == len(expected_ops)
    assert statement(rows[0]) == f'BSSY B0, {hex(target + 0xa0)}'
    assert statement(rows[1]) == 'CS2R R2, SRZ'
    assert statement(rows[2]) == 'MOV R0, 0xffffffff'
    assert statement(rows[3]) == f'WARPSYNC.COLLECTIVE.ALL {hex(target + 0x90)}'
    assert statement(rows[4]) == 'SHF.L.U32 R2, R2, 0x10, RZ'
    assert statement(rows[5]) == 'LOP3.LUT R2, R2, 0xf, R3, 0xf8, !PT'
    assert statement(rows[6]) == 'BAR.SYNC.DEFER_BLOCKING R2, R2'
    assert statement(rows[7]) == 'SHF.R.U32 R2, R2, 0x10, RZ'
    assert statement(rows[8]) == 'ENDCOLLECTIVE'
    assert statement(rows[9]) == 'BSYNC B0'
    assert statement(instructions[source]) == f'BRA.DIV UR4, {hex(target)}'
    assert operation(instructions[source + 0x10]) == 'BAR.SYNC.DEFER_BLOCKING'
    ret = int(re.search(r'0x([0-9a-f]+)\\s*;', rows[-1]).group(1), 16)
"""
assert source.count(old) == 1
source = source.replace(old, new)
old = """'no_global_fence_wait_or_early_exit_in_div_slow_paths': True,
"""
new = """'no_global_fence_wait_or_early_exit_in_div_slow_paths': True,
    'cs2r_zero_pair_and_full_mask_operands_match_exactly': True,
    'every_div_returns_to_its_supported_next_cta_barrier': True,
"""
assert source.count(old) == 1
source = source.replace(old, new)
source = source.replace("'synchronization-result-v2.json'", "'synchronization-result-v3.json'")
source = source.replace('Host-only R058 grid protocol review',
                        'Host-only R058 exact-operand grid protocol review')
output = run / 'verify-synchronization-paths-v3.py'
assert not output.exists(), 'Do not overwrite an existing parser version'
output.write_text(source)
ast.parse(source, filename=str(output))
print(output)
