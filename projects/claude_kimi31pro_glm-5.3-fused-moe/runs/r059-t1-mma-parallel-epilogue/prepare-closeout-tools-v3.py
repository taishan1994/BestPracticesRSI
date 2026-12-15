"""Prepare result-driven R059 evidence/dashboard helpers; never execute H20 here."""
from pathlib import Path
import ast


run = Path(__file__).resolve().parent
parent = run.parent / 'r058-t1-mma-cooperative-w2-grid-lifetime'
text = (parent / 'generate-evidence-v1.py').read_text()
for old, new in (
        ('R058', 'R059'), ("'round': 58", "'round': 59"),
        ('source-audit-v3.json', 'source-audit-v2.json'),
        ('compile-resource-v2.json', 'compile-resource-v1.json'),
        ('synchronization-result-v5.json', 'synchronization-result-v1.json'),
        ('round-058-t1-mma-cooperative-w2-grid-lifetime-01',
         'round-059-t1-mma-parallel-epilogue-01'),
        ('r057-t1-mma-cooperative-balanced-w2', 'r058-t1-mma-cooperative-w2-grid-lifetime')):
    assert old in text, old
    text = text.replace(old, new)
text = text.replace("assert not parent['passed'] and parent['parent']['files_revalidated'] == 64",
                    "assert not parent['passed'] and parent['parent']['files_revalidated'] == 53\nassert len(parent['files']) == 101")
start = text.index("for name, status in (('inspect-build-v1.log', 1)")
end = text.index("parent_path =", start)
text = text[:start] + """for name, status in (('prepare-r059-v2.log', 0), ('prepare-unit-v2.log', 1),
                     ('prepare-unit-v3.log', 0), ('prepare-validation-tools-v1.log', 0),
                     ('prepare-closeout-tools-v1.log', 1),
                     ('prepare-closeout-tools-v2.log', 1), ('prepare-closeout-tools-v3.log', 0),
                     ('inspect-build-v1.log', 0),
                     ('verify-synchronization-paths-v1.log', 0), ('unit-v1.log', 0),
                     ('record-unit-v1.log', 0), ('probe-v1.log', 0 if raw['passed'] else 1),
                     ('verify-probe-v1.log', 0)):
    assert load(name + '.launcher.json')['exit_code'] == status, name
""" + text[end:]
old_decision_start = text.index("    'decision': (")
old_decision_end = text.index("    'parent':", old_decision_start)
text = text[:old_decision_start] + """    'decision': ('H31 parallel finish/combine T=1 passed the preregistered joint H20 gate; only production/native validation may start, not an official point.'
                 if raw['passed'] else
                 'H31 parallel finish/combine T=1 failed admission. Actual numeric/timing outcomes and all host preparation failures retained; no production candidate or official point.'),
""" + text[old_decision_end:]
start = text.index("    'retained_host_and_unit_failures': {")
end = text.index("    'candidate_created': False,", start)
text = text[:start] + """    'retained_host_and_unit_failures': {
        'preparation_v1_unterminated_metadata_literal_before_source_creation': True,
        'preparation_v1_bytes_write_text_error_after_unexecuted_canonical_source_creation': True,
        'unexecuted_unit_stale_variant_repaired_before_build': True,
        'checker_parent_audit_path_repaired_before_build': True,
        'unit_v2_helper_count_assertion_after_unit_freeze_retained': True,
        'completed_no_skip_unit_had_no_failure': True,
        'no_failed_log_or_frozen_v1_source_overwritten': True},
""" + text[end:]
text = text.replace("    'inventory_scope': 'All ordinary R059 files at this checkpoint: actual SM120 objects/SASS/resources, frozen source revisions, failed inspections/import/unit attempts, successful unit, raw H20 samples and independent timed-object verification. Excludes live generator log/sidecar, this manifest and bytecode caches.',",
                    "    'inventory_scope': 'All ordinary R059 files at this checkpoint: actual SM120 objects/SASS/resources, frozen sources and host preparation repairs, successful no-skip unit, raw H20 samples and independent timed-object verification. Excludes live generator log/sidecar, this manifest and bytecode caches.',")
assert 'H30 balanced-W2' not in text and "'round': 58" not in text
ast.parse(text, filename='generate-evidence-v1.py')
(run / 'generate-evidence-v1.py').write_text(text)

text = (parent / 'close-r058-v1.py').read_text()
for old, new in (
        ('R058', 'R059'), ('r058', 'r059'),
        ('round-059-t1-mma-cooperative-w2-grid-lifetime-01',
         'round-059-t1-mma-parallel-epilogue-01'),
        ("'round': 58", "'round': 59")):
    assert old in text, old
    text = text.replace(old, new)
assert "'warnings_for_r059': own_warnings" in text
assert "'r059_warning_count': len(own_warnings)" in text
ast.parse(text, filename='close-r059-v1.py')
(run / 'close-r059-v1.py').write_text(text)
ast.parse(Path(__file__).read_text(), filename=__file__)
print('Prepared R059 evidence and closers without executing a probe, registering or changing Dashboard')
