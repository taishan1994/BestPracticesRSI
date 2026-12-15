"""Generate the actual R059 failure closer from the validated parent template."""
from pathlib import Path
import ast

run = Path(__file__).resolve().parent
text = (run.parent / 'r058-t1-mma-cooperative-w2-grid-lifetime/close-r058-v1.py').read_text()
for old, new in (
        ('R058', 'R059'),
        ('round-058-t1-mma-cooperative-w2-grid-lifetime-01',
         'round-059-t1-mma-parallel-epilogue-01'),
        ('r058', 'r059'), ("'round': 58", "'round': 59")):
    assert old in text, old
    text = text.replace(old, new)
assert "'warnings_for_r059': own_warnings" in text
assert "'r059_warning_count': len(own_warnings)" in text
assert "'round': 59" in text and "'round': 58" not in text
ast.parse(text, filename='close-r059-v1.py')
output = run / 'close-r059-v1.py'
assert not output.exists()
output.write_text(text)
print('Generated close-r059-v1.py; no registration, export or trajectory mutation has run')
