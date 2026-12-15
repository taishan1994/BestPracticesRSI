"""Derive the R058 Dashboard closer while checking only intended substitutions."""
from pathlib import Path
import ast


run = Path(__file__).resolve().parent
source_path = run.parent / 'r056-t1-mma-cooperative-full-w1/close-r056-v1.py'
text = source_path.read_text()
for old, new in (
        ('R056', 'R058'), ('r056', 'r058'),
        ('round-056-t1-mma-cooperative-full-w1-01',
         'round-058-t1-mma-cooperative-w2-grid-lifetime-01'),
        ("'round': 56", "'round': 58")):
    assert old in text, old
    text = text.replace(old, new)
assert 'round-056' not in text and "'round': 56" not in text
output = run / 'close-r058-v1.py'
assert not output.exists()
output.write_text(text)
ast.parse(text, filename=str(output))
print(output)
