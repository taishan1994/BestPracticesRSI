"""Resume the exact v2 source preparation, correcting a host-only literal name check."""
from pathlib import Path
import ast

run = Path(__file__).resolve().parent
source = (run / "prepare-sources-v2.py").read_text()
old = 'assert \'os.environ.get("R052_TEST_BUILD_DIR"\' in code'
assert source.count(old) == 1
code = source.replace(old, "")
ast.parse(code)
exec(compile(code, "prepare-sources-v3.py", "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})
