"""Fix only the unit target root; retain the failed v1 helper and all byte-identical source guards."""
from pathlib import Path
import ast

run = Path(__file__).resolve().parent
source = (run / "prepare-sources-v1.py").read_text()
old = "    resume_guard(project / canonical[key], {\"cuda\": cuda, \"driver\": driver, \"unit\": unit}[key])"
new = "    resume_guard((root if key == \"unit\" else project) / canonical[key], {\"cuda\": cuda, \"driver\": driver, \"unit\": unit}[key])"
assert source.count(old) == 1
code = source.replace(old, new)
assert 'root / "tests/test_t1_mma_w1_compact_partial_probe.py"' in code
assert 'os.environ.get("R052_TEST_BUILD_DIR"' in code
ast.parse(code)
exec(compile(code, "prepare-sources-v2.py", "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})
