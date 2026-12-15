"""Prepare R052 from the frozen inputs, with direct target/content prevalidation and no nested wrappers."""
from pathlib import Path
import ast
import hashlib


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
source = (run / "prepare-sources-v1.py").read_text()
assert source.count("project / canonical[key]") == 2
code = source.replace("project / canonical[key]", '(root if key == "unit" else project) / canonical[key]')
assert code.count("assert not inspector_path.exists()\n") == 1
code = code.replace("assert not inspector_path.exists()\n", "")
inject = 'inspector = inspector.replace("test_t1_mma_w1_compact_partial_probe.py", "test_t1_mma_w1_kmajor_probe.py")\n'
old = 'inspector = inspector.replace("R050", "R052")\n'
assert code.count(old) == 1
code = code.replace(old, old + inject)
ast.parse(code)
for path, content in {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}.items():
    target = root if path == "unit" else project
    relative = {"cuda": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.cu",
                "driver": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.py",
                "unit": "tests/test_t1_mma_w1_kmajor_probe.py"}[path]
    assert (target / relative).read_bytes() == (run / content).read_bytes(), path
assert "root / \"tests/test_t1_mma_w1_kmajor_probe.py\"" in code
inspector = (run / "inspect-build-v1.py").read_text()
ast.parse(inspector)
assert "root / \"tests/test_t1_mma_w1_kmajor_probe.py\"" in inspector
exec(compile(code, str(Path(__file__).resolve()), "exec"),
     {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})
