"""Use the repository root for both unit write and unit hash; preverify existing source/frozen identity."""
from pathlib import Path
import ast
import hashlib

run = Path(__file__).resolve().parent
source = (run / "prepare-sources-v1.py").read_text()
old = "project / canonical[key]"
new = '(root if key == "unit" else project) / canonical[key]'
assert source.count(old) == 2
code = source.replace(old, new)
ast.parse(code)
canonical = {"cuda": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.cu",
             "driver": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.py",
             "unit": "tests/test_t1_mma_w1_kmajor_probe.py"}
frozen = {"cuda": "cuda-source-v1.cu", "driver": "driver-source-v1.py", "unit": "unit-source-v1.py"}
project = run.parents[1]
root = project.parents[1]
for key in canonical:
    target = (root if key == "unit" else project) / canonical[key]
    ice = run / frozen[key]
    assert target.is_file() and ice.is_file(), (target, ice)
    assert target.read_bytes() == ice.read_bytes(), key
exec(compile(code, "prepare-sources-v4.py", "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})
