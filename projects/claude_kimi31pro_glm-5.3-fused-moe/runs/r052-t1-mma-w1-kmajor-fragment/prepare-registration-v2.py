"""Fix project-relative canonical evidence paths after the immutable manifest was written; no kernel/protocol change."""
from pathlib import Path
import ast

run = Path(__file__).resolve().parent
source = (run / "prepare-registration-v1.py").read_text()
old = "record = {"
new = """canonical_evidence = [
    str((project / manifest["source"]["canonical"][kind]).relative_to(root))
    if kind in ("cuda", "driver") else manifest["source"]["canonical"]["unit"]
    for kind in ("cuda", "driver", "unit")
]
record = {"""
assert source.count(old) == 1
code = source.replace(old, new)
old = 'list(manifest["source"]["canonical"].values())'
assert code.count(old) == 1
code = code.replace(old, "canonical_evidence")
old = 'assert all((root / path).is_file() for path in record["evidence"])'
new = old + '\nfor post_manifest_file in ("prepare-registration-v2.py", "close-r052-v2.py"):\n    record["evidence"].append(str((run / post_manifest_file).relative_to(root)))'
assert code.count(old) == 1
code = code.replace(old, new)
ast.parse(code)
for kind in ("cuda", "driver", "unit"):
    prefix = run.parents[1].parents[1]
    project = run.parents[1]
    relative = {"cuda": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.cu",
                "driver": "benchmarks/tools/t1_packed_mma_w1_kmajor_probe.py",
                "unit": "tests/test_t1_mma_w1_kmajor_probe.py"}[kind]
    assert ((prefix if kind == "unit" else project) / relative).is_file(), kind
assert not (run / "registration-input-v1.json").exists()
exec(compile(code, str(Path(__file__).resolve()), "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})
