"""Reuse the exact occupancy query object and select its real mangled SASS names."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
old = run / "query-occupancy-v2.py"
audit = json.loads((run / "occupancy-source-audit-v2.json").read_text())
source = run.parents[1] / "benchmarks/tools/t1_packed_mma_w1_schedule_probe.cu"
assert hashlib.sha256(source.read_bytes()).hexdigest() == audit["generated_sha256"]
assert not (run / "occupancy-probe-v2.json").exists()
for name in ("query-occupancy-v3.py", "occupancy-probe-v3.json", "occupancy-sass-v3.txt", "occupancy-resource-v3.txt"):
    assert not (run / name).exists(), name
text = old.read_text()
for old_name, new_name in (
        ("occupancy-probe-v2.json", "occupancy-probe-v3.json"),
        ("occupancy-sass-v2.txt", "occupancy-sass-v3.txt"),
        ("occupancy-resource-v2.txt", "occupancy-resource-v3.txt")):
    assert old_name in text
    text = text.replace(old_name, new_name)
text = text.replace('("w1", "mma_kernel<(bool)1>"), ("w2", "mma_kernel<(bool)0>")',
                    '("w1", "mma_kernelILb1EEE"), ("w2", "mma_kernelILb0EEE")')
assert "mma_kernelILb1EEE" in text and "mma_kernelILb0EEE" in text
assert "build.mkdir()" in text
text = text.replace("build.mkdir()", "build.mkdir(exist_ok=True)")
output = run / "query-occupancy-v3.py"
output.write_text(text)
compile(text, str(output), "exec")
print(json.dumps({"new_analyzer": output.name, "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                  "reused_build": "build-occupancy-v2",
                  "reused_cuda_sha256": audit["generated_sha256"],
                  "previous_query_forward_count": 0,
                  "previous_sass_report_exists": False,
                  "sass_mangled_name_fix_only": True}, indent=2))
