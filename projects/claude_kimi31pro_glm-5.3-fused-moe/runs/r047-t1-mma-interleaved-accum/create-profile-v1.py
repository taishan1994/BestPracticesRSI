"""Generate a separate R047 diagnostic driver without editing R046 evidence."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
source = tools / "t1_mma_phase_profile.py"
destination = tools / "t1_mma_ilp2_phase_profile.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


parent = run.parent / "r046-t1-bf16-mma"
parent_report = json.loads((parent / "profile-analysis-v1.json").read_text())
assert sha(source) == parent_report["profile_analysis_driver_sha256"]
probe = json.loads((run / "probe-v1.json").read_text())
assert probe["variant"] == "mma8ilp2"
assert len(probe["correctness_records"]) == 18
assert all(record["passed"] and record["finite"]
           for record in probe["correctness_records"])
assert probe["timing"]["valid_rounds"] == 4
assert probe["timing"]["gemv_over_baseline_time_ratio"] <= 0.90
assert probe["timing"]["gemv_median_ms"] > 0.35
assert probe["passed"] is False

text = source.read_text()
replacements = [
    ("R046", "R047"),
    ("H18b", "H19b"),
    ("import t1_packed_gemv_probe as probe",
     "import t1_packed_mma_ilp2_probe as probe"),
    ('"t1_bf16_mma_fragment_v3.so"',
     '"t1_bf16_mma_fragment_ilp2_v1.so"'),
    ('"Use the frozen built R047 pair"',
     '"Use the frozen built R047 main probe pair"'),
    ('extension(args.probe_build, "mma8")',
     'extension(args.probe_build, "mma8ilp2")'),
    ('original_packed, "mma8"', 'original_packed, "mma8ilp2"'),
    ('"r046-forward"', '"r047-forward"'),
    ('"t1_packed_mma_probe.cu"', '"t1_packed_mma_ilp2_probe.cu"'),
    ('"t1_packed_gemv_probe.py"', '"t1_packed_mma_ilp2_probe.py"'),
    ('"28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311"',
     '"c1ccfa8bbc61d7e4cad1605ced7611d15cccdd47b4980f776072ce6518164575"'),
    ('"99df30d3575345c3eb71aafa26d0fe6cf8172332f6bebd0fb93cc39c647bc994"',
     '"b5419779584f641c697d7e60046a7acfeb457df2b02b5df011a303ef06292f53"'),
    ("report[\"bitwise_equal_c010\"] = bool(torch.equal(actual, expected))\n",
     "report[\"bitwise_equal_c010\"] = bool(torch.equal(actual, expected))\n"
     "    report[\"bitwise_equality_informational_only\"] = True\n"),
]
for old, new in replacements:
    expected_count = 2 if old in ("R046", "H18b") else 1
    assert text.count(old) == expected_count, (old, text.count(old))
    text = text.replace(old, new)
assert ' "mma8")' not in text
assert '28bbace3' not in text and '99df30d35' not in text
assert not destination.exists(), destination
compile(text, str(destination), "exec")
destination.write_text(text)
assert sha(source) == parent_report["profile_analysis_driver_sha256"]
audit = {
    "kind": "r047_profile_source_generation",
    "parent": str(source.relative_to(project)),
    "parent_sha256": sha(source),
    "profile_driver": str(destination.relative_to(project)),
    "profile_driver_sha256": sha(destination),
    "formal_probe_sha256": sha(run / "probe-v1.json"),
    "formal_probe_log_sha256": sha(run / "probe-v1.log"),
    "main_cuda_sha256": probe["cuda_sha256"],
    "main_driver_sha256": probe["source_sha256"],
    "bitwise_equal_c010_is_gate": False,
    "scope": "Diagnostic phase timing only, not resampling H19b or an official score.",
}
output = run / "profile-source-audit-v1.json"
assert not output.exists(), output
output.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
