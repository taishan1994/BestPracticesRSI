"""Generate a distinct R048 phase driver after the formal probe has completed."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
formal = json.loads((run / "probe-v1.json").read_text())
audit = json.loads((run / "source-audit-v5.json").read_text())
assert formal["status"] == "completed"
assert len(formal["correctness_records"]) == 18
assert len(formal["rounds"]) == 5
assert all(item["passed"] and item["finite"] and item["bad_elements"] == 0
           for item in formal["correctness_records"])
assert sum(len(measurement["samples"]) for round_item in formal["rounds"]
           for measurement in round_item["measurements"].values()) == 150
assert formal["cuda_sha256"] == audit["cuda_sha256"] == sha(tools / "t1_packed_mma_w1_split_probe.cu")
assert formal["source_sha256"] == audit["driver_sha256"] == sha(tools / "t1_packed_mma_w1_split_probe.py")
text = (tools / "t1_mma_ilp2_phase_profile.py").read_text()
for old, new in (
    ("exact R047 source", "exact R048 source"),
    ("H19b", "H20b"),
    ("import t1_packed_mma_ilp2_probe as probe", "import t1_packed_mma_w1_split_probe as probe"),
    ("t1_bf16_mma_fragment_ilp2_v1.so", "t1_bf16_mma_w1_split_v1.so"),
    ("R047 main probe pair", "R048 main probe pair"),
    ('"mma8ilp2"', '"mma8w1ksplit2"'),
    ("r046_profile_reference", "r048_profile_reference"),
    ("r046_profile_c010", "r048_profile_c010"),
    ('"t1_packed_mma_ilp2_probe.cu"', '"t1_packed_mma_w1_split_probe.cu"'),
    ('"t1_packed_mma_ilp2_probe.py"', '"t1_packed_mma_w1_split_probe.py"'),
    ('"r047-forward"', '"r048-forward"'),
    ("c1ccfa8bbc61d7e4cad1605ced7611d15cccdd47b4980f776072ce6518164575", formal["cuda_sha256"]),
    ("b5419779584f641c697d7e60046a7acfeb457df2b02b5df011a303ef06292f53", formal["source_sha256"]),
):
    assert old in text, old
    text = text.replace(old, new)
target = tools / "t1_mma_w1_split_phase_profile.py"
assert not target.exists()
target.write_text(text)
compile(target.read_text(), str(target), "exec")
(report := run / "profile-source-audit-v1.json").write_text(json.dumps({
    "parent": str((tools / "t1_mma_ilp2_phase_profile.py").relative_to(project)),
    "parent_sha256": sha(tools / "t1_mma_ilp2_phase_profile.py"),
    "generated": str(target.relative_to(project)), "generated_sha256": sha(target),
    "cuda_sha256": formal["cuda_sha256"], "main_driver_sha256": formal["source_sha256"],
    "formal_raw_sha256": sha(run / "probe-v1.json"),
    "formal_raw_log_sha256": sha(run / "probe-v1.log"),
    "profile_calls": 10, "warmup_calls": 10, "l2_flush_bytes": 128 * 1024 * 1024,
    "expected_kernels_per_forward": ["w1_mma", "w1_finish", "w2_mma", "combine"],
    "expected_total_captured_kernels": 50,
    "not_formal_timing": True, "hardware_memory_counters_claimed": False,
    "current_official_peak_fraction": None,
}, indent=2) + "\n")
print(json.dumps({"generated": str(target), "sha256": sha(target),
                  "formal_correctness": "18/18 passed and finite",
                  "formal_speed_pass": formal["passed"], "profile_started": False,
                  "official_peak_fraction": None}, indent=2))
