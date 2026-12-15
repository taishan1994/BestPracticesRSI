"""Create a separate R047 parser; do not rewrite R046 diagnostic evidence."""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
parent = run.parent / "r046-t1-bf16-mma"
source = run / "parse-profile-v1.py"
destination = parent / "parse-profile-v1.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


old_analysis = json.loads((parent / "profile-analysis-v1.json").read_text())
new_profile = json.loads((run / "profile-source-audit-v1.json").read_text())
assert sha(destination) == old_analysis["analysis_script_sha256"]
text = destination.read_text()
replacements = [
    ("R046", "R047"),
    ("r046-forward", "r047-forward"),
    ("H18b", "H19b"),
    ('"28bbace3eafbabc3b5ac83d875173eb98430c5bd6718ed4f09191b62157e8311"',
     '"c1ccfa8bbc61d7e4cad1605ced7611d15cccdd47b4980f776072ce6518164575"'),
    ('"99df30d3575345c3eb71aafa26d0fe6cf8172332f6bebd0fb93cc39c647bc994"',
     '"b5419779584f641c697d7e60046a7acfeb457df2b02b5df011a303ef06292f53"'),
    ("assert phase[\"bitwise_equal_c010\"] and phase[\"guard\"][\"passed\"]",
     "assert phase[\"guard\"][\"passed\"]"),
    ("assert records[0][\"registers_per_thread\"] == 38",
     "assert records[0][\"registers_per_thread\"] == 42"),
]
for old, new in replacements:
    count = 2 if old in ("R046", "r046-forward") else 1
    assert text.count(old) == count, (old, text.count(old), count)
    text = text.replace(old, new)
old_clocks = "    \"formal_pair_clocks_sm_mhz\": 2422,\n"
assert text.count(old_clocks) == 1
text = text.replace(old_clocks, """    "formal_pair_clocks_sm_mhz": sorted({
        item["before"][0] for item in formal["rounds"] if item["valid"]
    }),
""")
warning_start = text.index("    \"profile_clock_change_warning\":")
assert text.count("    \"profile_clock_change_warning\":") == 1
text = text[:warning_start] + """    "profile_clock_change_warning": "Use the per-call clocks saved in this report. They need not match any formal paired round. Never substitute these durations for the formal median or derive an official score from this capture.",
    "formal_pair_context": {
        "baseline_median_ms": formal["timing"]["c010_median_ms"],
        "r047_median_ms": formal["timing"]["gemv_median_ms"],
        "time_ratio": formal["timing"]["gemv_over_baseline_time_ratio"],
        "valid_round_count": formal["timing"]["valid_rounds"],
        "absolute_gate_ms": 0.350,
        "absolute_gate_passed": False,
    },
    "memory_counter_permission": "R046 NCU returned ERR_NVGPUCTRPERM on this physical GPU; R047 did not obtain hardware counters. Logical selected-weight byte rates here are source-derived minima, not actual DRAM traffic or cache hit rates.",
    "limits": "This capture does not prove stalls, bandwidth saturation, occupancy utilization, MFU, or the complete host-side overhead. The NVTX CPU range ends before asynchronous GPU completion, so do not equate its duration with the CUDA-event forward time. R047/W1 has a different FP32 summation order, so bitwise equality with C010 is informational, not a gate.",
}
"""
probe = json.loads((run / "probe-v1.json").read_text())
assert probe["passed"] is False
assert probe["timing"]["valid_rounds"] == 4
replacements = [
    ("run = Path(__file__).resolve().parent\n",
     "run = Path(__file__).resolve().parent\nformal = json.loads((run / \"probe-v1.json\").read_text())\n"),
    ("assert launcher[\"exit_code\"] == 0 and phase[\"status\"] == \"completed\"\n",
     "assert launcher[\"exit_code\"] == 0 and phase[\"status\"] == \"completed\"\n"
     "assert len(formal[\"correctness_records\"]) == 18\n"
     "assert all(item[\"passed\"] and item[\"finite\"] for item in formal[\"correctness_records\"])\n"
     "assert not formal[\"passed\"]\n"),
]
for old, new in replacements:
    assert text.count(old) == 1, (old, text.count(old))
    text = text.replace(old, new)

# The R047 source was newly generated; keep the parser in the same run, not R046.
source, destination = destination, source
assert sha(source) == old_analysis["analysis_script_sha256"]
assert not destination.exists(), destination
compile(text, str(destination), "exec")
destination.write_text(text)
assert sha(source) == old_analysis["analysis_script_sha256"]
audit = {
    "kind": "r047_profile_parser_generation",
    "parent_sha256": sha(source),
    "parser_sha256": sha(destination),
    "profile_driver_sha256": new_profile["profile_driver_sha256"],
    "main_probe_json_sha256": sha(run / "probe-v1.json"),
    "w1_programmatic_resource_assertion": 42,
    "w2_programmatic_resource_assertion": 40,
    "combine_programmatic_resource_assertion": 37,
    "bitwise_equal_c010_is_required": False,
    "scope": "Correlate ten NVTX ranges to actual GPU kernel durations; never replace formal paired timing.",
}
output = run / "parser-source-audit-v1.json"
assert not output.exists(), output
output.write_text(json.dumps(audit, indent=2) + "\n")
assert sha(run / "probe-v1.json") == audit["main_probe_json_sha256"]
print(json.dumps(audit, indent=2))
