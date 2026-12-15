"""Freeze actual R048 probe objects and compare their SASS with the passed unit object."""
from pathlib import Path
import hashlib
import json
import math
import subprocess


run = Path(__file__).resolve().parent
project = run.parents[1]
tools = project / "benchmarks/tools"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
raw = json.loads((run / "probe-v1.json").read_text())
launcher = json.loads((run / "probe-v1.log.launcher.json").read_text())
audit = json.loads((run / "source-audit-v5.json").read_text())
unit = json.loads((run / "unit-v4-result.json").read_text())
assert launcher["exit_code"] == 1 and raw["status"] == "completed" and raw["passed"] is False
assert launcher["environment_overrides"]["CUDA_VISIBLE_DEVICES"] == "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert len(raw["correctness_records"]) == 18
assert all(item["passed"] and item["finite"] and item["bad_elements"] == 0
           for item in raw["correctness_records"])
assert len(raw["rounds"]) == 5
assert all(len(measurement["samples"]) == 15
           and all(math.isfinite(value) and value > 0 for value in measurement["samples"])
           for round_item in raw["rounds"]
           for measurement in round_item["measurements"].values())
assert raw["timing"]["valid_rounds"] == 5
assert raw["timing"]["H16_numeric_passed"] is True
assert raw["timing"]["H16_speed_passed"] is False
assert raw["cuda_sha256"] == audit["cuda_sha256"] == sha(tools / "t1_packed_mma_w1_split_probe.cu")
assert raw["source_sha256"] == audit["driver_sha256"] == sha(tools / "t1_packed_mma_w1_split_probe.py")
assert sha(run / "sass-analysis-unit-v4.json") == unit["sass_analysis_sha256"]
objects = sorted((run / "build-probe-v1").glob("*.cuda.o"))
shared = sorted((run / "build-probe-v1").glob("*.so"))
assert len(objects) == 1 and len(shared) == 1
obj, so = objects[0], shared[0]
for name in ("resource-usage-probe-v1.txt", "sass-probe-v1.txt", "probe-build-result-v1.json"):
    assert not (run / name).exists(), name
cuobjdump = "/usr/local/cuda-13.2/bin/cuobjdump"
resources = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(obj)], text=True)
sass = subprocess.check_output([cuobjdump, "--dump-sass", str(obj)], text=True)
assert "arch = sm_120" in resources
assert "HMMA.16816.F32.BF16" in sass
assert "w1_finish" in resources and "w1_finish" in sass
(run / "resource-usage-probe-v1.txt").write_text(resources)
(run / "sass-probe-v1.txt").write_text(sass)
report = {
    "status": "real_probe_build_and_sass_frozen_but_h20b_failed",
    "object": {"path": str(obj.relative_to(run)), "bytes": obj.stat().st_size, "sha256": sha(obj)},
    "shared_object": {"path": str(so.relative_to(run)), "bytes": so.stat().st_size, "sha256": sha(so)},
    "source_audit_version": 5,
    "cuda_sha256": raw["cuda_sha256"], "driver_sha256": raw["source_sha256"],
    "raw_probe_sha256": sha(run / "probe-v1.json"),
    "raw_probe_log_sha256": sha(run / "probe-v1.log"),
    "resource_usage_sha256": sha(run / "resource-usage-probe-v1.txt"),
    "main_sass_sha256": sha(run / "sass-probe-v1.txt"),
    "object_matches_passed_unit_v4": sha(obj) == unit["object_sha256"],
    "shared_object_matches_passed_unit_v4": sha(so) == unit["shared_object_sha256"],
    "sass_matches_passed_unit_v4": sha(run / "sass-probe-v1.txt") == unit["sass_sha256"],
    "numeric_gate": "18 full records passed and finite",
    "formal_timing_samples": 150,
    "gemv_median_ms": raw["timing"]["gemv_median_ms"],
    "time_ratio": raw["timing"]["gemv_over_baseline_time_ratio"],
    "candidate_creation_allowed": False,
    "official_peak_fraction": None,
}
assert report["sass_matches_passed_unit_v4"] is True
(run / "probe-build-result-v1.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
