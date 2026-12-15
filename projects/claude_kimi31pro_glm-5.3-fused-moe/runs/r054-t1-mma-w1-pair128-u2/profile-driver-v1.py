"""Run the validated R054 object for an independent NVTX-labelled trace.

This is not the frozen official timing runner. No torch import occurs before
checking the fixed physical-device launcher environment.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parents[1]
ROOT = PROJECT.parents[1]
GPU = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert os.environ.get("CUDA_VISIBLE_DEVICES") == GPU
assert os.environ.get("TORCH_CUDA_ARCH_LIST") == "12.0"

import torch

TOOLS = PROJECT / "benchmarks/tools"
sys.path.insert(0, str(TOOLS))
import t1_packed_mma_w1_pair128_u2_probe as driver


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = json.loads((RUN / "source-audit-v1.json").read_text())
    verified = json.loads((RUN / "probe-build-result-v1.json").read_text())
    assert verified["timed_object_consistent"] is True
    assert verified["failure_stage"] == "timing"
    for kind in ("cuda", "driver"):
        canonical = PROJECT / audit["canonical"][kind]
        assert canonical.read_bytes() == (RUN / audit["frozen"][kind]).read_bytes()
        assert sha(canonical) == audit["source_sha256"][kind + "_sha256"]
    problem = PROJECT / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"
    assert sha(problem / "reference.py") == "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9"
    assert torch.cuda.device_count() == 1
    assert "GPU-" + str(torch.cuda.get_device_properties(0).uuid) == GPU
    driver.helpers.require_frozen()
    probe = driver.extension(RUN / "build-probe-v1", "mma8w1pair128u2")
    shared_object = RUN / verified["probe_shared_object"]
    assert sha(shared_object) == verified["probe_shared_object_sha256"]
    assert shared_object.stat().st_size == verified["probe_shared_object_bytes"]
    torch.set_float32_matmul_precision("highest")
    reference = driver.base.load_module("r054_profile_reference", problem / "reference.py")
    reference.T = 1
    baseline_module = driver.base.load_module("r054_profile_c010", problem / "solution.py")
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    with torch.device("cuda:0"):
        baseline = baseline_module.Model(*reference.get_init_inputs()).eval()
        packed = driver.prepare_probe_packed_weights(probe, baseline._get_packed_weights(), "mma8w1pair128u2")
        workspace = torch.empty(probe.workspace_bytes(), dtype=torch.uint8)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    inputs = [value.cuda() for value in reference.get_inputs()]
    assert inputs[0].shape[0] == 1
    functions = {
        "c010": lambda: baseline(*inputs),
        "gemv": lambda: probe.forward(*inputs, *packed, workspace),
    }
    with torch.no_grad():
        for name, function in functions.items():
            output = function()
            assert bool(torch.isfinite(output).all().item()), name
        for _ in range(10):
            functions["c010"]()
            functions["gemv"]()
        torch.cuda.synchronize()
        before = driver.helpers.clocks()
        labels = []
        for iteration in range(15):
            for name in ("c010", "gemv"):
                label = f"r054_profile/{name}/{iteration:02d}"
                labels.append(label)
                with torch.cuda.nvtx.range(label):
                    output = functions[name]()
                    assert bool(torch.isfinite(output).all().item()), (name, iteration)
        torch.cuda.synchronize()
        after = driver.helpers.clocks()
    output = RUN / "profile-driver-v1.json"
    assert not output.exists()
    report = {
        "status": "completed",
        "scope": "Independent NVTX-labelled profiling only; no official or H20 timing samples",
        "device_uuid": GPU,
        "labels_in_execution_order": labels,
        "warmup_calls_per_implementation": 10,
        "labelled_calls_per_implementation": 15,
        "actual_outputs_finite": True,
        "source_sha256": audit["source_sha256"],
        "canonical_sources": audit["canonical"],
        "reference_sha256": sha(problem / "reference.py"),
        "c010_solution_sha256": sha(problem / "solution.py"),
        "shared_object": str(shared_object.relative_to(RUN)),
        "shared_object_sha256": sha(shared_object),
        "object_before_forward": True,
        "clock_before": before,
        "clock_after": after,
        "clock_before_after_equal": before is not None and before == after,
        "clock_locking_claimed": False,
        "formal_correctness_records": 0,
        "formal_timing_samples": 0,
        "official_peak_fraction": None,
        "official_trajectory_point_added": False,
        "hardware_counters_measured": False,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
