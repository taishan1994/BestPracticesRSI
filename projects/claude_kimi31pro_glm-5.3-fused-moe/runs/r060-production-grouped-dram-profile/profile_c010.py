"""Profile the unchanged C010 grouped-GEMM launches; not an official benchmark."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

root = Path(str(Path.home() / "p6000/BestPracticesRSI"))
project = root / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE"
problem = project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"
run = Path(__file__).resolve().parent
uuid = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
assert os.environ["CUDA_VISIBLE_DEVICES"] == uuid
expected = {
    "moe_fused_silu.cu": "e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296",
    "solution.py": "2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2",
    "reference.py": "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9",
}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert all(sha(problem / name) == value for name, value in expected.items())
record = {"kind": "unchanged_c010_profiler_driver_only", "official_peak_fraction": None,
          "source_sha256": {name: sha(problem / name) for name in expected},
          "device_uuid": uuid, "clock_control": "none", "cache_control": "all",
          "profile_kernel_regex": "GemmGrouped", "launch_skip": 2, "launch_count": 4,
          "calls": []}

import torch
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == uuid.removeprefix("GPU-")
sys.path.insert(0, str(problem))
sys.path.insert(0, str(project / "benchmarks"))
import reference
os.makedirs(project / "runs/r027-c010-device-groups-lda/build-local", exist_ok=True)
os.environ["KERNELBENCH_BUILD_DIR"] = str(project / "runs/r027-c010-device-groups-lda/build-local")
spec = importlib.util.spec_from_file_location("c010_profile_solution", problem / "solution.py")
solution = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(solution)
extension = project / "runs/r027-c010-device-groups-lda/build-local/glm52_moe_c010_device_groups_lda.so"
record["extension"] = str(extension)
record["extension_sha256"] = sha(extension)
with torch.device("cuda:0"):
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    reference.T = 512
    ref = reference.Model(*reference.get_init_inputs()).eval()
init = (512, reference.E, reference.top_k, reference.n_shared, reference.H, reference.I)
start = time.monotonic()
model = solution.Model(*init).eval()
record["solution_init_seconds"] = time.monotonic() - start
model.load_state_dict(ref.state_dict(), strict=True)
with torch.no_grad():
    for token_count in (512, 4096):
        reference.T = token_count
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        values = [tensor.to("cuda") for tensor in reference.get_inputs()]
        ids = values[1]
        record["inputs"] = record.get("inputs", [])
        record["inputs"].append({"T": token_count,
            "ids_sha256": hashlib.sha256(ids.detach().cpu().numpy().tobytes()).hexdigest(),
            "unique_experts": int(torch.unique(ids).numel())})
        for role in ("warmup", "measured"):
            torch.cuda.synchronize()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            result = model(*values)
            end.record()
            end.synchronize()
            record["calls"].append({"T": token_count, "role": role,
                "event_ms_profile_context_only": begin.elapsed_time(end),
                "shape": list(result.shape), "dtype": str(result.dtype),
                "finite": bool(torch.isfinite(result).all().item())})
            print(json.dumps(record["calls"][-1]), flush=True)
record["status"] = "driver_completed_profiler_metrics_pending"
(run / "driver-result-v1.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({"status": record["status"], "calls": len(record["calls"]),
                  "extension_sha256": record["extension_sha256"]}, indent=2), flush=True)
