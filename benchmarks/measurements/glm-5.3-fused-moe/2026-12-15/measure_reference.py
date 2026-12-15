"""Run from the original GLM problem directory with one visible RTX PRO 6000."""
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import torch
import yaml

sys.path[:0] = [str(Path.cwd()), str(Path.cwd().parents[1])]
import reference
import shapes
from src.eval import timing
from src.hardware import get

meta = yaml.safe_load(Path("problem.yaml").read_text())
peak = get(meta["hardware"][0]).peak_tflops_dense[meta["peak_tflops_key"]]
assert meta.get("regime", "compute") == "compute" and peak == 500
assert torch.cuda.device_count() == 1
device = torch.device("cuda:0")
trials = int(meta.get("num_perf_trials", 15))
print(torch.cuda.get_device_name(), os.environ["CUDA_VISIBLE_DEVICES"], torch.__version__, torch.version.cuda)
for module in (reference, shapes, timing):
    print(module.__name__, hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
print("peak_tflops", peak, "trials", trials, "warmup", 10, "matmul", torch.get_float32_matmul_precision())
results = []
for i, shape in enumerate(shapes.SHAPES):
    for key in ("T", "E", "top_k", "n_shared", "H", "I"):
        setattr(reference, key, shape[key])
    torch.manual_seed(2026)
    # Initialize directly on GPU outside the timed region. Keep eager forward unchanged.
    with torch.device(device):
        model = reference.Model(*reference.get_init_inputs()).eval()
    torch.manual_seed(2026)
    inputs = [x.to(device) for x in reference.get_inputs()]
    ms = timing.time_variant(model, inputs, shape_idx=i, variant="reference_eager", iters=trials)
    T, E, k, shared, H, I = reference.get_init_inputs()
    results.append(dict(T=T, ms=ms, fraction=T * (k + shared) * 6 * H * I / (ms * 1e9 * peak)))
    del inputs, model
print(json.dumps(dict(shapes=results, gm_ms=statistics.geometric_mean(r["ms"] for r in results),
                      gm_fraction=statistics.geometric_mean(r["fraction"] for r in results))))
