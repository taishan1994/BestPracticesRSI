"""Build unchanged C010 in a new directory, outside the profiler; no forward."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time

project = Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/claude_kimi31pro_GLM-5.3-Fused-MoE'))
run = Path(__file__).resolve().parent
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
build = run / 'build-c010-sm120-v1'
assert not build.exists(), 'Never reuse or overwrite a retained build directory'
build.mkdir(parents=True)
os.environ['KERNELBENCH_BUILD_DIR'] = str(build)
os.environ['GLM_MOE_VERBOSE'] = '1'
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert os.environ['TORCH_CUDA_ARCH_LIST'] == '12.0'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
expected = {
    'moe_fused_silu.cu': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
    'solution.py': '2b1acba116c0060dbaa54d0f0d9ff1efb4ac730b51b0aafd6bede5fba197dca2',
    'reference.py': '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9',
}
assert all(sha(problem / name) == digest for name, digest in expected.items())
sys.path.insert(0, str(project / 'benchmarks'))
import torch
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
spec = importlib.util.spec_from_file_location('c010_precompile_only', problem / 'solution.py')
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
start = time.monotonic()
spec.loader.exec_module(module)
elapsed = time.monotonic() - start
extension = build / 'glm52_moe_c010_device_groups_lda.so'
obj = build / 'moe_fused_silu.cuda.o'
assert extension.is_file() and obj.is_file()
record = {
    'kind': 'unchanged_c010_precompile_only',
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'source_sha256': {name: sha(problem / name) for name in expected},
    'build_directory': str(build),
    'build_seconds_wall': elapsed,
    'torch_version': torch.__version__,
    'extension_sha256': sha(extension),
    'object_sha256': sha(obj),
    'compile_attempt_count': 1,
    'forward_count': 0,
    'official_peak_fraction': None,
    'retained_r027_build_local_previously_reused_by': 'profile_c010.py',
    'r027_official_build_touched': False,
}
(run / 'build-result-v1.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2), flush=True)
