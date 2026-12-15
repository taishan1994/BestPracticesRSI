"""Build R060's preserved N192 source in an isolated directory; no forward."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time

root = Path(str(Path.home() / 'p6000/BestPracticesRSI'))
project = root / 'projects/claude_kimi31pro_GLM-5.3-Fused-MoE'
previous = project / 'runs/r060-production-grouped-dram-profile'
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
run = Path(__file__).resolve().parent
build = run / 'build-n192-sm120-v1'
assert not build.exists()
assert not (run / 'build-result-v1.json').exists()
assert hashlib.sha256((project / 'observability/trajectory.json').read_bytes()).hexdigest() == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((previous / 'source-audit-v2.json').read_text())
assert audit['compile_count'] == 0 and audit['forward_count'] == 0
assert sha(previous / 'prepare-n192-v2-successful.py') == '0558447d8c06b60dfbb1c6d1c909840991005ea51e821549f3446acd6f7107ba'
assert sha(problem / 'moe_fused_silu.cu') == sha(previous / 'n192-moe_fused_silu.cu-v1') == 'ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726'
assert sha(problem / 'solution.py') == sha(previous / 'n192-solution.py-v1') == 'e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b'
for name, digest in audit['sources'].items():
    if name not in ('moe_fused_silu.cu', 'solution.py'):
        assert sha(problem / name) == digest['sha256']
assert (previous / 'diagnosis-after.md').is_file()
assert 'ERR_NVGPUCTRPERM' in (previous / 'profile-v3.log').read_text()
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert os.environ['TORCH_CUDA_ARCH_LIST'] == '12.0'
build.mkdir(parents=True)
os.environ['KERNELBENCH_BUILD_DIR'] = str(build)
os.environ['GLM_MOE_VERBOSE'] = '1'
sys.path.insert(0, str(problem))
sys.path.insert(0, str(project / 'benchmarks'))
import torch
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
spec = importlib.util.spec_from_file_location('n192_static_build_only_v1', problem / 'solution.py')
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
start = time.monotonic()
spec.loader.exec_module(module)
elapsed = time.monotonic() - start
extension = build / 'glm52_moe_n192_prototype.so'
obj = build / 'moe_fused_silu.cuda.o'
assert extension.is_file() and obj.is_file()
assert sha(problem / 'moe_fused_silu.cu') == audit['sources']['moe_fused_silu.cu']['sha256']
record = {
    'kind': 'r061_n192_source_build_only_no_forward',
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'source_sha256': {name: sha(problem / name) for name in audit['sources']},
    'build_directory': str(build),
    'build_seconds_wall': elapsed,
    'extension_sha256': sha(extension),
    'object_sha256': sha(obj),
    'torch_version': torch.__version__,
    'compile_attempt_count': 1,
    'forward_count': 0,
    'formal_correctness_records': 0,
    'official_peak_fraction': None,
    'r061_hypothesis_admission': 'Separate H33 static feasibility; no inheritance of R060 H32 admission.',
    'previous_build_retained': True,
}
(run / 'build-result-v1.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2), flush=True)
