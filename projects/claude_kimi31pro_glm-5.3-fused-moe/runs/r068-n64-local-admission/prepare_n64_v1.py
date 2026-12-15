"""Generate exact independent N64 source, build once, and preserve identities; no forward."""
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
run = Path(__file__).resolve().parent
parent = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda'
n192 = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype'
problem = project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype'
build = run / 'build-n64-sm120-v1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert not problem.exists() and not build.exists()
assert not (run / 'build-result-v1.json').exists()
assert sha(parent / 'moe_fused_silu.cu') == 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296'
assert sha(n192 / 'solution.py') == 'e7917f47ed6e8d495b8ba60b487fdf243e574457195ff8445f3e5f2d264bc36b'
source = (parent / 'moe_fused_silu.cu').read_text()
assert source.count('cutlass::gemm::GemmShape<128, 128, 32>') == 2
source = source.replace('cutlass::gemm::GemmShape<128, 128, 32>', 'cutlass::gemm::GemmShape<128, 64, 32>')
forward_lines = [line for line in source.splitlines() if line.lstrip().startswith('m.def("forward"')]
assert len(forward_lines) == 1 and '&moe_forward' in forward_lines[0]
source = source.replace(forward_lines[0], '  m.def("forward", &moe_forward, "N64 independent prototype; C010 metadata and pair-reduced BF16 mathematics");')
assert source.count('GemmShape<64, 64, 32>') == 1
assert source.count('GemmShape<16, 8, 16>') == 1
assert 'workspace.lda[e] = 4096;' in source
assert '__float2bfloat16(pair[0])' in source and '__float2bfloat16(pair[1])' in source
solution = (n192 / 'solution.py').read_text()
solution = solution.replace('Unexecuted N192 grouped tile prototype with C010 math and metadata.',
                            'Independent N64 token-tile prototype with C010 math and metadata.')
assert solution.count('n192') == 1
solution = solution.replace('n192', 'n64')
problem.mkdir(parents=True)
(problem / 'moe_fused_silu.cu').write_text(source)
(problem / 'solution.py').write_text(solution)
for name in ['reference.py', 'check.py', 'benchmark.py', 'problem.yaml', 'shapes.py']:
    (problem / name).write_bytes((n192 / name).read_bytes())
assert sha(problem / 'reference.py') == '5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9'
assert sha(problem / 'check.py') == 'eceb80649132c1c4d118593c66877e9809a7a76d92dd3486241b1a1900e98bc2'
assert sha(problem / 'benchmark.py') == 'b25886a58ec30324fd792f8ec2029e4d55e5246cfa09ed50c7b35362dad5609d'
assert sha(project / 'observability/trajectory.json') == 'e46c3eb5d80dc19f460158b3e78527b1820fb03f12e5353a49d110cfc7892793'
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert os.environ.get('TORCH_CUDA_ARCH_LIST') == '12.0'
build.mkdir()
os.environ['KERNELBENCH_BUILD_DIR'] = str(build)
os.environ['GLM_MOE_VERBOSE'] = '1'
sys.path.insert(0, str(problem))
import torch
assert torch.cuda.device_count() == 1
assert str(torch.cuda.get_device_properties(0).uuid) == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
spec = importlib.util.spec_from_file_location('n64_static_build_only_v1', problem / 'solution.py')
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
start = time.monotonic()
spec.loader.exec_module(module)
elapsed = time.monotonic() - start
obj, extension = build / 'moe_fused_silu.cuda.o', build / 'glm52_moe_n64_prototype.so'
assert obj.is_file() and extension.is_file()
record = {
    'kind': 'r068_n64_new_source_isolated_build_only_no_forward',
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'parent_source_sha256': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
    'source_sha256': {name: sha(problem / name) for name in
                      ['moe_fused_silu.cu', 'solution.py', 'reference.py', 'check.py',
                       'benchmark.py', 'problem.yaml', 'shapes.py']},
    'build_directory': str(build), 'build_seconds_wall': elapsed,
    'object_sha256': sha(obj), 'extension_sha256': sha(extension),
    'torch_version': torch.__version__, 'compile_attempt_count': 1,
    'forward_count': 0, 'timing_samples': 0, 'candidate_created': False,
    'official_peak_fraction': None,
    'official_trajectory_sha256': sha(project / 'observability/trajectory.json'),
}
(run / 'build-result-v1.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2), flush=True)
