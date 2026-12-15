"""Load only hash-pinned C010/N64 extensions for the existing local comparison.

This process-local loader replaces a JIT lookup, not a numerical or timing operation.
The unmodified compare_moe.py executes its normal wrappers, reference checks and sampling.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

this_file = Path(__file__).resolve()
run = this_file.parent
project = run.parents[1]
tool_path = project / 'benchmarks/tools/compare_moe.py'
base_build = project / 'runs/r027-c010-device-groups-lda/build-local'
candidate_build = project / 'runs/r068-n64-local-admission/build-n64-sm120-v1'
expected = {
    'glm52_moe_c010_device_groups_lda': {
        'so': base_build / 'glm52_moe_c010_device_groups_lda.so',
        'build': base_build,
        'cuda': project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/moe_fused_silu.cu',
        'cuda_sha256': 'e5af4332153b6ae239d216a18682e4757e786b8b761bedd0f0d4ad70f4264296',
        'so_sha256': '4645239e0fd49019bcfe3ba295945288d245128924a3ea628b069f85665b29c6',
    },
    'glm52_moe_n64_prototype': {
        'so': candidate_build / 'glm52_moe_n64_prototype.so',
        'build': candidate_build,
        'cuda': project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype/moe_fused_silu.cu',
        'cuda_sha256': '2f5e361ef0ecd989a09ffdc278f0fb2dce15d6d8b25c8d09b59ba293bd1760ba',
        'so_sha256': '7e095a1611600e46a76b298a3487e243dac9e35c77008228ab7d53c497b0f21c',
    },
}
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert os.environ.get('CUDA_VISIBLE_DEVICES') == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
assert os.environ.get('TORCH_CUDA_ARCH_LIST') == '12.0'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


comparison = load_module('r071_unchanged_compare_moe', tool_path)
import torch
import torch.utils.cpp_extension

# The comparison tool verifies the UUID, but it does not itself assert the SM/SM-count.
# Bind those two properties here as additional host admission guards, before timing.
assert torch.cuda.device_count() == 1
properties = torch.cuda.get_device_properties(0)
assert (properties.major, properties.minor, properties.multi_processor_count) == (12, 0, 188)
assert str(properties.uuid) == os.environ['CUDA_VISIBLE_DEVICES'].removeprefix('GPU-')

original_load = torch.utils.cpp_extension.load
request_records = []
loaded_modules = {}


def retained_load(name, sources, build_directory, **kwargs):
    assert name in expected, f'unauthorized extension name: {name}'
    target = expected[name]
    assert len(sources) == 1 and Path(sources[0]).resolve() == target['cuda'].resolve()
    assert Path(build_directory).resolve() == target['build'].resolve()
    assert sha(target['cuda']) == target['cuda_sha256']
    assert sha(target['so']) == target['so_sha256']
    module = load_module(name, target['so'])
    assert Path(module.__file__).resolve() == target['so'].resolve()
    loaded_modules[name] = target['so']
    request_records.append({
        'index': len(request_records), 'name': name,
        'sources': [str(path) for path in sources],
        'requested_build_directory': str(build_directory),
        'resolved_build_directory': str(target['build'].resolve()),
        'direct_so_path': str(Path(module.__file__).resolve()),
        'direct_so_sha256': sha(target['so']),
        'original_call_kwargs_not_recompiled': kwargs,
        'jit_lock_read_wait_delete_or_bypass_by_recompile': False,
        'original_solution_wrapper_used': True,
    })
    return module


# Only import-time JIT lookup is redirected. The actual model/cached workspace/forward,
# reference comparison, input generation, clocks, warmup, L2 flush, event and replay code
# is exactly that in the original comparison file and original solution wrappers.
torch.utils.cpp_extension.load = retained_load
try:
    sys.argv = [str(tool_path), *sys.argv[1:]]
    comparison.main()
finally:
    torch.utils.cpp_extension.load = original_load

assert [record['name'] for record in request_records] == [
    'glm52_moe_c010_device_groups_lda', 'glm52_moe_n64_prototype']
assert len(loaded_modules) == 2
for name, target in expected.items():
    assert loaded_modules[name].resolve() == target['so'].resolve()
    assert sha(target['so']) == target['so_sha256']
result = {
    'kind': 'r071_direct_so_import_time_staging_observed',
    'stage_sha256': sha(this_file), 'comparison_tool_sha256': sha(tool_path),
    'original_comparison_source_modified': False,
    'comparison_function_replaced': False,
    'import_time_only_cpp_extension_load_redirected': True,
    'global_python_process_only': True,
    'wrapper_source_executed_unchanged': True,
    'official_benchmark_called': False,
    'masked_device_count': 1,
    'physical_uuid': str(properties.uuid),
    'major': properties.major, 'minor': properties.minor,
    'multi_processor_count': properties.multi_processor_count,
    'torch_version': torch.__version__,
    'requests': request_records,
}
assert not (run / 'direct-so-staging-v1.json').exists()
(run / 'direct-so-staging-v1.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
print('DIRECT_SO_STAGING_VERIFIED: both actual SOs hash-bound; original comparison completed', flush=True)
