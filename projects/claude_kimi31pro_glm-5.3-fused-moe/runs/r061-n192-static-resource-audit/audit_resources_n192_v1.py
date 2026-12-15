"""Audit actual N192 object and the exact frozen shared-storage type probe."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re

project = Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/claude_kimi31pro_GLM-5.3-Fused-MoE'))
run = project / 'runs/r061-n192-static-resource-audit'
previous = project / 'runs/r060-production-grouped-dram-profile'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
build = json.loads((run / 'build-result-v1.json').read_text())
assert build['forward_count'] == 0
assert sha(run / 'build-n192-sm120-v1/moe_fused_silu.cuda.o') == build['object_sha256']
assert sha(run / 'build-n192-sm120-v1/glm52_moe_n192_prototype.so') == build['extension_sha256']
assert sha(project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n192_prototype/moe_fused_silu.cu') == 'ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726'
assert sha(run / 'type-layout-probe-v5') and (run / 'type-layout-v5.log').is_file()
log = (run / 'type-layout-v5.log').read_text()
assert 'device0_sharedMemPerBlockOptin=' in log
layouts = {}
for line in log.splitlines():
    match = re.fullmatch(
        r'N=(\d+) threads=(\d+) accum_bytes_per_thread=(\d+) '
        r'ordinary_shared=(\d+) pair_shared=(\d+)', line)
    if match:
        n, *values = map(int, match.groups())
        layouts[n] = dict(zip(
            ('threads', 'accum_bytes_per_thread', 'ordinary_shared', 'pair_shared'), values))
device = re.search(r'device0_sharedMemPerBlockOptin=(\d+) regsPerSM=(\d+) SMs=(\d+)', log)
assert device and set(layouts) == {128, 192}
device = dict(zip(('shared_mem_per_block_optin', 'registers_per_sm', 'sm_count'), map(int, device.groups())))
assert layouts[192]['threads'] == 192 and layouts[128]['threads'] == 128
assert all(lay['accum_bytes_per_thread'] == 512 for lay in layouts.values())

resource_text = (run / 'n192-resource-sm120-v1.log').read_text()
sass = (run / 'n192-sass-sm120-v1.log').read_text()
resources = []
for match in re.finditer(
        r' Function (\S+):\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',
        resource_text):
    name, reg, stack, shared, local = match.groups()
    if name.startswith('_ZN7cutlass6KernelINS_4gemm6kernel11GemmGroupedI'):
        assert 'GemmShapeILi128ELi192ELi32E' in name
        resources.append({'symbol': name, 'registers': int(reg), 'stack': int(stack),
                          'static_shared_bytes': int(shared), 'local_bytes': int(local),
                          'kind': 'pair_reducing_w1' if 'PairReducingEpilogue' in name else 'ordinary_w2'})
assert len(resources) == 2 and {r['kind'] for r in resources} == {'pair_reducing_w1', 'ordinary_w2'}
starts = list(re.finditer(r'^\s*Function : (\S+)\s*$', sass, re.MULTILINE))
sections = {}
for i, match in enumerate(starts):
    ends = starts[i + 1].start() if i + 1 < len(starts) else len(sass)
    sections[match.group(1)] = sass[match.start():ends]
for resource in resources:
    section = sections[resource['symbol']]
    kinds = re.findall(r'\bHMMA\.([A-Za-z0-9.]+)', section)
    resource['hmma_kinds'] = dict(Counter(kinds))
    resource['has_stack_local_ldst'] = bool(re.search(r'\b(?:LDL|STL)\b', section))
    assert kinds and set(kinds) == {'16816.F32.BF16'}
    assert resource['registers'] <= 255 and resource['stack'] == 0
    assert resource['local_bytes'] == 0 and not resource['has_stack_local_ldst']

parent_text = (previous / 'c010-resource-sm120-v1.log').read_text()
parent = []
for match in re.finditer(
        r' Function (\S+):\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',
        parent_text):
    if match.group(1).startswith('_ZN7cutlass6KernelINS_4gemm6kernel11GemmGroupedI'):
        parent.append({'registers': int(match.group(2)), 'stack': int(match.group(3)),
                       'static_shared_bytes': int(match.group(4)), 'local_bytes': int(match.group(5))})
assert len(parent) == 2 and all(x['registers'] == 254 and x['stack'] == 0 and x['local_bytes'] == 0 for x in parent)
shared_fits = all(layouts[192][key] <= device['shared_mem_per_block_optin'] for key in ('ordinary_shared', 'pair_shared'))
result = {
    'kind': 'n192_static_resource_and_compile_time_type_audit',
    'source_sha256': build['source_sha256']['moe_fused_silu.cu'],
    'solution_sha256': build['source_sha256']['solution.py'],
    'object_sha256': build['object_sha256'], 'extension_sha256': build['extension_sha256'],
    'host_type_probe_sha256': sha(run / 'type_layout_probe_v5.cu'),
    'host_type_probe_executable_sha256': sha(run / 'type-layout-probe-v5'),
    'shared_storage_types': layouts, 'device_attributes': device,
    'shared_storage_size_supported_by_optin_attribute': shared_fits,
    'n192_kernels': resources, 'c010_kernels_static': parent,
    'interpretation': 'Actual object resource fields plus compile-time SharedStorage sizes. Not active occupancy utilization, cache traffic, numeric correctness or performance.',
    'r060_h32_admitted': False,
    'r061_static_resource_gate': shared_fits,
    'forward_count': 0, 'formal_correctness_records': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'failed_host_probe_logs_retained': ['type-layout-v1.log', 'type-layout-v2.log',
                                         'type-layout-v3.log', 'type-layout-v4.log'],
}
(run / 'resource-audit-v1.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
assert shared_fits, 'Reject N192 before any forward: unsupported shared-storage config'
