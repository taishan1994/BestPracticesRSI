"""Dump actual N64 object resources/SASS and apply static rejection checks only."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import subprocess

run = Path(__file__).resolve().parent
project = run.parents[1]
build_result = json.loads((run / 'build-result-v1.json').read_text())
build = run / 'build-n64-sm120-v1'
obj, extension = build / 'moe_fused_silu.cuda.o', build / 'glm52_moe_n64_prototype.so'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert build_result['forward_count'] == 0 and build_result['compile_attempt_count'] == 1
assert sha(obj) == build_result['object_sha256']
assert sha(extension) == build_result['extension_sha256']
assert sha(project / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe_n64_prototype/moe_fused_silu.cu') == build_result['source_sha256']['moe_fused_silu.cu']
cuobjdump = '/usr/local/cuda-13.2/bin/cuobjdump'
resource = run / 'n64-resource-sm120-v1.log'
sass_path = run / 'n64-sass-sm120-v1.log'
resource_text = subprocess.run([cuobjdump, '--dump-resource-usage', str(obj)],
                               check=True, text=True, capture_output=True).stdout
sass = subprocess.run([cuobjdump, '--dump-sass', str(obj)],
                      check=True, text=True, capture_output=True).stdout
resource.write_text(resource_text)
sass_path.write_text(sass)
resources = []
for match in re.finditer(
        r' Function (\S+):\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',
        resource_text):
    name, reg, stack, shared, local = match.groups()
    if name.startswith('_ZN7cutlass6KernelINS_4gemm6kernel11GemmGroupedI'):
        assert 'GemmShapeILi128ELi64ELi32E' in name
        resources.append({'symbol': name, 'registers': int(reg), 'stack': int(stack),
                          'static_shared_bytes': int(shared), 'local_bytes': int(local),
                          'kind': 'pair_reducing_w1' if 'PairReducingEpilogue' in name else 'ordinary_w2'})
assert len(resources) == 2 and {r['kind'] for r in resources} == {'pair_reducing_w1', 'ordinary_w2'}
starts = list(re.finditer(r'^\s*Function : (\S+)\s*$', sass, re.MULTILINE))
sections = {}
for index, match in enumerate(starts):
    end = starts[index + 1].start() if index + 1 < len(starts) else len(sass)
    sections[match.group(1)] = sass[match.start():end]
for resource_record in resources:
    section = sections[resource_record['symbol']]
    kinds = re.findall(r'\bHMMA\.([A-Za-z0-9.]+)', section)
    resource_record['hmma_static_instruction_kinds'] = dict(Counter(kinds))
    resource_record['hmma_static_instructions'] = sum(Counter(kinds).values())
    resource_record['has_stack_local_ldst'] = bool(re.search(r'\b(?:LDL|STL)\b', section))
    assert kinds and set(kinds) == {'16816.F32.BF16'}
    assert resource_record['registers'] <= 255 and resource_record['stack'] == 0
    assert resource_record['local_bytes'] == 0 and not resource_record['has_stack_local_ldst']
report = {
    'kind': 'r068_n64_static_resource_and_sass_dump',
    'tool': cuobjdump,
    'commands': [[cuobjdump, '--dump-resource-usage', str(obj)],
                 [cuobjdump, '--dump-sass', str(obj)]],
    'raw_resource_sha256': sha(resource), 'raw_sass_sha256': sha(sass_path),
    'source_sha256': build_result['source_sha256'],
    'object_sha256': sha(obj), 'extension_sha256': sha(extension),
    'kernels': resources,
    'static_gate_pass': True, 'forward_count': 0, 'timing_samples': 0,
    'formal_correctness_records': 0, 'candidate_created': False,
    'official_peak_fraction': None,
    'interpretation': 'Actual SM120 object resources and static opcode membership only. Not dynamic counts, active occupancy, numerical correctness, cache/DRAM/stall measurements, or performance.',
}
out = run / 'resource-audit-v1.json'
assert not out.exists()
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
