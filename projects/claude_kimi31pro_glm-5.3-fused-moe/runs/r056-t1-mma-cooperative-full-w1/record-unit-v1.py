"""Record the actual R056 unit result and exact source/object identity, not a score."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / 'source-audit-v1.json').read_text())
static = json.loads((run / 'compile-resource-v2.json').read_text())
correction = json.loads((run / 'static-parser-correction-v1.json').read_text())
log = run / 'unit-v1.log'
launcher = json.loads((run / 'unit-v1.log.launcher.json').read_text())
text = log.read_text()
assert launcher['exit_code'] == 0
assert re.search(r'Ran 1 test in ([0-9.]+)s', text), text
assert re.search(r'^OK$', text, re.MULTILINE), text
assert 'FAILED' not in text and 'ERROR:' not in text and 'skipped=' not in text
assert launcher['environment_overrides'] == {
    'CUDA_VISIBLE_DEVICES': 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36',
    'TORCH_CUDA_ARCH_LIST': '12.0'}
for kind in ('cuda', 'driver', 'unit'):
    canonical = (root if kind == 'unit' else project) / audit['canonical'][kind]
    assert sha(canonical) == sha(run / audit['frozen'][kind]) == audit['source_sha256'][kind + '_sha256']
assert static['passed'] and correction['passed'] and correction['source_and_cuda_object_unchanged']
assert correction['forward_calls'] == 0 and correction['formal_correctness_records'] == 0
assert correction['formal_timing_samples'] == 0
assert static['resources_api'] == {'num_regs': 40, 'theoretical_max_active_blocks_per_sm': 6,
    'local_bytes': 0, 'static_shared_bytes': 32, 'max_threads_per_block': 256,
    'cooperative_device': 1, 'multiprocessor_count': 188,
    'cooperative_grid_blocks': 1128, 'cooperative_grid_fits': 1}
assert len(static['fused_hmma_records']) == 8
assert len(static['grid_membar_instructions']) == 3
assert len(static['grid_divergence_reconvergence_branches']) == 5
source = (project / audit['canonical']['cuda']).read_text()
assert source.count('grid.sync();') == 3 and source.count('cudaLaunchCooperativeKernel(') == 1
unit_source = (root / audit['canonical']['unit']).read_text()
for marker in ('R056_TEST_BUILD_DIR', 'workspace.fill_(0xA5)', 'for _ in range(16)',
               'x.mul_(1.25)', 'ids[0, 0] = 17',
               'for route, expert in ((0, 13), (8, None))',
               'self.assertEqual(values[7], 1128)'):
    assert marker in unit_source
assets = static['build']['artifacts']
for name in ('object', 'shared_object'):
    path = run / assets[name]['path']
    assert sha(path) == assets[name]['sha256']
assert correction['object_sha256'] == assets['object']['sha256']
assert correction['shared_object_sha256'] == assets['shared_object']['sha256']
assert sha(project / 'AGENTS.md') == 'd152e5a4b3bb2c8e1cc332f7d54a2685d95a53ebf03056bc94e04443d7feb912'
result = {
    'status': 'unit_passed_only_not_h20a_or_official_score', 'round': 56,
    'hypothesis': audit['hypothesis'],
    'test_count': 1,
    'test_elapsed_seconds': float(re.search(r'Ran 1 test in ([0-9.]+)s', text).group(1)),
    'skip': False, 'log_exit_code': 0, 'unit_log_sha256': sha(log),
    'unit_launcher_sha256': sha(run / 'unit-v1.log.launcher.json'),
    'source_audit_sha256': sha(run / 'source-audit-v1.json'),
    'static_resource_report_sha256': sha(run / 'compile-resource-v2.json'),
    'static_parser_correction_sha256': sha(run / 'static-parser-correction-v1.json'),
    'unit_source_sha256': audit['source_sha256']['unit_sha256'],
    'object': assets['object'], 'shared_object': assets['shared_object'],
    'resources': static['cuobjdump_resource_usage'],
    'cooperative_api_resources': static['resources_api'],
    'cooperative_forward_executed': True, 'grid_wide_dependency_boundaries': 3,
    'cooperative_launch_api': 'cudaLaunchCooperativeKernel on current CUDA stream',
    'physical_grid': [1128, 1, 1], 'w1_virtual_grid': [576, 2, 1],
    'repeat_calls': 16, 'workspace_poison_before_every_repeat': True,
    'deterministic_outputs_and_independent_storage_verified': True,
    'fresh_input_and_route_verified': True, 'partial_dependencies_verified': True,
    'intermediate_hidden_down_and_output_verified_against_independent_reference': True,
    'duplicate_and_unselected_expert_routes_exercised': True,
    'non_origin_and_k2032_2048_pack_coordinates_verified': True,
    'w1_misalignment_rejected_before_forward': True,
    'w1_independent_chains_in_compiled_body': 1, 'w1_unroll_factor': 2,
    'resource_is_theoretical_not_measured_active_occupancy': True,
    'hardware_counter_measured': False,
    'static_gate_note': 'Initial exact-three-BRA.DIV heuristic failed and is retained. Existing object was independently checked for three grid barrier protocols, five CTA-collective slow paths and two post-third-grid EXIT instructions.',
    'first_unit_attempt': {'log': 'unit-v1.log', 'execution_verified': True,
                           'h20_formal_probe_started_before_this_record': False},
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'knowledge_uses': [],
}
assert not (run / 'unit-v1-result.json').exists()
(run / 'unit-v1-result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
