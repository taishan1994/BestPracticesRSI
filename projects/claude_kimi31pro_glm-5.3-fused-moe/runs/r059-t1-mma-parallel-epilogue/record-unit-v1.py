"""Record the actual R059 unit result and immutable CUDA object identity."""
from pathlib import Path
import hashlib
import json
import re


run = Path(__file__).resolve().parent
project = run.parents[1]
root = project.parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = json.loads((run / 'source-audit-v2.json').read_text())
static = json.loads((run / 'compile-resource-v1.json').read_text())
semantic = json.loads((run / 'synchronization-result-v1.json').read_text())
log = run / 'unit-v1.log'
launcher = json.loads((run / 'unit-v1.log.launcher.json').read_text())
text = log.read_text()
assert launcher['exit_code'] == 0
assert re.search(r'Ran 1 test in ([0-9.]+)s', text), text
assert re.search(r'^OK$', text, re.MULTILINE), text
assert 'FAILED' not in text and 'ERROR:' not in text and 'skipped=' not in text
assert launcher['environment_overrides'] == {
    'CUDA_VISIBLE_DEVICES': 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36',
    'TORCH_CUDA_ARCH_LIST': '12.0',
    'R059_TEST_BUILD_DIR': str(run / 'build-unit-v1')}
for kind in ('cuda', 'driver', 'unit'):
    canonical = (root if kind == 'unit' else project) / audit['canonical'][kind]
    assert sha(canonical) == sha(run / audit['frozen'][kind]) == audit['source_sha256'][kind + '_sha256']
assert static['passed'] and semantic['passed'] and semantic['source_and_cuda_object_unchanged']
assert semantic['forward_calls'] == semantic['formal_correctness_records'] == semantic['formal_timing_samples'] == 0
assert static['resources_api']['num_regs'] <= 40
assert static['resources_api']['theoretical_max_active_blocks_per_sm'] >= 6
for key, expected in {'local_bytes': 0, 'static_shared_bytes': 32, 'max_threads_per_block': 256,
                      'cooperative_device': 1, 'multiprocessor_count': 188,
                      'cooperative_grid_blocks': 1128, 'cooperative_grid_fits': 1}.items():
    assert static['resources_api'][key] == expected, (key, static['resources_api'][key])
assert len(static['fused_hmma_records']) == 8
assert len(static['grid_membar_instructions']) == 3
assert len(static['grid_divergence_reconvergence_branches']) >= 2
assert len(semantic['grid_barrier_protocols']) == 3
assert len(semantic['divergence_reconvergence_paths']) == len(static['grid_divergence_reconvergence_branches'])
source = (project / audit['canonical']['cuda']).read_text()
assert source.count('this_grid().sync();') == 3 and source.count('cudaLaunchCooperativeKernel(') == 1
unit_source = (root / audit['canonical']['unit']).read_text()
for marker in ('R059_TEST_BUILD_DIR', 'build-unit-v1', 'workspace.fill_(0xA5)',
               'for _ in range(16)', 'x.mul_(1.25)', 'ids[0, 0] = 17',
               'expected_hidden[route:route+1, split*i//2:(split+1)*i//2]',
               'for half, k_group, n_tile in ((0, 7, 3), (1, 63, 7))',
               'self.assertEqual(values[7], 1128)',
               'finish_map', 'combine_map', 'mma8parallelepilogue'):
    assert marker in unit_source, marker
assets = static['build']['artifacts']
for name in ('object', 'shared_object'):
    path = run / assets[name]['path']
    assert path.stat().st_size == assets[name]['bytes'] and sha(path) == assets[name]['sha256']
assert semantic['object_sha256'] == assets['object']['sha256']
for asset in assets.values():
    path = run / asset['path']
    assert path.stat().st_size == asset['bytes'] and sha(path) == asset['sha256']
result = {
    'status': 'unit_passed_only_not_h20a_or_official_score', 'round': 59,
    'hypothesis': audit['hypothesis'],
    'test_count': 1, 'test_elapsed_seconds': float(re.search(r'Ran 1 test in ([0-9.]+)s', text).group(1)),
    'skip': False, 'log_exit_code': 0, 'unit_log_sha256': sha(log),
    'unit_launcher_sha256': sha(run / 'unit-v1.log.launcher.json'),
    'source_audit_sha256': sha(run / 'source-audit-v2.json'),
    'complete_finish_18432_and_combine_4096_element_bijections_verified': True,
    'static_resource_report_sha256': sha(run / 'compile-resource-v1.json'),
    'synchronization_report_sha256': sha(run / 'synchronization-result-v1.json'),
    'source_sha256': audit['source_sha256'],
    'object': assets['object'], 'shared_object': assets['shared_object'],
    'resources': static['cuobjdump_resource_usage'],
    'cooperative_api_resources': static['resources_api'],
    'cooperative_forward_executed': True, 'grid_wide_dependency_boundaries': 3,
    'cooperative_launch_api': 'cudaLaunchCooperativeKernel on current CUDA stream',
    'physical_grid': [1128, 1, 1], 'w1_virtual_grid': [576, 2, 1], 'w2_virtual_grid': [576, 2, 1],
    'expected_forward_sequence_length': 19,
    'repeat_calls': 16, 'workspace_poison_before_every_repeat': True,
    'deterministic_outputs_and_independent_storage_verified': True,
    'fresh_input_and_route_verified': True,
    'w1_and_w2_low_high_fp32_partial_dependencies_verified': True,
    'intermediate_hidden_down_and_output_verified_against_independent_reference': True,
    'duplicate_and_unselected_expert_routes_exercised': True,
    'non_origin_and_w2_half_boundary_pack_coordinates_verified': True,
    'w1_misalignment_rejected_before_forward': True,
    'resource_is_theoretical_not_measured_active_occupancy': True,
    'hardware_counter_measured': False,
    'retained_failures': {
        'host_syntax_and_write_text_preparation_errors': True,
        'unexecuted_unit_stale_extension_variant_and_checker_audit_binding_repaired': True,
        'no_executed_r059_unit_failure_is_hidden_by_this_pass_record': True},
    'formal_correctness_records': 0, 'formal_timing_samples': 0,
    'candidate_created': False, 'official_peak_fraction': None,
    'knowledge_uses': [],
}
output = run / 'unit-v1-result.json'
assert not output.exists()
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
