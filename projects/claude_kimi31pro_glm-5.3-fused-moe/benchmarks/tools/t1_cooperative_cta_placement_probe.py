"""Observe two R057 cooperative CTA placements; this does not run or time a GEMM."""
import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

assert os.environ.get('CUDA_VISIBLE_DEVICES') == 'GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
import torch
from torch.utils.cpp_extension import load


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    assert run.name == 'r057-t1-mma-cooperative-balanced-w2'
    build = run / 'build-placement-v1'
    output = run / 'placement-v1.json'
    assert not output.exists()
    build.mkdir(parents=True, exist_ok=True)
    tools = Path(__file__).resolve().parent
    cuda = tools / 't1_cooperative_cta_placement_probe.cu'
    assert torch.cuda.device_count() == 1
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid) == 'd1c82c9d-b0e0-c004-0aa0-9998d4dffa36'
    assert properties.multi_processor_count == 188
    ext = load(name='r057_t1_cooperative_cta_placement_v1', sources=[str(cuda)],
               build_directory=str(build), extra_cflags=['-O3'],
               extra_cuda_cflags=['-O3', '-lineinfo'], verbose=True)
    resources = ext.resources()
    report = {
        'kind': 'auxiliary_cooperative_cta_smid_placement',
        'not_a_gemm_candidate': True, 'not_official_score': True,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'device_uuid': str(properties.uuid), 'multiprocessors': properties.multi_processor_count,
        'source': str(cuda), 'source_sha256': sha(cuda),
        'resources': {'keys': ['registers', 'theoretical_blocks_per_sm', 'cooperative',
                               'shared_per_block', 'multiprocessor_count'],
                      'values': resources},
        'purpose': 'One initial SMID per thread-0 physical CTA; no hardware counter, no GEMM, no timing and no active-occupancy-utilization claim.',
        'observations': [],
    }
    for blocks in (576, 1128):
        with torch.device('cuda:0'):
            smids = torch.empty(blocks, dtype=torch.int32)
            ext.launch(smids, blocks)
            smids_host = smids.cpu().tolist()
        counts = collections.Counter(smids_host)
        histogram = collections.Counter(counts.values())
        observation = {'blocks': blocks, 'raw_smids': smids_host,
                       'unique_smids_observed': len(counts),
                       'ctas_per_observed_smid': {str(key): value for key, value in sorted(counts.items())},
                       'smid_count_by_ctas': {str(key): value for key, value in sorted(histogram.items())}}
        assert sum(counts.values()) == blocks
        assert all(0 <= smid < properties.multi_processor_count for smid in smids_host)
        assert not histogram[0]
        report['observations'].append(observation)
    assert resources[2] == 1 and resources[1] * resources[4] >= 1128
    full = report['observations'][1]
    assert full['ctas_per_observed_smid']
    assert max(full['ctas_per_observed_smid'].values()) <= resources[1]
    report['interpretation_limit'] = (
        'Observed SMIDs belong to this separate launch_bounds(256,6) cooperative microkernel only. '
        'They do not establish which pipeline phases execute, whether SM issue slots are busy, '
        'or actual active occupancy/Dram bandwidth of the R056/R057 GEMM objects.')
    output.write_text(json.dumps(report, indent=2) + '\n')
    object_path = build / 't1_cooperative_cta_placement_probe.cuda.o'
    print(json.dumps({'object_sha256': sha(object_path),
                      'resources': resources,
                      'observations': [{key: value for key, value in item.items()
                                        if key not in ('raw_smids', 'ctas_per_observed_smid')}
                                       for item in report['observations']],
                      'formal_correctness_records': 0, 'formal_timing_samples': 0}, indent=2))


if __name__ == '__main__':
    main()
