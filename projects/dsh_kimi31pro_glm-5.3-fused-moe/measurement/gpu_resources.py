import json, torch
props = torch.cuda.get_device_properties(0)
keys = ['shared_memory_per_block', 'shared_memory_per_block_optin', 'shared_memory_per_multiprocessor', 'shared_memory_per_block_optin_smem', 'regs_per_block', 'max_threads_per_multiprocessor', 'max_threads_per_block', 'multi_processor_count']
values = {key: getattr(props, key, None) for key in keys}
values['L2_cache_size'] = getattr(props, 'L2_cache_size', None)
values['cuda_capability'] = torch.cuda.get_device_capability(0)
print(json.dumps(values, indent=2))
