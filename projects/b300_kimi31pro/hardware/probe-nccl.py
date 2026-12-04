#!/usr/bin/env python3
"""Exercise the production NCCL paths with 8 ranks per reserved host."""

import argparse
from datetime import timedelta
import json
import os
import socket
import statistics

import torch
import torch.distributed as dist


def collect(operations, world, device, sizes, repeats):
    def profile(operation, run, size):
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            run()
        end.record()
        end.synchronize()
        seconds = start.elapsed_time(end) / (1000 * repeats)
        values = [None] * world
        dist.all_gather_object(values, seconds)
        if dist.get_rank() == 0:
            print(json.dumps({
                "operation": operation, "message_bytes": size,
                "iterations": repeats, "rank_average_seconds": values,
                "pessimistic_alg_gib_s": size / max(values) / (1024 ** 3),
                "median_rank_alg_gib_s": size / statistics.median(values) / (1024 ** 3),
            }), flush=True)

    for size in sizes:
        # The headline byte counts describe logical tensor lengths per operation.
        full = torch.zeros(size // 4, device=device, dtype=torch.float32)
        shard = torch.zeros(full.numel() // world, device=device, dtype=torch.float32)
        for name in operations:
            if name == "all_reduce":
                profile(name, lambda: dist.all_reduce(full), size)
            elif name == "all_gather":
                profile(name, lambda: dist.all_gather_into_tensor(full, shard), size)
            else:
                profile(name, lambda: dist.reduce_scatter_tensor(shard, full), size)


def verify_collective_values(rank, world, device):
    value = torch.tensor([rank + 1], device=device, dtype=torch.float32)
    gathered = torch.empty(world, device=device, dtype=torch.float32)
    dist.all_gather_into_tensor(gathered, value)
    expected = torch.arange(1, world + 1, device=device, dtype=torch.float32)
    if not torch.equal(gathered, expected):
        raise RuntimeError(f"all-gather result mismatch on rank {rank}")
    scattered = torch.empty_like(value)
    dist.reduce_scatter_tensor(scattered, gathered)
    if scattered.item() != (rank + 1) * world:
        raise RuntimeError(f"reduce-scatter result mismatch on rank {rank}")
    dist.all_reduce(value)
    if value.item() != world * (world + 1) // 2:
        raise RuntimeError(f"all-reduce result mismatch on rank {rank}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 50:
        parser.error("--repeats must be between 1 and 50")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    world = int(os.environ["WORLD_SIZE"])
    if world not in (8, 16) or local_world != 8 or torch.cuda.device_count() != 8:
        raise SystemExit("Expected 8 local GPU ranks and an 8- or 16-rank world")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        identity = {
            "rank": rank, "node": socket.gethostname(), "local_rank": local_rank,
            "device": torch.cuda.get_device_name(device),
        }
        identities = [None] * world
        dist.all_gather_object(identities, identity)
        if len({entry["node"] for entry in identities}) != world // 8:
            raise RuntimeError("Rendezvous did not span the requested number of nodes")
        verify_collective_values(rank, world, device)
        if rank == 0:
            print(json.dumps({"world": world, "torch": torch.__version__,
                              "nccl": torch.cuda.nccl.version(), "ranks": identities,
                              "correctness": "pass"}), flush=True)
        collect(("all_reduce", "all_gather", "reduce_scatter"), world, device,
                (1 << 20, 16 << 20, 64 << 20), args.repeats)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
