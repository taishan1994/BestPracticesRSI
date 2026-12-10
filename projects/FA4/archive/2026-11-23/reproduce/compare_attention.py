"""Compare two FA4-compatible Attention source trees on the frozen 285 cases.

Use one visible CUDA device and the same Python/CUDA environment for both trees.
The two entry points accept the FA4 _flash_attn_fwd ABI and return (O, LSE, ...).
Each implementation runs exactly five timed forwards per case after warmup.
"""

import argparse
import csv
import importlib
import importlib.machinery
import importlib.util
from itertools import accumulate
import json
import math
import os
from pathlib import Path
from statistics import geometric_mean, mean
import subprocess
import sys
import tempfile
import time

import torch


REPEATS = 5
MIB = 1024**2


def load_entry(source, entry):
    module_name, separator, attr = entry.partition(":")
    if not separator or not module_name or not attr:
        raise ValueError(f"Expected module:function, got {entry!r}")
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise ValueError(f"Expected a source directory: {source}")
    if module_name.startswith("flash_attn."):
        package = source if (source / "cute").is_dir() else source / "flash_attn"
        if not (package / "cute").is_dir():
            raise ValueError(f"No flash_attn/cute under {source}")
        # Load the CuTe source directly, as in the archived FA4 reference runner.
        spec = importlib.machinery.ModuleSpec("flash_attn", None, is_package=True)
        spec.submodule_search_locations = [str(package)]
        sys.modules["flash_attn"] = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(source))
    module = importlib.import_module(module_name)
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise ValueError(f"{module_name} was imported from {module.__file__}, outside {source}")
    function = getattr(module, attr)
    if not callable(function):
        raise TypeError(f"{entry} is not callable")
    return function


def make_inputs(case, device):
    batch, heads, kv_heads, dim = (case[k] for k in ("batch", "h", "hk", "d"))
    generator = torch.Generator(device=device).manual_seed(case["seed"])
    dtype = getattr(torch, case["dtype"])

    def rand(shape):
        return torch.randn(shape, generator=generator, device=device, dtype=dtype)

    def ints(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    options = {"causal": case["causal"], "num_splits": case.get("num_splits", 0),
               "pack_gqa": case.get("pack_gqa"), "return_lse": True}
    if case["phase"] == "prefill":
        length = case["length"]
        prefix = (batch, length)
        if case["layout"] == "varlen":
            lengths = case["lengths"]
            prefix = (sum(lengths),)
            offsets = ints([0, *accumulate(lengths)])
            options.update(cu_seqlens_q=offsets, cu_seqlens_k=offsets,
                           max_seqlen_q=length, max_seqlen_k=length)
        window = case["left"]
        options.update(window_size_left=window, window_size_right=0 if window is not None else None)
        q = rand((*prefix, heads, dim))
        kv_shape = (*prefix, kv_heads, dim)
    else:
        capacity, page = case["capacity"], case["page"]
        q = rand((batch, heads, dim))
        table = None
        if page:
            pages = capacity // page
            kv_shape = (batch * pages, page, kv_heads, dim)
            table = torch.randperm(batch * pages, generator=generator, dtype=torch.int32,
                                   device=device).view(batch, pages)
        else:
            kv_shape = (batch, capacity, kv_heads, dim)
        options.update(cu_seqlens_q=torch.arange(batch + 1, device=device, dtype=torch.int32),
                       seqused_k=ints(case["lengths"]), page_table=table,
                       max_seqlen_q=1, max_seqlen_k=capacity)
    return (q, rand(kv_shape), rand(kv_shape)), options


def clock_allowed(clock, required_sm, required_mem):
    return all(not target or actual == target for actual, target in zip(clock, (required_sm, required_mem)))


def worker(source, entry, device, warmup, flush_mib, eager, clock_uuid, required_sm, required_mem):
    # Keep native/library stdout away from the controller's JSON pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1) as replies:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        device = torch.device("cuda", device)
        torch.cuda.set_device(device)
        attention = load_entry(Path(source), entry)
        read_clock = None
        if clock_uuid:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByUUID(clock_uuid)
            def read_clock():
                return (pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
                        pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
        props = torch.cuda.get_device_properties(device)
        l2 = getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0) or 0
        flush_bytes = flush_mib * MIB if flush_mib else max(256 * MIB, 2 * l2)
        if l2 and flush_bytes < 2 * l2:
            raise ValueError(f"Cache buffer must be at least {math.ceil(2*l2/MIB)} MiB on this GPU")
        with torch.inference_mode():
            scratch = torch.zeros(flush_bytes // 4, device=device, dtype=torch.int32)
            scratch.add_(1)
            torch.cuda.synchronize(device)
            print(json.dumps({"flush_bytes": flush_bytes}), file=replies)
            call = graph = result = None
            for line in sys.stdin:
                task = json.loads(line)
                action = task["action"]
                if action == "prepare":
                    # Release the preceding case and its graph pool before allocating the next.
                    call = graph = result = inputs = kwargs = None
                    inputs, kwargs = make_inputs(task["case"], device)
                    kwargs["out"] = torch.empty_like(inputs[0])

                    def call():
                        return attention(*inputs, **kwargs)

                    for _ in range(warmup):
                        result = call()
                    torch.cuda.synchronize(device)
                    if not eager:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            result = call()
                    reply = {}
                elif action == "time":
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    scratch.add_(1)
                    if read_clock:
                        torch.cuda.current_stream(device).synchronize()
                    before = read_clock() if read_clock else (None, None)
                    if not clock_allowed(before, required_sm, required_mem):
                        reply = {"us": None, "sm_mhz": [before[0], None], "mem_mhz": [before[1], None]}
                    else:
                        start.record()
                        if graph is None:
                            result = call()
                        else:
                            graph.replay()
                        end.record()
                        end.synchronize()
                        after = read_clock() if read_clock else (None, None)
                        reply = {"us": start.elapsed_time(end) * 1000,
                                 "sm_mhz": [before[0], after[0]], "mem_mhz": [before[1], after[1]]}
                elif action == "output":
                    if not isinstance(result, (tuple, list)) or len(result) < 2:
                        raise TypeError("Attention must return (output, LSE, ...)")
                    torch.save(tuple(t.detach().cpu().contiguous() for t in result[:2]), task["path"])
                    reply = {}
                else:
                    raise ValueError(f"Unknown action: {action}")
                print(json.dumps(reply, allow_nan=False), file=replies)


def recv(process):
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"Attention worker exited or closed its pipe (exit={process.poll()}); see stderr")
    return json.loads(line)


def send(process, action, **args):
    process.stdin.write(json.dumps(dict(action=action, **args)) + "\n")
    process.stdin.flush()
    return recv(process)


def compare_tensor(left, right, atol, rtol, allow_inf=False):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False, False, math.inf, None
    # Compare in bounded CPU chunks. Matching +/-Inf is allowed for masked LSE rows.
    left, right = left.view(-1), right.view(-1)
    bitwise, peak, mismatches = True, 0.0, 0
    for a, b in zip(left.split(1 << 20), right.split(1 << 20), strict=True):
        exact_bits = torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        bitwise &= exact_bits
        af, bf = a.float(), b.float()
        finite = af.isfinite() & bf.isfinite()
        delta = torch.where(finite, (af - bf).abs(), 0)
        match = (finite & (delta <= atol + rtol * torch.maximum(af.abs(), bf.abs())))
        if allow_inf:
            match |= af.isinf() & (af == bf)
        mismatches += int((~match).sum())
        peak = max(peak, float(delta.max())) if delta.numel() else peak
        if not (finite | (allow_inf & af.isinf() & (af == bf))).all():
            peak = math.inf
    return mismatches == 0, bitwise, peak, mismatches


def load_cases(directory):
    for phase, filename, expected in (("prefill", "forward.json", 165), ("decode", "decode.json", 120)):
        cases = json.loads((directory / filename).read_text(encoding="utf-8"))["cases"]
        if len(cases) != expected or len({c["id"] for c in cases}) != expected:
            raise ValueError(f"Expected {expected} distinct {phase} cases in {directory / filename}")
        yield from (dict(case, phase=phase) for case in cases)


def run(args):
    cases = [c for c in load_cases(args.cases_dir) if args.phase in ("all", c["phase"])]
    if args.case:
        selected = set(args.case)
        cases = [c for c in cases if c["id"] in selected]
        if {c["id"] for c in cases} != selected:
            raise ValueError("One or more requested case IDs were not found in the selected phases")
    processes = []
    scores = {"prefill": [], "decode": []}
    failures = 0
    fields = ["phase", "id", "baseline_mean_us", "candidate_mean_us", "speedup",
              "baseline_samples_us", "candidate_samples_us", "output_match", "output_bitwise_equal",
              "max_abs_output_diff", "output_mismatches", "lse_match", "lse_bitwise_equal",
              "max_abs_lse_diff", "lse_mismatches", "cache_flush_bytes",
              "baseline_sm_mhz", "candidate_sm_mhz", "baseline_mem_mhz", "candidate_mem_mhz",
              "baseline_clock_rejections", "candidate_clock_rejections", "matched_clock_samples", "matched_clock_speedup"]
    try:
        for source, entry in ((args.baseline, args.baseline_entry), (args.candidate, args.candidate_entry)):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(source.resolve()), entry,
                   str(args.device), str(args.warmup), str(args.flush_mib), str(int(args.eager)),
                   args.clock_gpu_uuid or "", str(args.require_sm_mhz), str(args.require_mem_mhz)]
            processes.append(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               text=True, encoding="utf-8", bufsize=1))
        buffers = [recv(p)["flush_bytes"] for p in processes]
        if buffers[0] != buffers[1]:
            raise RuntimeError("The two workers have different cache flush buffers")
        with tempfile.TemporaryDirectory(prefix="attention-compare-") as tmp, args.csv.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            paths = [str(Path(tmp) / f"{i}.pt") for i in range(2)]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for index, case in enumerate(cases):
                for process in processes:
                    send(process, "prepare", case=case)
                times, clocks, mem = [[], []], [[], []], [[], []]
                rejected = [0, 0]
                for rep in range(REPEATS):
                    first = (index + rep) % 2
                    for i in (first, 1 - first):
                        for attempt in range(120):
                            sample = send(processes[i], "time")
                            sm, memory = sample["sm_mhz"], sample["mem_mhz"]
                            if sample["us"] is not None and clock_allowed(
                                (sm[1], memory[1]), args.require_sm_mhz, args.require_mem_mhz
                            ):
                                times[i].append(sample["us"])
                                clocks[i].append(sm)
                                mem[i].append(memory)
                                break
                            rejected[i] += 1
                            if (attempt + 1) % 15 == 0:
                                time.sleep(min(8.0, (attempt + 1) / 15))
                        else:
                            raise RuntimeError(f"Unstable required GPU clocks in {case['id']}, "
                                               f"implementation {i}: SM {sm}, memory {memory}")
                if not all(math.isfinite(t) and t > 0 for samples in times for t in samples):
                    raise RuntimeError(f"Invalid CUDA event timing in {case['id']}: {times}")
                for i, process in enumerate(processes):
                    send(process, "output", path=paths[i])
                left, right = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in paths]
                o = compare_tensor(left[0], right[0], args.atol, args.rtol)
                lse = compare_tensor(left[1], right[1], args.lse_atol, args.lse_rtol, allow_inf=True)
                del left, right
                a, b = map(mean, times)
                gain = a / b
                matched_clock = [
                    i for i, (ca, cb) in enumerate(zip(*clocks, strict=True))
                    if None not in ca + cb and len(set(ca + cb)) == 1
                ]
                matched_speedup = (
                    mean(times[0][i] for i in matched_clock) / mean(times[1][i] for i in matched_clock)
                    if matched_clock else None
                )
                matched = o[0] and lse[0]
                if matched:
                    scores[case["phase"]].append(gain)
                else:
                    failures += 1
                row = dict(zip(fields, (
                    case["phase"], case["id"], a, b, gain, json.dumps(times[0]), json.dumps(times[1]),
                    *o, *lse, buffers[0], json.dumps(clocks[0]), json.dumps(clocks[1]),
                    json.dumps(mem[0]), json.dumps(mem[1]), *rejected, len(matched_clock), matched_speedup,
                ), strict=True))
                writer.writerow(row)
                file.flush()
                status = "OK" if matched else "MISMATCH"
                print(f"{case['id']}  {a:.3f} / {b:.3f} us  {gain:.4f}x  {status}", flush=True)
    finally:
        for process in processes:
            if process.stdin:
                process.stdin.close()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdout:
                process.stdout.close()

    geomeans = {phase: geometric_mean(vals) for phase, vals in scores.items() if vals}
    if failures:
        print(f"Output mismatches: {failures}. Phase summaries include matching cases only.", file=sys.stderr)
    for phase, value in geomeans.items():
        print(f"{phase}: {value:.4f}x (geometric mean, {len(scores[phase])} cases)")
    if len(geomeans) == 2 and not failures:
        print(f"Phase-balanced overall: {geometric_mean(geomeans.values()):.4f}x")
    print(f"Results: {args.csv.resolve()}")
    return int(bool(failures))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, source, entry, device, warmup, flush, eager, clock_uuid, sm, mem = sys.argv
        worker(source, entry, int(device), int(warmup), int(flush), bool(int(eager)), clock_uuid, int(sm), int(mem))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline repo or flash_attn directory")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate repo or flash_attn directory")
    default = "flash_attn.cute.interface:_flash_attn_fwd"
    parser.add_argument("--baseline-entry", default=default, help="Adapter as module:function")
    parser.add_argument("--candidate-entry", default=default, help="Adapter as module:function")
    parser.add_argument("--cases-dir", type=Path, default=Path(__file__).resolve().parents[1] / "cases")
    parser.add_argument("--phase", choices=("all", "prefill", "decode"), default="all")
    parser.add_argument("--case", action="append", help="Run only this case ID; may be repeated")
    parser.add_argument("--device", type=int, default=0, help="Logical CUDA index after CUDA_VISIBLE_DEVICES")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed calls per implementation per case")
    parser.add_argument("--flush-mib", type=int, default=0, help="Cache scrub buffer; 0 auto-sizes it")
    parser.add_argument("--clock-gpu-uuid", help="Record NVML SM clocks before/after each timing; requires pynvml")
    parser.add_argument("--require-sm-mhz", type=int, default=0, help="Reject samples outside this SM frequency")
    parser.add_argument("--require-mem-mhz", type=int, default=0, help="Reject samples outside this memory frequency")
    parser.add_argument("--eager", action="store_true", help="Time eager forwards instead of single-forward CUDA graphs")
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--lse-atol", type=float, default=2e-4)
    parser.add_argument("--lse-rtol", type=float, default=2e-5)
    parser.add_argument("--csv", type=Path, default=Path("attention_compare.csv"))
    args = parser.parse_args()
    if args.device < 0 or args.warmup < 1 or args.flush_mib < 0:
        parser.error("device and flush size must be nonnegative, and warmup must be positive")
    if any(not math.isfinite(x) or x < 0 for x in (args.atol, args.rtol, args.lse_atol, args.lse_rtol)):
        parser.error("comparison tolerances must be finite and nonnegative")
    if min(args.require_sm_mhz, args.require_mem_mhz) < 0:
        parser.error("required frequencies must be nonnegative")
    if (args.require_sm_mhz or args.require_mem_mhz) and not args.clock_gpu_uuid:
        parser.error("required frequencies need --clock-gpu-uuid")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
