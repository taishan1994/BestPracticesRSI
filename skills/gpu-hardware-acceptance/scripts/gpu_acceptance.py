#!/usr/bin/env python3
"""NVIDIA server inventory and opt-in acceptance benchmarks on Linux."""

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path


def command(*args, timeout=20):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=True, timeout=timeout).stdout


def inventory(report, args):
    fields = ("index,uuid,name,memory.total,memory.free,utilization.gpu,"
              "pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,"
              "pcie.link.width.current,pcie.link.width.max")
    rows = csv.reader(command("nvidia-smi", "--query-gpu=" + fields,
                              "--format=csv,noheader,nounits").splitlines(),
                      skipinitialspace=True)
    report["gpus"] = [dict(zip(fields.split(","), row)) for row in rows if row]
    report["topology"] = command("nvidia-smi", "topo", "-m")
    report["rdma_ports"] = []
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        row = {"device": port.parents[1].name, "port": port.name}
        for field in ("state", "phys_state", "link_layer", "rate"):
            try:
                row[field] = (port / field).read_text().strip()
            except OSError:
                row[field] = None
        report["rdma_ports"].append(row)
        if args.rdma_prefix and row["device"].startswith(args.rdma_prefix):
            key = f"rdma.{row['device']}.{row['port']}"
            rate = re.match(r"(\d+(?:\.\d+)?)\s+Gb/sec", row["rate"] or "")
            if rate:
                metric(report, key + ".link_rate", float(rate[1]), "Gb/s")
            if (row["state"] or "").split(":")[-1].strip() != "ACTIVE":
                report["issues"].append(key + ": RDMA port is down")
            if args.min_link_gbps is not None and (not rate or float(rate[1]) < args.min_link_gbps):
                report["issues"].append(key + ": RDMA port rate below minimum or unknown")
    if args.rdma_prefix and not any(p["device"].startswith(args.rdma_prefix)
                                   for p in report["rdma_ports"]):
        report["issues"].append("No RDMA ports match " + args.rdma_prefix)
    if args.expect_count is not None and len(report["gpus"]) != args.expect_count:
        report["issues"].append("GPU count differs from delivery specification")
    for gpu in report["gpus"]:
        key = "gpu" + gpu["index"]
        if args.expect_model and gpu["name"] != args.expect_model:
            report["issues"].append(key + ": unexpected GPU model")
        metric(report, key + ".vram", int(gpu["memory.total"]), "MiB")
        if args.min_vram_mib is not None and int(gpu["memory.total"]) < args.min_vram_mib:
            report["issues"].append(key + ": VRAM below minimum")


def metric(report, key, value, unit):
    report["metrics"][key] = {"value": round(value, 3), "unit": unit}


def cuda_benchmarks(report, args):
    import os

    # Pin the mapping to nvidia-smi UUIDs before importing torch.
    gpus = [gpu for gpu in report["gpus"]
            if args.gpus is None or gpu["index"] in args.gpus]
    if args.gpus is not None and set(args.gpus) != {gpu["index"] for gpu in gpus}:
        raise ValueError("--gpus contains an index not reported by nvidia-smi")
    report["bench_gpu_indices"] = [gpu["index"] for gpu in gpus]
    if not gpus:
        raise ValueError("no GPUs reported by nvidia-smi")
    if not args.allow_busy:
        for gpu in gpus:
            free, util = gpu["memory.free"], gpu["utilization.gpu"]
            if (not free.isdigit() or not util.isdigit()
                    or int(util) > 5 or int(free) < 2048
                    or int(free) < 0.95 * int(gpu["memory.total"])):
                raise ValueError("GPU " + gpu["index"] + " is busy or its idle state cannot be verified")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu["uuid"] for gpu in gpus)
    import torch

    if torch.cuda.device_count() != len(gpus):
        raise ValueError("CUDA cannot see all GPUs reported by nvidia-smi")
    report["torch"] = str(torch.__version__)
    report["torch_cuda"] = torch.version.cuda
    torch.backends.cuda.matmul.allow_tf32 = False
    size = args.mib * 1024**2
    n = args.matrix

    def measure(device, operation):
        with torch.cuda.device(device):
            for _ in range(4):
                operation()
            torch.cuda.synchronize()
            times = []
            for _ in range(3):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iters):
                    operation()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) / args.iters)
            return statistics.median(times)

    def copy(src, dst, device, key, traffic=1):
        ms = measure(device, lambda: dst.copy_(src, non_blocking=True))
        metric(report, key, traffic * size / (ms * 1e6), "GB/s")

    buffers = []
    for i, gpu in enumerate(gpus):
        device = torch.device("cuda", i)
        key = "gpu" + gpu["index"]
        # Fill the source before measuring. Host pages are pinned and first touched
        # by the OS on the benchmark process's current NUMA policy.
        src = torch.randint(0, 256, (size,), device=device, dtype=torch.uint8)
        dst = torch.empty_like(src)
        host = torch.empty(size, dtype=torch.uint8, pin_memory=True).zero_()
        buffers.append((src, dst))
        copy(src, dst, device, key + ".vram_copy", 2)
        copy(host, dst, device, key + ".pcie_h2d")
        copy(src, host, device, key + ".pcie_d2h")
        del host
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            a = torch.randn((n, n), dtype=dtype, device=device)
            b = torch.randn_like(a)
            c = torch.empty_like(a)
            ms = measure(device, lambda: torch.mm(a, b, out=c))
            if not torch.isfinite(c).all().item():
                report["issues"].append(key + ": non-finite GEMM output for " + str(dtype))
            metric(report, key + ".gemm_" + str(dtype).split(".")[-1],
                   2 * n**3 / (ms * 1e9), "TFLOP/s")
            del a, b, c
    for i, (src, _) in enumerate(buffers):
        for j, (_, dst) in enumerate(buffers):
            if i == j:
                continue
            key = "gpu" + gpus[i]["index"] + ".to_gpu" + gpus[j]["index"]
            if torch.cuda.can_device_access_peer(i, j):
                copy(src, dst, src.device, key)
            else:
                report["issues"].append(key + ": direct CUDA P2P unavailable")


def rdma_benchmark(report, args):
    port = next((p for p in report["rdma_ports"] if
                 p["device"] == args.device and p["port"] == str(args.ib_port)), None)
    if not port or (port["state"] or "").split(":")[-1].strip() != "ACTIVE":
        raise ValueError("specified RDMA device/port is missing or down")
    if port["link_layer"] == "Ethernet" and args.gid is None:
        raise ValueError("specify the RoCE GID index with --gid")
    cmd = ["ib_write_bw", "-d", args.device, "-i", str(args.ib_port),
           "-p", str(args.tcp_port), "-D", str(args.seconds), "-s", "8388608",
           "-q", str(args.qps), "-F", "--report_gbits"]
    if args.gid is not None:
        cmd += ["-x", str(args.gid)]
    if args.peer:
        cmd += [args.peer]
    print(" ".join(cmd), file=sys.stderr, flush=True)
    output = command(*cmd, timeout=args.seconds + args.wait)
    report["rdma_output"] = re.sub(r"(RKey|VAddr) 0x[0-9a-fA-F]+",
                                   r"\1 [redacted]", output)
    if not args.peer:
        report["notes"].append("Server finished. Read measured bandwidth in the client report.")
        return
    # perftest duration table: bytes, iterations, peak, average, message rate.
    rows = re.findall(r"^\s*8388608\s+(\d+)\s+\S+\s+(\d+(?:\.\d+)?)\s+",
                      output, re.MULTILINE)
    if not rows:
        raise ValueError("no RDMA bandwidth row in perftest client output")
    iterations, average = rows[-1]
    if int(iterations) == 0 or float(average) <= 0:
        raise ValueError("perftest reported no completed RDMA operations or zero bandwidth")
    metric(report, f"rdma.{args.device}.{args.ib_port}.write", float(average), "Gb/s")


def compare(report, args):
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    if (baseline.get("status") not in ("MEASURED", "PASS")
            or baseline.get("mode") != report["mode"]
            or baseline.get("settings") != report["settings"]
            or not baseline.get("metrics")
            or [g["name"] for g in baseline["gpus"]] != [g["name"] for g in report["gpus"]]):
        raise ValueError("baseline must be complete and match the mode, settings and GPU models")
    for key, sample in baseline["metrics"].items():
        actual = report["metrics"].get(key)
        floor = sample["value"] * (1 - args.max_drop)
        if not actual or actual["unit"] != sample["unit"]:
            report["issues"].append(key + ": baseline metric missing or unit mismatch")
        elif actual["value"] < floor:
            report["issues"].append(f"{key}: {actual['value']} < {floor:.3f} {sample['unit']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--bench", action="store_true", help="run CUDA copy and GEMM (requires torch)")
    modes.add_argument("--peer", help="RDMA write client, connect to peer IP")
    modes.add_argument("--rdma-server", action="store_true", help="wait for one RDMA write client")
    parser.add_argument("--output", type=Path, help="save JSON as well as writing it to stdout")
    parser.add_argument("--expect-model")
    parser.add_argument("--expect-count", type=int)
    parser.add_argument("--min-vram-mib", type=int)
    parser.add_argument("--rdma-prefix", help="check active state for matching devices")
    parser.add_argument("--min-link-gbps", type=float, help="minimum reported link rate for that prefix")
    parser.add_argument("--baseline", type=Path, help="JSON report from a known good equivalent node")
    parser.add_argument("--max-drop", type=float, default=0.15)
    parser.add_argument("--allow-busy", action="store_true")
    parser.add_argument("--gpus", help="comma-separated nvidia-smi GPU indices for --bench")
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--matrix", type=int, default=8192)
    parser.add_argument("--device")
    parser.add_argument("--ib-port", type=int, default=1)
    parser.add_argument("--gid", type=int)
    parser.add_argument("--tcp-port", type=int, default=18515)
    parser.add_argument("--qps", type=int, default=4)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--wait", type=int, default=60)
    args = parser.parse_args()
    if args.gpus is not None:
        if not args.bench or not re.fullmatch(r"\d+(,\d+)*", args.gpus):
            parser.error("--gpus requires --bench and comma-separated GPU indices")
        args.gpus = sorted(set(args.gpus.split(",")), key=int)
    if not (1 <= args.mib <= 512 and 1 <= args.iters <= 200 and
            256 <= args.matrix <= 8192 and math.isfinite(args.max_drop) and
            0 <= args.max_drop < 1 and min(args.ib_port, args.qps, args.wait) > 0 and
            1 <= args.tcp_port <= 65535 and args.seconds >= 5):
        parser.error("invalid benchmark size, duration, port, iterations or tolerance")
    if (args.peer or args.rdma_server) and not args.device:
        parser.error("RDMA mode requires --device")
    if args.min_link_gbps is not None and (
            not args.rdma_prefix or not math.isfinite(args.min_link_gbps) or args.min_link_gbps <= 0):
        parser.error("--min-link-gbps requires a positive value and --rdma-prefix")

    mode = "cuda" if args.bench else "rdma" if args.peer or args.rdma_server else "inventory"
    settings = {}
    if args.bench:
        settings = {"mib": args.mib, "iters": args.iters, "matrix": args.matrix,
                    "gpus": args.gpus}
    elif mode == "rdma":
        settings = {"device": args.device, "ib_port": args.ib_port,
                    "gid": args.gid, "qps": args.qps, "seconds": args.seconds,
                    "role": "client" if args.peer else "server"}
    report = {"mode": mode, "settings": settings, "metrics": {}, "issues": [], "notes": []}
    try:
        inventory(report, args)
        if args.bench:
            cuda_benchmarks(report, args)
        elif args.peer or args.rdma_server:
            rdma_benchmark(report, args)
        if args.baseline:
            compare(report, args)
    except subprocess.CalledProcessError as error:
        report["error"] = str(error)
        report["command_output"] = error.stdout
    except (ValueError, OSError, RuntimeError, ImportError, ZeroDivisionError,
            subprocess.TimeoutExpired, KeyError, TypeError) as error:
        report["error"] = str(error)

    report["status"] = ("INCOMPLETE" if "error" in report else
                        "FAIL" if report["issues"] else
                        "PASS" if args.baseline else "MEASURED")
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    return {"INCOMPLETE": 2, "FAIL": 1}.get(report["status"], 0)


if __name__ == "__main__":
    sys.exit(main())
