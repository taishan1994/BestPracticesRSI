"""GPU5 opt-in load tests; repeat medians preserve all trials and tied telemetry."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(os.environ.get("GPU_ACCEPT_ROOT", str(Path.home() / "rsi-megaqwen-kimi/hardware/acceptance/node-a-gpu5-20261211")))
UUID = "GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b"


def rows():
    cmd = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader"]
    return list(csv.reader(subprocess.check_output(cmd, text=True).splitlines()))


def ref(results):
    out = ROOT / "telemetry.csv"
    start = time.monotonic()
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["elapsed_s", "timestamp", "clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "utilization.gpu", "memory.used", "clocks_event_reasons.active"])
        while not ref.done.is_set():
            cmd = ["nvidia-smi", "-i", "5", "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_event_reasons.active", "--format=csv,noheader,nounits"]
            sample = subprocess.check_output(cmd, text=True).strip()
            writer.writerow([round(time.monotonic()-start, 4)] + next(csv.reader([sample])))
            stream.flush()
            ref.done.wait(0.05)
    results.append(out.name)


def timed(op, repeats=3, warmup=1):
    # Never time the allocation or use the first-time compiler as steady state.
    import torch
    for _ in range(warmup):
        op()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        op()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end)/1000)
    with (ROOT/"measurement-times.csv").open("a") as stream:
        stream.write("%s,%.6f\n" % (repr(op), samples[-1]))
    samples.sort()
    return {"median_s": samples[len(samples)//2], "all_s": samples}


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "GPU-" + UUID[4:]
    import torch
    # Importing Torch has not created a CUDA context yet, hence no own PID in nvidia-smi.
    busy = [r for r in rows() if r and r[0] == UUID]
    if busy:
        raise RuntimeError(f"refuse to disturb occupied target: {busy}")
    props = torch.cuda.get_device_properties(0)
    assert props.name == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1701)
    report = {"schema_version": 1, "node": "node-a", "physical_gpu_index": 5,
              "uuid": UUID, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "device_count": torch.cuda.device_count(), "sm_count": props.multi_processor_count,
              "l2_bytes": getattr(props, "L2_cache_size", getattr(props, "l2_cache_size", None)),
              "memory_total_bytes": props.total_memory, "measurements": []}
    telemetry_results = []
    telemetry_log = ROOT / "measurement-times.csv"
    with telemetry_log.open("w") as eventfile:
        pass
    ref.done = threading.Event()
    telemetry = threading.Thread(target=ref, args=(telemetry_results,))
    telemetry.start()
    try:
        for mib in (512, 1024, 2048, 4096):
            n = mib*1024**2
            x = torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda")
            y = torch.empty_like(x)
            elapsed = timed(lambda: y.copy_(x), warmup=2)
            seconds = elapsed.pop("median_s")
            record = {"name": "HBM_d2d_read_write", "size_bytes": n,
                      "rate_GB_s": 2*n/seconds/1e9, "seconds": seconds, **elapsed,
                      "direction": "read+write over >=12GiB combined working set"}
            report["measurements"].append(record)
            del x, y
        n = 1024**3
        h = torch.empty(n, dtype=torch.uint8, pin_memory=True).zero_()
        d = torch.empty(n, dtype=torch.uint8, device="cuda")
        for direction in ("h2d", "d2h"):
            elapsed = timed(lambda: d.copy_(h, non_blocking=True) if direction == "h2d" else h.copy_(d, non_blocking=True), warmup=2)
            seconds = elapsed.pop("median_s")
            report["measurements"].append({"name": "PCIe_"+direction, "size_bytes": n,
                "rate_GB_s": n/seconds/1e9, "seconds": seconds, **elapsed,
                "direction": direction+", pinned host, NUMA1 container cpuset+membind"})
        del h, d
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for size in (2048, 4096, 8192):
                a = torch.randn(size, size, dtype=dtype, device="cuda")
                b = torch.randn_like(a)
                c = torch.empty_like(a)
                elapsed = timed(lambda: torch.mm(a, b, out=c), warmup=3)
                seconds = elapsed.pop("median_s")
                assert torch.isfinite(c).all().item()
                report["measurements"].append({"name": "GEMM_"+str(dtype).split(".")[-1], "size_bytes": size,
                    "TFLOP_s": 2*size**3/seconds/1e12, "seconds": seconds, **elapsed,
                    "direction": "dense single GPU, unit TFLOP/s"})
                del a, b, c
        report["status"] = "MEASURED"
    except Exception as e:
        report["status"] = "INCOMPLETE"
        report["error"] = repr(e)
    finally:
        ref.done.set()
        telemetry.join()
    report["post_compute_apps"] = rows()
    (ROOT/"cuda-results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "MEASURED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
