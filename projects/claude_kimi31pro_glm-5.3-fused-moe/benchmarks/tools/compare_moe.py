#!/usr/bin/env python3
"""Paired diagnostic replay; this does not replace the untouched official benchmark."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics

UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
os.environ["CUDA_VISIBLE_DEVICES"] = UUID
import torch  # noqa: E402


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def clocks():
    import subprocess
    result = subprocess.run([
        "nvidia-smi", "-i", "6", "--format=csv,noheader,nounits",
        "--query-gpu=uuid,clocks.sm,clocks.mem,clocks_event_reasons.active,"
        "temperature.gpu,power.draw,utilization.gpu"
    ], check=True, text=True, capture_output=True)
    uuid, sm, memory, reasons, temp, power, utilization = result.stdout.strip().split(", ")
    if uuid != UUID:
        raise RuntimeError(f"Unexpected physical GPU: {uuid}")
    event = reasons in ("0x0000000000000000", "0x0000000000000001")
    return {"sm_mhz": int(sm), "mem_mhz": int(memory),
            "reasons": reasons, "no_throttling": event,
            "temperature_c": int(temp), "power_w": float(power),
            "gpu_utilization_percent": int(utilization)}


def clock_fences_compatible(samples: list[dict]) -> bool:
    """Require one exact frequency and event state for every sampled bracket."""
    states = set()
    for item in samples:
        before, after = item["before"], item["after"]
        for point in (before, after):
            states.add((point["sm_mhz"], point["mem_mhz"], point["reasons"]))
    return len(states) == 1


def validate_input_paths(project: Path, baseline: Path, candidate: Path):
    requirements = {
        "project evaluator": project / "benchmarks/src/eval/correctness.py",
        "baseline solution": baseline / "solution.py",
        "canonical candidate reference": candidate / "reference.py",
        "candidate solution": candidate / "solution.py",
        "candidate metadata": candidate / "problem.yaml",
        "candidate shapes": candidate / "shapes.py",
    }
    missing = [f"{name}: {path}" for name, path in requirements.items()
               if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing comparison inputs: " + "; ".join(missing))


def prepare_output_directories(output: Path, build: Path) -> None:
    """Create evidence parents before validation and extension imports.

    A shell redirection still requires the launcher to prepare its own log parent.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    build.mkdir(parents=True, exist_ok=True)


def load_extension_module(name: str, source: Path, build: Path):
    """Give each candidate independent object files, not a shared leaf name."""
    build.mkdir(parents=True, exist_ok=True)
    previous = os.environ.get("KERNELBENCH_BUILD_DIR")
    os.environ["KERNELBENCH_BUILD_DIR"] = str(build.resolve())
    try:
        return load_module(name, source)
    finally:
        if previous is None:
            os.environ.pop("KERNELBENCH_BUILD_DIR", None)
        else:
            os.environ["KERNELBENCH_BUILD_DIR"] = previous


def source_hashes(problem: Path) -> dict[str, str]:
    paths = [problem / name for name in (
        "solution.py", "reference.py", "check.py", "benchmark.py", "problem.yaml", "shapes.py")]
    for pattern in ("*.cu", "*.cuh", "*.cpp", "*.h"):
        paths.extend(problem.glob(pattern))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(paths))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", type=int, default=[1, 512, 1000])
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prepare_output_directories(args.output, args.build)
    validate_input_paths(args.project, args.baseline, args.candidate)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    os.environ["KERNELBENCH_BUILD_DIR"] = str(args.build.resolve())
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    props = torch.cuda.get_device_properties(0)
    if str(props.uuid) != UUID.removeprefix("GPU-"):
        raise RuntimeError(f"Unexpected CUDA UUID {props.uuid}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.build.mkdir(parents=True, exist_ok=True)
    import sys
    sys.path.insert(0, str(args.project.resolve() / "benchmarks"))
    from src.eval.correctness import check_correctness
    import yaml
    meta = yaml.safe_load((args.candidate / "problem.yaml").read_text())
    reference = load_module("compare_reference", args.candidate / "reference.py")
    torch.cuda.manual_seed_all(2026)
    reference.T = 512
    with torch.device("cuda:0"):
        ref = reference.Model(*reference.get_init_inputs()).eval()
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    baseline_build = args.build / "baseline"
    candidate_build = args.build / "candidate"
    baseline_module = load_extension_module(
        "compare_baseline", args.baseline / "solution.py", baseline_build)
    candidate_module = load_extension_module(
        "compare_candidate", args.candidate / "solution.py", candidate_build)
    # T is only the shape to initialize; the same 512 initialization covers all six
    # official T values. Freeze it so changing x cannot alter non-T model structure.
    init_args = (512, reference.E, reference.top_k, reference.n_shared,
                 reference.H, reference.I)
    baseline = baseline_module.Model(*init_args).cuda().eval()
    candidate = candidate_module.Model(*init_args).cuda().eval()
    baseline.load_state_dict(ref.state_dict(), strict=True)
    candidate.load_state_dict(ref.state_dict(), strict=True)
    flush = torch.empty(128 * 1024 * 1024 // 4, device="cuda", dtype=torch.float)
    result = {"device_uuid": UUID, "init_args": init_args,
              "comparison_tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "reference_init": "Diagnostic reference initialized on cuda:0 with seed2026; both models load its state_dict strictly. This does not replace the untouched official CPU-reference gate.",
              "build_directories": {"baseline": str(baseline_build.resolve()),
                                    "candidate": str(candidate_build.resolve())},
              "source_hashes": {"baseline": source_hashes(args.baseline),
                                "candidate": source_hashes(args.candidate)},
              "source": str(args.candidate),
              "protocol": f"Nominal bf16 correctness; {args.warmup}-warmup interleaved paired replay. "
                          "Every pre/post SM, memory and event-reason state must be identical within "
                          "a round. A persistent event is not a new event. Brackets are observational, "
                          "not locked-frequency or continuous-clock certification. Diagnostic only.",
              "shapes": []}
    with torch.no_grad():
        for t in args.shapes:
            reference.T = t
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            x, ids, weights = reference.get_inputs()
            x, ids, weights = x.cuda(), ids.cuda(), weights.cuda()
            expected = ref(x, ids, weights)
            for model in (baseline, candidate):
                for _ in range(args.warmup):
                    model(x, ids, weights)
            baseline_output = baseline(x, ids, weights)
            candidate_output = candidate(x, ids, weights)
            torch.cuda.synchronize()
            checks = []
            for name, value in (("baseline", baseline_output), ("candidate", candidate_output)):
                ok, message = check_correctness(
                    expected.float(), value.float(),
                    dtype=torch.bfloat16, override=meta.get("tolerance"))
                checks.append({
                    "name": name, "passed": bool(ok), "message": message,
                    "max_abs": float((value.float() - expected).abs().max()),
                    "max_excess": float(((value.float() - expected).abs()
                                         - 0.08 - 0.08 * expected.float().abs()).max()),
                })
            if not all(item["passed"] for item in checks):
                result["status"] = "correctness_failed"
                result["failed_shape"] = t
                result["candidate_checks"] = checks
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                raise RuntimeError(f"Candidate T={t} failed nominal reference: {checks[-1]}")
            samples = []
            round_results = []
            for replay in range(args.rounds):
                timings = {"baseline": [], "candidate": []}
                for sample in range(args.samples):
                    order = (("baseline", baseline), ("candidate", candidate))
                    if (replay + sample) % 2:
                        order = order[::-1]
                    for name, model in order:
                        flush.zero_()
                        torch.cuda.synchronize()
                        before = clocks()
                        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
                        start.record()
                        output = model(x, ids, weights)
                        end.record()
                        end.synchronize()
                        after = clocks()
                        transition_compatible = (
                            before["sm_mhz"] == after["sm_mhz"]
                            and before["mem_mhz"] == after["mem_mhz"]
                            and before["reasons"] == after["reasons"]
                        )
                        timings[name].append(start.elapsed_time(end))
                        sample_record = {
                            "round": replay, "sample": sample, "name": name,
                            "ms": timings[name][-1],
                            "transition_compatible": transition_compatible,
                            "before": before, "after": after,
                        }
                        samples.append(sample_record)
                round_samples = samples[-2 * args.samples:]
                clocks_in_round = {tuple(point[key] for key in ("sm_mhz", "mem_mhz"))
                                   for item in round_samples
                                   for point in (item["before"], item["after"])}
                event_states = sorted({point["reasons"] for item in round_samples
                                       for point in (item["before"], item["after"])})
                compatible = clock_fences_compatible(round_samples)
                measured = {"clock_brackets_compatible": compatible,
                            "clock_values_mhz": sorted(clocks_in_round),
                            "clock_event_states": event_states,
                            "status": "measured" if compatible else "inconclusive",
                            "timings_ms": timings,
                            "samples": round_samples}
                if compatible:
                    for name, times in timings.items():
                        measured[name] = statistics.median(times)
                    measured["speedup_candidate"] = measured["baseline"] / measured["candidate"]
                else:
                    measured["median_ms"] = {name: statistics.median(times)
                                             for name, times in timings.items()}
                    measured["speedup_candidate"] = None
                round_results.append(measured)
            eligible = [item for item in round_results if item["clock_brackets_compatible"]]
            shape = {"shape": t, "seed": args.seed,
                     "status": "measured" if eligible else "inconclusive",
                     "nominal_correctness_passed": True, "candidate_checks": checks,
                     "eligible_rounds": len(eligible), "rounds": round_results,
                     "telemetry": samples}
            result["shapes"].append(shape)
            print(json.dumps({"shape": t, "passed": True,
                              "candidate_checks": checks,
                              "eligible_rounds": len(eligible),
                              "speedups": [item["speedup_candidate"] for item in eligible]}),
                  flush=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
