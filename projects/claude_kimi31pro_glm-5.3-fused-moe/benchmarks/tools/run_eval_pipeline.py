#!/usr/bin/env python3
"""Run unmodified official gates plus the independent audit on physical GPU6."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import re
import subprocess
import sys
import threading
import time

UUID = "GPU-d1c82c9d-b0e0-c004-0aa0-9998d4dffa36"
SOURCE_NAMES = ("solution.py", "reference.py", "check.py",
                "benchmark.py", "problem.yaml", "shapes.py")
OFFICIAL_DEPENDENCIES = (
    "src/eval/correctness.py",
    "src/eval/cuda_language.py",
    "src/eval/numeric_stress.py",
    "src/eval/roofline.py",
    "src/eval/timing.py",
    "src/hardware/__init__.py",
    "src/hardware/rtx_pro_6000.py",
)


def official_dependencies(problem: Path, audit_script: Path | None) -> dict:
    """Fingerprint every imported local evaluator and hardware denominator."""
    benchmarks_root = problem.resolve().parents[1]
    paths = [benchmarks_root / relative for relative in OFFICIAL_DEPENDENCIES]
    if audit_script is not None:
        paths.append(audit_script.resolve())
    result = {}
    for path in paths:
        relative = path.relative_to(benchmarks_root).as_posix()
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"benchmarks_root": str(benchmarks_root),
            "source_sha256": result}


def dependency_hashes(snapshot: dict) -> dict:
    root = Path(snapshot["benchmarks_root"])
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in snapshot["source_sha256"]}


def source_names(problem: Path) -> tuple[str, ...]:
    cuda_sources = []
    for suffix in ("*.cu", "*.cuh", "*.cpp", "*.h"):
        cuda_sources.extend(problem.glob(suffix))
    return SOURCE_NAMES + tuple(path.name for path in sorted(set(cuda_sources)))


def parse_benchmark(text: str, peak_tflops: float = 500.0) -> dict:
    matches = re.findall(
        r"shape=(\d+) variant=solution tflops=([0-9.]+) gbps=([0-9.]+) ms=([0-9.]+)"
        r"\nshape=\d+ solution_peak_fraction=([0-9.]+)", text)
    events = {int(index): float(milliseconds) for index, milliseconds in re.findall(
        r"benchmark_event event=variant_end shape=(\d+) variant=solution[^\n]* ms=([0-9.]+)",
        text)}
    if len(matches) != 6 or len(events) != 6:
        raise RuntimeError(f"Expected six solution shapes, found {len(matches)}")
    score_match = re.search(r"^peak_fraction: ([0-9.]+)$", text, re.MULTILINE)
    if not score_match:
        raise RuntimeError("Official geometric mean missing")
    shapes = [{"shape": int(index), "tflops": float(flops), "gbps": float(gbps),
               "ms": float(milliseconds), "median_event_ms": events[int(index)],
               "peak_fraction": float(fraction)}
              for index, flops, gbps, milliseconds, fraction in matches]
    score = float(score_match.group(1))
    geometric = math.exp(sum(
        math.log(row["tflops"] / peak_tflops) for row in shapes) / len(shapes))
    if f"{geometric:.4f}" != f"{score:.4f}":
        raise RuntimeError(f"Displayed score {score} does not match rounded TFLOP/s "
                           f"geometric mean {geometric}")
    return {"score": score, "shapes": shapes,
            "score_derivation": "Official full-precision geometric mean, verified against "
                                "displayed TFLOP/s divided by 500; displayed per-shape "
                                "fractions are rounded independently to four decimals."}


def prepare_output_directories(run: Path, build: Path) -> None:
    """Create evidence parents before official extension import."""
    run.mkdir(parents=True, exist_ok=True)
    build.mkdir(parents=True, exist_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--resume-gates", type=Path,
                        help="Reuse passed check/audit stages only when all frozen hashes match")
    args = parser.parse_args(argv)
    problem = args.problem.resolve()
    build = args.build.resolve()
    run = args.run.resolve()
    prepare_output_directories(run, build)
    (run / "headers").mkdir(exist_ok=True)
    frozen = {}
    sources = source_names(problem)
    for name in sources:
        path = problem / name
        frozen[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (run / "headers" / (name + ".sha256")).write_text(frozen[name] + "\n")
    (run / "frozen-sources.json").write_text(json.dumps(frozen, indent=2) + "\n")
    audit_script = (args.project.resolve() / "benchmarks/tools/audit_moe.py") if args.audit else None
    dependencies = official_dependencies(problem, audit_script)
    (run / "official-dependencies.json").write_text(json.dumps(dependencies, indent=2) + "\n")

    def guard():
        actual = {name: hashlib.sha256((problem / name).read_bytes()).hexdigest()
                  for name in sources}
        if actual != frozen:
            raise RuntimeError(f"Frozen candidate/official problem changed during pipeline: {actual}")
        if dependency_hashes(dependencies) != dependencies["source_sha256"]:
            raise RuntimeError("Official evaluator/hardware dependencies changed during pipeline")

    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": UUID, "CUDA_HOME": "/usr/local/cuda",
                "PATH": "/usr/local/cuda/bin:" + env["PATH"],
                "TORCH_CUDA_ARCH_LIST": "12.0", "MAX_JOBS": "4",
                "KERNELBENCH_BUILD_DIR": str(build)})
    stop = threading.Event()
    telemetry_path = run / "telemetry.log"

    def telemetry():
        with telemetry_path.open("w") as output:
            while not stop.is_set():
                stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                query = subprocess.run([
                    "nvidia-smi", "-i", "6", "--format=csv,noheader",
                    "--query-gpu=index,uuid,clocks.sm,clocks.mem,clocks_event_reasons.active,temperature.gpu,power.draw,utilization.gpu,memory.used"
                ], check=True, text=True, capture_output=True)
                output.write(stamp + " " + query.stdout)
                output.flush()
                stop.wait(1)

    monitor = threading.Thread(target=telemetry, daemon=True)
    monitor.start()
    stages = []
    progress_path = run / "phase-progress.json"
    progress_temp = run / "phase-progress.json.tmp"

    def save_progress():
        # Running is a last-known phase, never a completed exit certificate.
        progress_temp.write_text(json.dumps({"stages": stages}, indent=2) + "\n")
        progress_temp.replace(progress_path)
    save_progress()

    def execute(name, command, cwd, output):
        guard()
        entry = {"stage": name, "state": "running", "command": command,
                 "cwd": str(cwd), "started_at": time.time(),
                 "elapsed_seconds": None, "exit_status": None, "log": str(output)}
        stages.append(entry)
        save_progress()
        print(json.dumps(entry), flush=True)
        started = time.time()
        try:
            with output.open("w") as log:
                log.write("$ " + shlex.join(command) + "\n")
                log.flush()
                status = subprocess.run(command, cwd=cwd, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, check=False).returncode
        except BaseException as error:
            entry.update(state="cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                         elapsed_seconds=time.time() - started,
                         error=type(error).__name__)
            save_progress()
            raise
        entry.update(state="completed" if status == 0 else "failed",
                     finished_at=time.time(), elapsed_seconds=time.time() - started,
                     exit_status=status)
        save_progress()
        print(json.dumps(entry), flush=True)
        if status:
            raise RuntimeError(f"{name} failed with status {status}; see {output}")
        guard()

    result = {"device_uuid": UUID, "source_sha256": frozen, "stages": stages,
              "official_dependency_sha256": dependencies["source_sha256"],
              "evaluation_pipeline_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "status": "running"}
    if args.resume_gates is not None:
        prior_path = args.resume_gates.resolve()
        prior = json.loads(prior_path.read_text())
        if prior["source_sha256"] != frozen:
            raise RuntimeError("Cannot resume: candidate or official source hashes changed")
        if prior.get("official_dependency_sha256") != dependencies["source_sha256"]:
            raise RuntimeError("Cannot resume: missing or changed evaluator/hardware hashes")
        passed_stages = {entry["stage"] for entry in prior["stages"]
                         if entry.get("exit_status") == 0}
        if "official_check" not in passed_stages:
            raise RuntimeError("Cannot resume: prior official check did not pass")
        if args.audit:
            if "independent_audit" not in passed_stages:
                raise RuntimeError("Cannot resume: prior independent audit did not pass")
            audit_path = prior_path.parent / "audit" / "audit.json"
            if not json.loads(audit_path.read_text())["passed"]:
                raise RuntimeError("Can only resume with a passing independent audit")
        stages.append({"stage": "reused_gates", "state": "completed",
                       "prior_result": str(prior_path),
                       "verified_source_hashes": frozen,
                       "official_dependency_sha256": dependencies["source_sha256"]})
        save_progress()
    try:
        if args.resume_gates is None:
            execute("official_check", [sys.executable, "check.py"], problem, run / "check.log")
        if not (problem / "cuda_language.json").is_file():
            raise RuntimeError("Official checker did not write its language report")
        if args.audit and args.resume_gates is None:
            audit = run / "audit"
            audit.mkdir(exist_ok=True)
            execute("independent_audit", [
                sys.executable, str(args.project.resolve() / "benchmarks/tools/audit_moe.py"),
                "--problem", str(problem), "--output", str(audit / "audit.json")
            ], problem, audit / "audit.log")
            if not json.loads((audit / "audit.json").read_text())["passed"]:
                raise RuntimeError("Independent audit did not pass")
        execute("official_benchmark", [sys.executable, "benchmark.py"], problem, run / "benchmark.log")
        measurement = parse_benchmark((run / "benchmark.log").read_text())
        result.update(measurement)
        result["beat_public_0_1440"] = measurement["score"] > 0.1440
        result["beat_strong_0_1500"] = measurement["score"] > 0.1500
        guard()
        result["official_dependencies_verified"] = True
        result["status"] = "measured"
    except KeyboardInterrupt as error:
        result["status"] = "cancelled"
        result["error"] = str(error)
        returncode = 130
    except Exception as error:
        result["status"] = "failed"
        result["error"] = str(error)
        returncode = 1
    else:
        returncode = 0
    finally:
        stop.set()
        monitor.join()
        result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
