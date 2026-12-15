#!/usr/bin/env python3
"""Reconcile R032 mode D (routed INT8-only, shared INT8+INT4) with R029.

R032 unexpectedly passed all nine cases with routed W1/W2 INT8-only while
keeping the shared expert at INT8+INT4, whereas R029 failed large_hidden when
all weights, including shared, were INT8-only. This audit isolates the shared
expert: it runs A/D and the two shared-INT8-only variants, and checks that the
R030 INT8 high part is bitwise identical to R029's standalone INT8 encoding.

Diagnostic only; no candidate, score, or native claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

import fp8_numerics as base  # noqa: E402
import int8_int4_weight_only_numerics as r030  # noqa: E402
import int8_weight_only_numerics as r029  # noqa: E402
import int8_int4_mixed_weight_only_numerics as mixed  # noqa: E402

torch = mixed.torch
R030_SHA256 = "a20d8950d4be7ab614191113c4127daf9c1030c90361710aad8102741551cba4"
R029_SHA256 = "9368b206653bcc2ddaa170182ed39239f4badc6a0a0df49a54a0ebfc9003be20"
R032_SHA256 = "a8d5ee1c4af2c62769426f71d8c4f62390a6ca697c3df7776b35a146644bd835"
REFERENCE_SHA256 = "5eb967d49a972f31e400725c3e4b5e16835e7729e5b05a1518c2ea72a0d5b0f9"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_frozen() -> None:
    checks = (
        (TOOLS / "int8_int4_weight_only_numerics.py", R030_SHA256, "R030"),
        (TOOLS / "int8_weight_only_numerics.py", R029_SHA256, "R029"),
        (TOOLS / "int8_int4_mixed_weight_only_numerics.py", R032_SHA256, "R032"),
    )
    for path, expected, label in checks:
        if file_sha(path) != expected:
            raise RuntimeError(f"Frozen {label} driver changed")
    reference = PROJECT / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda/reference.py"
    if file_sha(reference) != REFERENCE_SHA256:
        raise RuntimeError("Reference model changed")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--r029-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=17)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args(argv)
    require_frozen()
    if tuple(args.seeds) != (42, 123, 456):
        parser.error("Refusing partial or permuted seeds")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    if str(torch.cuda.get_device_properties(0).uuid) != base.UUID.removeprefix("GPU-"):
        raise RuntimeError("Physical GPU UUID mismatch")
    torch.set_float32_matmul_precision("highest")
    project, problem = args.project.resolve(), args.problem.resolve()
    sys.path.insert(0, str(project / "benchmarks"))
    from src.eval.correctness import check_correctness, tolerance_for_dtype
    from src.eval.numeric_stress import tolerance_for_case
    reference = base.load_module("shared_precision_audit_reference", problem / "reference.py")
    metadata = base.yaml.safe_load((problem / "problem.yaml").read_text())
    stress_problem_name = metadata.get("name", problem.name)
    stress_cases = base.required_stress_cases(stress_problem_name)
    if tuple(case.name for case in stress_cases) != ("nominal", "small_hidden", "large_hidden"):
        raise RuntimeError("Audit requires the original three stress cases")
    base_tolerance = metadata.get("tolerance")
    r029_report = json.loads(args.r029_json.read_text())
    r029_records = {(item["seed"], item["case"]): item for item in r029_report["cases"]}
    report = {
        "kind": "int8_int4_shared_precision_reconciliation_audit",
        "scope": "Isolate the shared expert as the difference between R032 mode D and R029. Diagnostic only; no candidate, official score, native kernel, or performance claim.",
        "device_uuid": base.UUID,
        "tokens": args.tokens,
        "seeds": args.seeds,
        "status": "running",
        "passed": False,
        "script_sha256": file_sha(Path(__file__)),
        "r030_script_sha256": R030_SHA256,
        "r029_script_sha256": R029_SHA256,
        "r032_script_sha256": R032_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "r029_json": str(args.r029_json),
        "r029_json_sha256": file_sha(args.r029_json),
        "high_semantics_match_r029": {},
        "cases": [],
    }

    def save():
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    try:
        for seed in args.seeds:
            reference.T = args.tokens
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.device("cuda:0"):
                ref = reference.Model(*reference.get_init_inputs()).eval()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            inputs = [value.cuda() for value in reference.get_inputs()]
            with torch.no_grad():
                w1h_r, w1l_r, w1s_r, _ = r030.quantize_int8_int4_blocks(ref.w1_routed)
                w1h_s, w1l_s, w1s_s, _ = r030.quantize_int8_int4_blocks(ref.w1_shared)
                w2h_r, w2l_r, w2s_r, _ = r030.quantize_int8_int4_blocks(ref.w2_routed)
                w2h_s, w2l_s, w2s_s, _ = r030.quantize_int8_int4_blocks(ref.w2_shared)

            checks = {}
            for label, tensor, high, low, scale in (
                    ("w1_routed_0", ref.w1_routed[0], w1h_r[0], w1l_r[0], w1s_r[0]),
                    ("w1_shared_0", ref.w1_shared[0], w1h_s[0], w1l_s[0], w1s_s[0]),
                    ("w2_routed_0", ref.w2_routed[0], w2h_r[0], w2l_r[0], w2s_r[0]),
                    ("w2_shared_0", ref.w2_shared[0], w2h_s[0], w2l_s[0], w2s_s[0])):
                q29, s29, _ = r029.int8_parent.quantize_int8_blocks(tensor)
                expected = r029.dequantize_int8_blocks_to_bf16(q29, s29)
                actual = mixed.dequantize_mode(high, low, scale, "high")
                checks[label] = bool(torch.equal(actual, expected))
            report["high_semantics_match_r029"][str(seed)] = checks
            save()

            shared_high = (w1h_r, w1l_r, w1s_r, w1h_s, torch.zeros_like(w1l_s), w1s_s,
                           w2h_r, w2l_r, w2s_r, w2h_s, torch.zeros_like(w2l_s), w2s_s)
            full = (w1h_r, w1l_r, w1s_r, w1h_s, w1l_s, w1s_s,
                    w2h_r, w2l_r, w2s_r, w2h_s, w2l_s, w2s_s)
            variants = {
                "routed_full_shared_full": (full, "full", "full"),
                "routed_full_shared_high": (shared_high, "full", "full"),
                "routed_high_shared_full": (full, "high", "high"),
                "routed_high_shared_high": (shared_high, "high", "high"),
            }
            with torch.no_grad():
                for case in stress_cases:
                    scaled = list(inputs)
                    scale = case.input_scales.get(0, 1.0)
                    if scale != 1.0:
                        scaled[0] = (inputs[0].float() * scale).to(inputs[0].dtype)
                    tolerance = tolerance_for_case(base_tolerance, case)
                    actual_tolerance = tolerance_for_dtype(torch.bfloat16, tolerance)
                    expected = ref(*scaled)
                    for name, (weights, w1_mode, w2_mode) in variants.items():
                        actual = mixed.simulate_mixed(
                            ref, weights, w1_mode, w2_mode, *scaled)
                        passed, message = check_correctness(
                            expected.float(), actual.float(), dtype=torch.bfloat16,
                            override=tolerance)
                        difference = actual.float() - expected.float()
                        excess = (difference.abs() - actual_tolerance["atol"]
                                  - actual_tolerance["rtol"] * expected.float().abs())
                        record = {
                            "seed": seed,
                            "case": case.name,
                            "variant": name,
                            "input_scale": scale,
                            "passed": bool(passed),
                            "message": message,
                            "max_abs": float(difference.abs().max().item()),
                            "max_excess": float(excess.max().item()),
                            "bad_elements": int((excess > 0).sum().item()),
                            "finite": bool(torch.isfinite(actual).all().item()),
                            "r029_reference": None,
                        }
                        if name == "routed_high_shared_high":
                            reference_record = r029_records.get((seed, case.name))
                            if reference_record is not None:
                                record["r029_reference"] = {
                                    "max_abs": reference_record["max_abs"],
                                    "message": reference_record["message"],
                                    "max_abs_delta": float(
                                        abs(record["max_abs"] - reference_record["max_abs"])),
                                    "bad_elements_delta": int(
                                        abs(record["bad_elements"] - reference_record["bad_elements"])),
                                }
                        report["cases"].append(record)
                        print(json.dumps(record), flush=True)
                        save()
                    del expected
            del ref, full, shared_high
            for value in (w1h_r, w1l_r, w1s_r, w1h_s, w1l_s, w1s_s,
                          w2h_r, w2l_r, w2s_r, w2h_s, w2l_s, w2s_s):
                del value
            torch.cuda.empty_cache()

        all_high_semantics = all(
            value for seed_checks in report["high_semantics_match_r029"].values()
            for value in seed_checks.values())
        r029_variant = [item for item in report["cases"]
                        if item["variant"] == "routed_high_shared_high"]
        max_abs_delta = max(
            item["r029_reference"]["max_abs_delta"] for item in r029_variant
            if item["r029_reference"] is not None)
        bad_delta = max(
            item["r029_reference"]["bad_elements_delta"] for item in r029_variant
            if item["r029_reference"] is not None)
        report["all_high_semantics_match_r029"] = all_high_semantics
        report["r029_variant_max_abs_delta"] = max_abs_delta
        report["r029_variant_bad_elements_delta"] = bad_delta
        report["reconciled"] = bool(all_high_semantics and max_abs_delta <= 0.5 and bad_delta <= 50)
        report["status"] = "completed"
        report["passed"] = report["reconciled"]
        save()
        return 0 if report["passed"] else 1
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        save()


if __name__ == "__main__":
    raise SystemExit(main())
