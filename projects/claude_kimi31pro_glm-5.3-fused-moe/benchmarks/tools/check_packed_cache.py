#!/usr/bin/env python3
"""Check packed-weight invalidation against fresh diagnostic reference outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import compare_moe as common  # noqa: E402


def verify_interleaved_w1(packed: torch.Tensor, original: torch.Tensor) -> dict:
    """Check logical gate/up values against physical [K, M] pair addresses."""
    if (original.ndim != 3 or packed.ndim != 3 or original.size(1) % 2
            or tuple(packed.shape) != (original.size(0), original.size(2), original.size(1))):
        raise ValueError(f"Incompatible W1 shapes: original={original.shape}, packed={packed.shape}")
    hidden = original.size(1) // 2
    reduction = original.size(2)
    experts = sorted({0, original.size(0) - 1})
    hidden_indices = sorted({0, 1, hidden // 2 - 1, hidden // 2, hidden - 1})
    reduction_indices = sorted({0, 1, min(31, reduction - 1),
                                min(32, reduction - 1), reduction - 1})
    checks = 0
    for expert in experts:
        for channel in hidden_indices:
            for k in reduction_indices:
                torch.testing.assert_close(
                    packed[expert, k, 2 * channel], original[expert, channel, k],
                    rtol=0, atol=0,
                    msg=lambda m, e=expert, c=channel, kk=k:
                        f"Gate address mismatch at expert={e}, hidden={c}, K={kk}: {m}")
                torch.testing.assert_close(
                    packed[expert, k, 2 * channel + 1],
                    original[expert, hidden + channel, k], rtol=0, atol=0,
                    msg=lambda m, e=expert, c=channel, kk=k:
                        f"Up address mismatch at expert={e}, hidden={c}, K={kk}: {m}")
                checks += 2
    return {"passed": True, "cases": checks, "experts": experts,
            "hidden_indices": hidden_indices, "reduction_indices": reduction_indices}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interleaved-w1", action="store_true",
                        help="Assert the C008 gate/up pair-packed [K,M] layout")
    args = parser.parse_args()
    common.validate_input_paths(args.project, args.candidate, args.candidate)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one masked device")
    props = torch.cuda.get_device_properties(0)
    if str(props.uuid) != common.UUID.removeprefix("GPU-"):
        raise RuntimeError(f"Unexpected CUDA UUID {props.uuid}")
    args.build.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import os
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    os.environ["KERNELBENCH_BUILD_DIR"] = str(args.build.resolve())
    sys.path.insert(0, str(args.project.resolve() / "benchmarks"))
    from src.eval.correctness import check_correctness

    module = common.load_module("packed_cache_candidate", args.candidate / "solution.py")
    reference = common.load_module("packed_cache_reference", args.candidate / "reference.py")
    torch.cuda.manual_seed_all(2026)
    reference.T = 512
    with torch.device("cuda:0"):
        ref = reference.Model(*reference.get_init_inputs()).eval()
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    init_args = (512, reference.E, reference.top_k, reference.n_shared,
                 reference.H, reference.I)
    model = module.Model(*init_args).cuda().eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    reference.T = 1
    torch.manual_seed(2029)
    torch.cuda.manual_seed_all(2029)
    x, ids, weights = reference.get_inputs()
    x, ids, weights = x.cuda(), ids.cuda(), weights.cuda()
    tolerance = yaml.safe_load((args.candidate / "problem.yaml").read_text()).get("tolerance")
    result = {
        "device_uuid": common.UUID,
        "init_args": init_args,
        "comparison_tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes": common.source_hashes(args.candidate),
        "protocol": "T=1 correctness only, diagnostic GPU reference, no performance timings or official score. "
                    "Checks initial packing, in-place changes, successful/failed state loading and _apply.",
        "cases": [],
    }
    if args.interleaved_w1:
        packed = model._get_packed_weights()
        result["interleaved_w1_layout"] = {
            "routed": verify_interleaved_w1(packed[0], model.w1_routed),
            "shared": verify_interleaved_w1(packed[2], model.w1_shared),
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    with torch.no_grad():
        def verify(name):
            output = model(x, ids, weights)
            expected = ref(x, ids, weights)
            torch.cuda.synchronize()
            ok, message = check_correctness(expected.float(), output.float(),
                                            dtype=torch.bfloat16, override=tolerance)
            result["cases"].append({
                "name": name, "passed": bool(ok), "message": message,
                "max_abs": float((output.float() - expected).abs().max()),
            })
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            if not ok:
                raise RuntimeError(f"{name} failed reference check: {message}")
            print(json.dumps(result["cases"][-1]), flush=True)

        verify("initial_pack")
        previous_key = model._packed_key
        model.w1_routed[0, 0, 0].add_(64.0)
        ref.w1_routed[0, 0, 0].add_(64.0)
        verify("in_place_weight_change")
        if model._packed_key == previous_key:
            raise RuntimeError("In-place parameter edit did not invalidate the packed cache")
        result["in_place_key_invalidated"] = True

        for value in ref.parameters():
            value.mul_(1.03125)
        model.load_state_dict(ref.state_dict(), strict=True)
        result["successful_load_clears_cache"] = (
            model._packed_weights == () and model._packed_key is None)
        if not result["successful_load_clears_cache"]:
            raise RuntimeError("Successful load did not clear the packed cache")
        verify("successful_load_repack")

        try:
            model.load_state_dict({"w1_routed": model.w1_routed[:1].clone()}, strict=True)
        except RuntimeError as error:
            result["failed_load_exception"] = str(error)
        else:
            raise RuntimeError("Invalid checkpoint unexpectedly loaded")
        result["failed_load_clears_cache"] = (
            model._packed_weights == () and model._packed_key is None)
        if not result["failed_load_clears_cache"]:
            raise RuntimeError("Failed load did not clear the packed cache")
        verify("failed_load_repack")

        model.cuda()
        result["apply_clears_cache"] = (
            model._packed_weights == () and model._packed_key is None)
        if not result["apply_clears_cache"]:
            raise RuntimeError("_apply did not clear the packed cache")
        verify("apply_repack")
    result["status"] = "passed"
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PACKED CACHE CHECK: PASSED (correctness only)", flush=True)


if __name__ == "__main__":
    main()
