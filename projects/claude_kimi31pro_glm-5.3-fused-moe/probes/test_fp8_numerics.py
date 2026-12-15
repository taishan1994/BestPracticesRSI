"""Pure-CPU fixtures for the FP8 simulation helpers (no GPU or timing claim)."""

from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/fp8_numerics.py"
SPEC = importlib.util.spec_from_file_location("tested_fp8_numerics", PATH)
fp8 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fp8)


class Fp8NumericsTest(unittest.TestCase):
    def test_zero_block_has_unit_scale_and_quantizes_both_operands(self):
        x = torch.tensor([[0.0] * 128, [1.1, -2.0] + [0.0] * 126])
        xq, xs, diagnostics = fp8.quantize_blocks(x)
        self.assertEqual(xs[0, 0].item(), 1.0)
        self.assertEqual(diagnostics["zero_blocks"], 1)
        self.assertEqual(xq.dtype, torch.float8_e4m3fn)
        wq, ws, _ = fp8.quantize_blocks(torch.eye(128))
        actual = fp8.block_scaled_matmul(xq, xs, wq, ws)
        expected = (xq.float() * xs[..., None]).reshape(x.shape)
        self.assertTrue(torch.allclose(actual, expected, atol=2e-6, rtol=2e-6))
        self.assertFalse(torch.equal(actual, x))

    def test_roundtrip_diagnostic_preserves_input_and_quantized_math(self):
        x = torch.tensor([[0.0] * 128, [1.1, -2.0] + [0.0] * 126])
        original = x.clone()
        encoded, scales, diagnostics = fp8.quantize_blocks(x)
        decoded = encoded.float() * scales[..., None]
        expected_error = (decoded - x.reshape(x.shape[0], -1, 128)).abs().max().item()
        self.assertEqual(diagnostics["max_abs_roundtrip_error"], expected_error)
        self.assertTrue(torch.equal(x, original))
        self.assertEqual(diagnostics["zero_blocks"], 1)
        self.assertEqual(encoded.dtype, torch.float8_e4m3fn)
        self.assertEqual(scales.dtype, torch.float32)

    def test_block_scales_apply_per_output_row_and_input_row(self):
        x = torch.stack([torch.full((128,), v) for v in (1.0, 2.0, -4.0)])
        xq, xs, _ = fp8.quantize_blocks(x)
        w = torch.eye(128)
        w[0].fill_(2.0)
        w[1].fill_(-4.0)
        wq, ws, _ = fp8.quantize_blocks(w)
        actual = fp8.block_scaled_matmul(xq, xs, wq, ws)
        self.assertGreater(actual[1, 0].item(), actual[2, 0].item() + 1.0)
        self.assertLess(actual[0, 1].item(), actual[0, 2].item())

    def test_invalid_shapes_fail_before_matrix_multiplication(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            fp8.quantize_blocks(torch.zeros(1, 127))
        with self.assertRaisesRegex(ValueError, "blocks"):
            fp8.block_scaled_matmul(torch.zeros(1, 128), None, None, None)

    def test_stress_selection_uses_metadata_name_and_rejects_nominal_only(self):
        problem = PATH.parent.parent / (
            "problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda")
        metadata = fp8.yaml.safe_load((problem / "problem.yaml").read_text())
        with mock.patch.dict(os.environ, {"KBH_NUMERIC_STRESS": "1"}):
            cases = fp8.required_stress_cases(metadata["name"])
            self.assertEqual(tuple(case.name for case in cases),
                             ("nominal", "small_hidden", "large_hidden"))
            self.assertEqual(tuple(dict(case.input_scales) for case in cases),
                             ({}, {0: 1e-2}, {0: 8.0}))
            self.assertTrue(all(not case.state_scales for case in cases))
            with self.assertRaisesRegex(RuntimeError, "nominal-only"):
                fp8.required_stress_cases(problem.name)

    def test_main_wires_real_official_cases_through_all_nine_iterations(self):
        with mock.patch.object(sys, "path", [str(PATH.parents[1]), *sys.path]):
            import src.eval.correctness as official_correctness

        project = PATH.parents[1]
        problem = project / (
            "problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda")

        class CpuInput:
            def __init__(self, value):
                self.value = value

            def cuda(self):
                return self.value

        class CpuReferenceModel:
            def __init__(self, *init):
                self.w1_routed = torch.zeros((3, 2, 128), dtype=torch.bfloat16)
                self.w1_shared = torch.zeros((1, 2, 128), dtype=torch.bfloat16)
                self.w2_routed = torch.zeros((3, 128, 2), dtype=torch.bfloat16)
                self.w2_shared = torch.zeros((1, 128, 2), dtype=torch.bfloat16)

            def eval(self):
                return self

            def __call__(self, x, ids, weights):
                return torch.zeros((x.shape[0], 128), dtype=torch.bfloat16)

        fake_reference = SimpleNamespace(
            Model=CpuReferenceModel,
            get_init_inputs=lambda: (3, 2, 1, 1, 128, 128),
            get_inputs=lambda: [
                CpuInput(torch.ones((17, 128), dtype=torch.bfloat16)),
                CpuInput(torch.zeros((17, 2), dtype=torch.int64)),
                CpuInput(torch.ones((17, 2), dtype=torch.bfloat16)),
            ],
        )
        fake_cuda = SimpleNamespace(
            device_count=mock.Mock(return_value=1),
            get_device_properties=mock.Mock(return_value=SimpleNamespace(
                uuid=fp8.UUID.removeprefix("GPU-"))),
            manual_seed_all=mock.Mock(),
            empty_cache=mock.Mock(),
        )
        original_load_module = fp8.load_module

        def load_without_cuda(name, path):
            if path.name == "reference.py":
                return fake_reference
            return original_load_module(name, path)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cpu-entry-fixture.json"
            with mock.patch.dict(os.environ, {"KBH_NUMERIC_STRESS": "1"}), \
                    mock.patch("builtins.print"), \
                    mock.patch.object(fp8.torch, "cuda", fake_cuda), \
                    mock.patch.object(fp8.torch, "device", return_value=nullcontext()), \
                    mock.patch.object(fp8.torch, "manual_seed"), \
                    mock.patch.object(fp8.torch, "set_float32_matmul_precision"), \
                    mock.patch.object(fp8, "load_module", side_effect=load_without_cuda), \
                    mock.patch.object(fp8, "quantize_blocks", side_effect=lambda tensor: (
                        tensor, None, {"fixture": "CPU wiring only"})), \
                    mock.patch.object(fp8, "simulate", return_value=torch.zeros(
                        (17, 128), dtype=torch.bfloat16)) as simulate, \
                    mock.patch.object(official_correctness, "check_correctness",
                                      wraps=official_correctness.check_correctness) as compare:
                status = fp8.main([
                    "--project", str(project), "--problem", str(problem),
                    "--output", str(output), "--tokens", "17",
                    "--seeds", "42", "123", "456",
                ])
            report = json.loads(output.read_text())
        self.assertEqual(status, 0)
        self.assertTrue(report["passed"])
        self.assertEqual(report["stress_problem_name"], "01_glm52_fused_moe")
        self.assertEqual(report["stress_case_names"],
                         ["nominal", "small_hidden", "large_hidden"])
        self.assertEqual(
            [(case["seed"], case["case"]) for case in report["cases"]],
            [(seed, case) for seed in (42, 123, 456)
             for case in ("nominal", "small_hidden", "large_hidden")])
        self.assertEqual(simulate.call_count, 9)
        self.assertEqual(compare.call_count, 9)
        self.assertEqual(fake_cuda.empty_cache.call_count, 3)
        self.assertEqual(compare.call_args_list[1].kwargs["override"]["bfloat16"]["atol"], 5e-4)
        self.assertEqual(compare.call_args_list[4].kwargs["override"]["bfloat16"]["rtol"], 0.05)
        self.assertEqual(compare.call_args_list[5].kwargs["override"]["bfloat16"]["atol"], 1.5)

    def test_small_moe_routing_shared_gate_up_and_roundtrip(self):
        reference = fp8.load_module(
            "fp8_small_reference",
            PATH.parent.parent / "problems-rtxpro6000/01_glm52_fused_moe_c008_fused_silu/reference.py")
        torch.manual_seed(17)
        model = reference.Model(3, 2, 1, 1, 128, 128).eval()
        x = torch.randn((3, 128), dtype=torch.bfloat16)
        ids = torch.tensor([[0], [1], [0]], dtype=torch.int64)
        weights = torch.ones((3, 1), dtype=torch.bfloat16)
        w1q, w1s, _ = fp8.quantize_blocks(torch.cat([model.w1_routed, model.w1_shared]).detach())
        w2q, w2s, _ = fp8.quantize_blocks(torch.cat([model.w2_routed, model.w2_shared]).detach())
        with torch.no_grad():
            actual = fp8.simulate(model, (w1q, w1s, w2q, w2s), x, ids, weights)
            expected = model(x, ids, weights)
        self.assertGreater(expected.float().abs().mean().item(), 0.0)
        self.assertTrue(torch.allclose(expected.float(), actual.float(), atol=0.01, rtol=0.08))


class IsolatedExtensionBuildTest(unittest.TestCase):
    def test_each_extension_has_its_own_directory_and_environment_is_restored(self):
        sys.path.insert(0, str(PATH.parent))
        import compare_moe
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp) / "baseline"
            before = Path(temp) / "before"
            before.mkdir()
            captured = []
            with mock.patch.dict(os.environ, {"KERNELBENCH_BUILD_DIR": str(before)}):
                with mock.patch.object(compare_moe, "load_module", side_effect=lambda name, path: captured.append((name, Path(os.environ["KERNELBENCH_BUILD_DIR"]))) or name):
                    first = compare_moe.load_extension_module("first", Path("first/solution.py"), build)
                    second = compare_moe.load_extension_module("second", Path("second/solution.py"), build.parent / "candidate")
                self.assertEqual(os.environ["KERNELBENCH_BUILD_DIR"], str(before))
            self.assertEqual((first, second), ("first", "second"))
            self.assertEqual(captured, [("first", build), ("second", build.parent / "candidate")])
            self.assertNotEqual(captured[0][1], captured[1][1])
            self.assertTrue(all(path.is_dir() for _, path in captured))


if __name__ == "__main__":
    unittest.main()
