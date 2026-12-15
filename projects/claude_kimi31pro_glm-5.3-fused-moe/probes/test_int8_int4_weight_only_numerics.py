"""Pure-CPU fixtures for the INT8+INT4 weight-only preflight; no timing claim."""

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
PATH = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/int8_int4_weight_only_numerics.py"
sys.path.insert(0, str(PATH.parent))
SPEC = importlib.util.spec_from_file_location("tested_int8_int4_weight_only_numerics", PATH)
int8_int4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(int8_int4)
int8_parent = int8_int4.int8_parent


class Int8Int4WeightOnlyNumericsTest(unittest.TestCase):
    def test_quantize_dequantize_math_and_input_preserved(self):
        original = torch.tensor([
            [0.0] * 128,
            [1.1, -2.0] + [0.0] * 126,
            [0.02, -0.01, 0.005] + [0.0] * 125,
        ])
        before = original.clone()
        high, low, scales, diagnostics = int8_int4.quantize_int8_int4_blocks(original)
        self.assertEqual(high.dtype, torch.int8)
        self.assertEqual(low.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float32)
        self.assertLessEqual(int(low.abs().max().item()), 7)
        self.assertEqual(diagnostics["residual_levels"], 7)
        self.assertAlmostEqual(diagnostics["residual_step_ratio"], 1.0 / 14.0)
        self.assertAlmostEqual(diagnostics["logical_bytes_per_weight"], 1.53125)
        decoded = int8_int4.dequantize_int8_int4_blocks_to_bf16(high, low, scales)
        manual = (high.float() * scales[..., None]
                  + low.float() * (scales / 14.0)[..., None]).reshape(
            original.shape).bfloat16()
        self.assertEqual(decoded.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(decoded, manual))
        self.assertTrue(torch.equal(original, before))

        _, _, int8_diagnostics = int8_parent.quantize_int8_blocks(original)
        self.assertLess(diagnostics["max_abs_roundtrip_error"],
                        int8_diagnostics["max_abs_roundtrip_error"])

        with self.assertRaisesRegex(TypeError, "signed INT8"):
            int8_int4.dequantize_int8_int4_blocks_to_bf16(
                high.float(), low, scales)
        with self.assertRaisesRegex(TypeError, "FP32"):
            int8_int4.dequantize_int8_int4_blocks_to_bf16(
                high, low, scales.double())
        with self.assertRaisesRegex(ValueError, "Scale shape"):
            int8_int4.dequantize_int8_int4_blocks_to_bf16(
                high, low, scales[..., :0])
        bad_low = low.clone()
        bad_low[0, 0, 0] = 8
        with self.assertRaisesRegex(ValueError, "INT4 range"):
            int8_int4.dequantize_int8_int4_blocks_to_bf16(high, bad_low, scales)

    def test_activation_is_not_quantized_during_simulation(self):
        reference = int8_int4.base.load_module(
            "int8_int4_small_reference",
            PATH.parent.parent / "problems-rtxpro6000/01_glm52_fused_moe_c008_fused_silu/reference.py")
        torch.manual_seed(23)
        model = reference.Model(3, 2, 1, 1, 128, 128).eval()
        x = torch.randn((3, 128), dtype=torch.bfloat16)
        ids = torch.tensor([[0], [1], [0]], dtype=torch.int64)
        weights = torch.ones((3, 1), dtype=torch.bfloat16)

        def encode(tensor):
            high, low, scales, _ = int8_int4.quantize_int8_int4_blocks(tensor.detach())
            return high, low, scales

        w1q_r, w1l_r, w1s_r = encode(model.w1_routed)
        w1q_s, w1l_s, w1s_s = encode(model.w1_shared)
        w2q_r, w2l_r, w2s_r = encode(model.w2_routed)
        w2q_s, w2l_s, w2s_s = encode(model.w2_shared)
        with mock.patch.object(int8_parent, "quantize_int8_blocks",
                               side_effect=AssertionError("activations must not be quantized")):
            with torch.no_grad():
                actual = int8_int4.simulate_weight_only_int8_int4(
                    model, (w1q_r, w1l_r, w1s_r, w1q_s, w1l_s, w1s_s,
                            w2q_r, w2l_r, w2s_r, w2q_s, w2l_s, w2s_s),
                    x, ids, weights)
        with torch.no_grad():
            expected = model(x, ids, weights)
        self.assertGreater(expected.float().abs().mean().item(), 0.0)
        self.assertTrue(torch.isfinite(actual.float()).all())
        self.assertLess((actual.float() - expected.float()).abs().max().item(), 0.05)
        self.assertEqual(w1q_r.dtype, torch.int8)
        self.assertEqual(w1l_r.dtype, torch.int8)

    def test_main_wires_original_cases_and_tolerances_through_nine_iterations(self):
        with mock.patch.object(sys, "path", [str(PATH.parents[1]), *sys.path]):
            import src.eval.correctness as official_correctness

        project = PATH.parents[2]
        problem = project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"

        class CpuInput:
            def __init__(self, value):
                self.value = value
            def cuda(self):
                return self.value

        class CpuReferenceModel:
            def __init__(self, *init):
                self.w1_routed = torch.zeros((3, 256, 128), dtype=torch.bfloat16)
                self.w1_shared = torch.zeros((1, 256, 128), dtype=torch.bfloat16)
                self.w2_routed = torch.zeros((3, 128, 128), dtype=torch.bfloat16)
                self.w2_shared = torch.zeros((1, 128, 128), dtype=torch.bfloat16)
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
                uuid=int8_int4.base.UUID.removeprefix("GPU-"))),
            manual_seed_all=mock.Mock(),
            empty_cache=mock.Mock(),
        )
        original_load_module = int8_int4.base.load_module

        def load_without_cuda(name, path):
            if path.name == "reference.py":
                return fake_reference
            return original_load_module(name, path)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cpu-entry-fixture.json"
            with mock.patch.dict(os.environ, {"KBH_NUMERIC_STRESS": "1"}), \
                    mock.patch("builtins.print"), \
                    mock.patch.object(int8_int4.torch, "cuda", fake_cuda), \
                    mock.patch.object(int8_int4.torch, "device", return_value=nullcontext()), \
                    mock.patch.object(int8_int4.torch, "manual_seed"), \
                    mock.patch.object(int8_int4.torch, "set_float32_matmul_precision"), \
                    mock.patch.object(int8_int4.base, "load_module", side_effect=load_without_cuda), \
                    mock.patch.object(int8_int4, "simulate_weight_only_int8_int4",
                                      return_value=torch.zeros(
                                          (17, 128), dtype=torch.bfloat16)) as simulate, \
                    mock.patch.object(official_correctness, "check_correctness",
                                      wraps=official_correctness.check_correctness) as compare:
                status = int8_int4.main([
                    "--project", str(project), "--problem", str(problem),
                    "--output", str(output), "--tokens", "17",
                    "--seeds", "42", "123", "456",
                ])
                with self.assertRaises(SystemExit):
                    int8_int4.main([
                        "--project", str(project), "--problem", str(problem),
                        "--output", str(Path(temporary) / "invalid.json"),
                        "--seeds", "42",
                    ])
            report = json.loads(output.read_text())
        self.assertEqual(status, 0)
        self.assertEqual(simulate.call_count, 9)
        self.assertEqual(compare.call_count, 9)
        self.assertEqual(fake_cuda.empty_cache.call_count, 3)
        self.assertEqual(report["kind"], "int8_int4_weight_only_numeric_simulation_only")
        self.assertFalse(report["activation_quantized"])
        self.assertEqual(report["residual_bits"], 4)
        self.assertEqual(report["packed_weight_bits_per_element"], 12)
        self.assertAlmostEqual(report["logical_bytes_per_weight"], 1.53125)
        self.assertEqual(report["dequant_dtype"], "torch.bfloat16")
        self.assertEqual(report["native_status"], "not_run")
        self.assertEqual(len(report["cases"]), 9)
        self.assertEqual(report["stress_case_names"],
                         ["nominal", "small_hidden", "large_hidden"])
        self.assertEqual(compare.call_args_list[1].kwargs["override"]["bfloat16"]["atol"], 5e-4)
        self.assertEqual(compare.call_args_list[4].kwargs["override"]["bfloat16"]["rtol"], 0.05)
        self.assertEqual(compare.call_args_list[5].kwargs["override"]["bfloat16"]["atol"], 1.5)
        self.assertIn("max_abs_bf16_dequant_error",
                      report["cases"][0]["weight_quantization"]["w1_routed"])

    def test_partial_or_permuted_seeds_are_refused_before_model_load(self):
        project = PATH.parents[2]
        problem = project / "benchmarks/problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(SystemExit):
                int8_int4.main([
                    "--project", str(project), "--problem", str(problem),
                    "--output", str(Path(temporary) / "bad.json"),
                    "--seeds", "42", "123",
                ])


if __name__ == "__main__":
    unittest.main()
