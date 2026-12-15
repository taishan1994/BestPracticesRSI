"""Pure-CPU fixtures for the standalone INT8 simulation; no timing claim."""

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
PATH = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/int8_numerics.py"
sys.path.insert(0, str(PATH.parent))
SPEC = importlib.util.spec_from_file_location("tested_int8_numerics", PATH)
int8 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(int8)


class Int8NumericsTest(unittest.TestCase):
    def test_zero_blocks_input_preservation_and_int8_roundtrip(self):
        x = torch.tensor([[0.0] * 128, [1.1, -2.0] + [0.0] * 126])
        original = x.clone()
        encoded, scales, diagnostics = int8.quantize_int8_blocks(x)
        decoded = encoded.float() * scales[..., None]
        self.assertEqual(encoded.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float32)
        self.assertEqual(scales[0, 0].item(), 1.0)
        self.assertEqual(diagnostics["zero_blocks"], 1)
        self.assertTrue(torch.equal(x, original))
        self.assertEqual(diagnostics["max_abs_roundtrip_error"],
                         (decoded - x.reshape(2, 1, 128)).abs().max().item())
        self.assertLessEqual(diagnostics["max_abs_roundtrip_error"],
                             scales[1, 0].item() / 2 + 1e-9)
        self.assertTrue(torch.all(encoded >= -127))
        self.assertTrue(torch.all(encoded <= 127))

    def test_both_operands_are_int8_and_scales_apply_per_row(self):
        x = torch.stack([torch.full((128,), v) for v in (1.0, 2.0, -4.0)])
        xq, xs, _ = int8.quantize_int8_blocks(x)
        w = torch.eye(128)
        w[0].fill_(2.0)
        w[1].fill_(-4.0)
        wq, ws, _ = int8.quantize_int8_blocks(w)
        actual = int8.integer_block_scaled_matmul(xq, xs, wq, ws)
        self.assertGreater(actual[1, 0].item(), actual[2, 0].item() + 1)
        self.assertLess(actual[0, 1].item(), actual[0, 2].item())
        with self.assertRaisesRegex(TypeError, "Both"):
            int8.integer_block_scaled_matmul(xq.float(), xs, wq, ws)
        with self.assertRaisesRegex(TypeError, "FP32"):
            int8.integer_block_scaled_matmul(xq, xs.double(), wq, ws)
        with self.assertRaisesRegex(ValueError, "divisible"):
            int8.quantize_int8_blocks(torch.zeros(1, 127))
        with self.assertRaisesRegex(ValueError, "finite"):
            int8.quantize_int8_blocks(torch.full((1, 128), float("nan")))

    def test_exact_integer_codes_and_scale_placement(self):
        xq = torch.ones((1, 1, 128), dtype=torch.int8)
        wq = torch.full((1, 1, 128), 2, dtype=torch.int8)
        xs = torch.full((1, 1), 0.5)
        ws = torch.full((1, 1), 2.0)
        actual = int8.integer_block_scaled_matmul(xq, xs, wq, ws)
        self.assertEqual(actual.item(), 256.0)
        self.assertEqual(int8.REQUIRED_SEEDS, (42, 123, 456))
        self.assertEqual(int8.quantize_int8_blocks(torch.ones(1, 128))[0].dtype,
                         torch.int8)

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
                uuid=int8.base.UUID.removeprefix("GPU-"))),
            manual_seed_all=mock.Mock(),
            empty_cache=mock.Mock(),
        )
        original_load_module = int8.base.load_module

        def load_without_cuda(name, path):
            if path.name == "reference.py":
                return fake_reference
            return original_load_module(name, path)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cpu-entry-fixture.json"
            with mock.patch.dict(os.environ, {"KBH_NUMERIC_STRESS": "1"}), \
                    mock.patch("builtins.print"), \
                    mock.patch.object(int8.torch, "cuda", fake_cuda), \
                    mock.patch.object(int8.torch, "device", return_value=nullcontext()), \
                    mock.patch.object(int8.torch, "manual_seed"), \
                    mock.patch.object(int8.torch, "set_float32_matmul_precision"), \
                    mock.patch.object(int8.base, "load_module", side_effect=load_without_cuda), \
                    mock.patch.object(int8, "simulate_int8", return_value=torch.zeros(
                        (17, 128), dtype=torch.bfloat16)) as simulate, \
                    mock.patch.object(official_correctness, "check_correctness",
                                      wraps=official_correctness.check_correctness) as compare:
                status = int8.main([
                    "--project", str(project), "--problem", str(problem),
                    "--output", str(output), "--tokens", "17",
                    "--seeds", "42", "123", "456",
                ])
                with self.assertRaises(SystemExit):
                    int8.main([
                        "--project", str(project), "--problem", str(problem),
                        "--output", str(Path(temporary) / "invalid.json"),
                        "--seeds", "42",
                    ])
            report = json.loads(output.read_text())
        self.assertEqual(status, 0)
        self.assertEqual(simulate.call_count, 9)
        self.assertEqual(compare.call_count, 9)
        self.assertEqual(fake_cuda.empty_cache.call_count, 3)
        self.assertEqual(report["kind"], "int8_numeric_simulation_only")
        self.assertEqual(report["native_status"], "not_run")
        self.assertEqual(len(report["cases"]), 9)
        self.assertEqual(report["stress_case_names"],
                         ["nominal", "small_hidden", "large_hidden"])
        self.assertEqual(compare.call_args_list[1].kwargs["override"]["bfloat16"]["atol"], 5e-4)
        self.assertEqual(compare.call_args_list[4].kwargs["override"]["bfloat16"]["rtol"], 0.05)
        self.assertEqual(compare.call_args_list[5].kwargs["override"]["bfloat16"]["atol"], 1.5)

    def test_small_real_reference_routing_gate_up_and_roundtrip(self):
        reference = int8.base.load_module(
            "int8_small_reference",
            PATH.parent.parent / "problems-rtxpro6000/01_glm52_fused_moe_c008_fused_silu/reference.py")
        torch.manual_seed(17)
        model = reference.Model(3, 2, 1, 1, 128, 128).eval()
        x = torch.randn((3, 128), dtype=torch.bfloat16)
        ids = torch.tensor([[0], [1], [0]], dtype=torch.int64)
        weights = torch.ones((3, 1), dtype=torch.bfloat16)
        w1q, w1s, _ = int8.quantize_int8_blocks(torch.cat([model.w1_routed, model.w1_shared]).detach())
        w2q, w2s, _ = int8.quantize_int8_blocks(torch.cat([model.w2_routed, model.w2_shared]).detach())
        with torch.no_grad():
            actual = int8.simulate_int8(model, (w1q, w1s, w2q, w2s), x, ids, weights)
            expected = model(x, ids, weights)
        self.assertGreater(expected.float().abs().mean().item(), 0.0)
        self.assertTrue(torch.allclose(expected.float(), actual.float(), atol=0.01, rtol=0.08))
        self.assertEqual(w1q.dtype, torch.int8)
        self.assertEqual(w2q.dtype, torch.int8)


if __name__ == "__main__":
    unittest.main()
