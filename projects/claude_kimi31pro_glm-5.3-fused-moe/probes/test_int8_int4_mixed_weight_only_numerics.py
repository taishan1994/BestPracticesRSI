"""Pure-CPU fixtures for per-matrix INT8/INT8+INT4 precision isolation."""

import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/int8_int4_mixed_weight_only_numerics.py"
sys.path.insert(0, str(PATH.parent))
SPEC = importlib.util.spec_from_file_location(
    "tested_int8_int4_mixed_weight_only_numerics", PATH)
mixed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mixed)
int8_int4 = mixed.int8_int4


class Int8Int4MixedPrecisionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.high = torch.randint(-127, 128, (3, 2, 128), dtype=torch.int8)
        self.low = torch.randint(-7, 8, (3, 2, 128), dtype=torch.int8)
        self.scales = torch.rand((3, 2), dtype=torch.float32) * 0.01 + 1e-4

    def test_full_mode_matches_r030_bitwise(self):
        actual = mixed.dequantize_mode(
            self.high, self.low, self.scales, "full")
        expected = int8_int4.dequantize_int8_int4_blocks_to_bf16(
            self.high, self.low, self.scales)
        self.assertTrue(torch.equal(actual, expected))

    def test_high_mode_matches_zero_residual_bitwise(self):
        actual = mixed.dequantize_mode(
            self.high, self.low, self.scales, "high")
        expected = int8_int4.dequantize_int8_int4_blocks_to_bf16(
            self.high, torch.zeros_like(self.low), self.scales)
        self.assertTrue(torch.equal(actual, expected))

    def test_high_mode_keeps_scale_and_high_part(self):
        high = torch.full((2, 1, 128), 7, dtype=torch.int8)
        low = torch.full((2, 1, 128), -7, dtype=torch.int8)
        scales = torch.full((2, 1), 0.5, dtype=torch.float32)
        decoded = mixed.dequantize_mode(high, low, scales, "high")
        self.assertTrue(torch.equal(decoded, torch.full_like(decoded, 3.5)))

    def test_gate_high_zeroes_only_first_half(self):
        # W1 layout is [2I, H]; the first I rows are gate.
        expected_low = self.low.clone()
        expected_low[:, :1, :] = 0
        expected = int8_int4.dequantize_int8_int4_blocks_to_bf16(
            self.high, expected_low, self.scales)
        actual = mixed.dequantize_mode(
            self.high, self.low, self.scales, "gate_high")
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(torch.equal(
            actual, mixed.dequantize_mode(self.high, self.low, self.scales, "full")))

    def test_up_high_zeroes_only_second_half(self):
        expected_low = self.low.clone()
        expected_low[:, 1:, :] = 0
        expected = int8_int4.dequantize_int8_int4_blocks_to_bf16(
            self.high, expected_low, self.scales)
        actual = mixed.dequantize_mode(
            self.high, self.low, self.scales, "up_high")
        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(torch.equal(
            actual, mixed.dequantize_mode(self.high, self.low, self.scales, "full")))

    def test_assignment_bytes_match_declared_budget(self):
        expected = {
            "A_control_full_full": 9903538176,
            "B_w1_full_w2_high": 8829796352,
            "C_w1_high_w2_full": 7756054528,
            "D_all_high": 6682312704,
        }
        for name, (w1_mode, w2_mode) in mixed.MODES.items():
            total = mixed.assignment_bytes(w1_mode, w2_mode)
            self.assertEqual(total, expected[name], name)
            self.assertLessEqual(
                abs(mixed.mode_bytes_per_weight(w1_mode) - 1.53125)
                if w1_mode == "full" else abs(mixed.mode_bytes_per_weight(w1_mode) - 1.03125),
                1e-12)
        # Full R030 budget is the same 1.53125 B/weight over all elements.
        elements = (mixed.W1_ROUTED_ELEMENTS + mixed.W2_ROUTED_ELEMENTS
                    + mixed.W1_SHARED_ELEMENTS + mixed.W2_SHARED_ELEMENTS)
        self.assertEqual(elements, 6467616768)
        self.assertAlmostEqual(
            mixed.assignment_bytes("full", "full") / elements, 1.53125, places=12)

    def test_rejects_unknown_mode_and_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "Unknown precision mode"):
            mixed.dequantize_mode(self.high, self.low, self.scales, "int4")
        with self.assertRaisesRegex(ValueError, "3D"):
            mixed.dequantize_mode(
                self.high[0], self.low[0], self.scales[0], "gate_high")
        with self.assertRaisesRegex(TypeError, "INT8"):
            mixed.dequantize_mode(
                self.high.float(), self.low, self.scales, "high")
        with self.assertRaisesRegex(TypeError, "FP32"):
            mixed.dequantize_mode(
                self.high, self.low, self.scales.double(), "high")
        bad = self.low.clone()
        bad[0, 0, 0] = 8
        with self.assertRaisesRegex(ValueError, "INT4 range"):
            mixed.dequantize_mode(self.high, bad, self.scales, "high")


if __name__ == "__main__":
    unittest.main()
