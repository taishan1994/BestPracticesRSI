"""Pure-CPU fixtures for the packed INT8+INT4 native probe; no timing claim."""

import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools/int8_int4_packed_stream_probe.py"
sys.path.insert(0, str(PATH.parent))
SPEC = importlib.util.spec_from_file_location("tested_int8_int4_packed_stream_probe", PATH)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
int8_int4 = probe.int8_int4


class Int8Int4PackedProbeTest(unittest.TestCase):
    def test_pack_unpack_round_trip_covers_full_nibble_range(self):
        pattern = torch.tensor([-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
                               dtype=torch.int8)
        low = pattern[(torch.arange(32)[:, None] + torch.arange(128)[None, :]) % 15]
        low = low.to(torch.int8).clone()
        packed = probe.pack_residual(low)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(packed.shape), (16, 128))
        self.assertTrue(torch.equal(probe.unpack_residual(packed), low))
        for value in range(-7, 8):
            column = torch.full((2, 4), value, dtype=torch.int8)
            restored = probe.unpack_residual(probe.pack_residual(column))
            self.assertTrue(torch.equal(restored, column), f"nibble {value}")

    def test_pack_rejects_wrong_type_shape_and_range(self):
        with self.assertRaisesRegex(TypeError, "torch.int8"):
            probe.pack_residual(torch.zeros((2, 4), dtype=torch.int16))
        with self.assertRaisesRegex(ValueError, "even K"):
            probe.pack_residual(torch.zeros((3, 4), dtype=torch.int8))
        bad = torch.zeros((2, 4), dtype=torch.int8)
        bad[0, 0] = 8
        with self.assertRaisesRegex(ValueError, "INT4 range"):
            probe.pack_residual(bad)
        with self.assertRaisesRegex(TypeError, "torch.uint8"):
            probe.unpack_residual(torch.zeros((1, 4), dtype=torch.int8))

    def test_pack_expert_transposes_and_matches_r030_dequant(self):
        torch.manual_seed(5)
        m, k = 4, 128
        high = torch.randint(-127, 128, (m, k), dtype=torch.int8)
        low = torch.randint(-7, 8, (m, k), dtype=torch.int8)
        scales = torch.rand((m, 1), dtype=torch.float32) * 0.01 + 1e-4
        high_t, packed, scales_t = probe.pack_expert(high, low, scales)
        self.assertEqual(tuple(high_t.shape), (k, m))
        self.assertEqual(tuple(packed.shape), (k // 2, m))
        self.assertEqual(tuple(scales_t.shape), (k // 128, m))
        self.assertTrue(torch.equal(high_t, high.t().contiguous()))
        self.assertTrue(torch.equal(scales_t, scales.t().contiguous()))
        self.assertTrue(torch.equal(probe.unpack_residual(packed), low.t().contiguous()))

        from_packed = probe.dequant_from_packed(high_t, packed, scales_t)
        direct = int8_int4.dequantize_int8_int4_blocks_to_bf16(
            high.reshape(m, k // 128, 128), low.reshape(m, k // 128, 128), scales)
        self.assertEqual(from_packed.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(from_packed.t().contiguous(), direct))

    def test_pack_expert_rejects_bad_scale_layout(self):
        high = torch.zeros((4, 128), dtype=torch.int8)
        low = torch.zeros((4, 128), dtype=torch.int8)
        with self.assertRaisesRegex(TypeError, "float32"):
            probe.pack_expert(high, low, torch.zeros((4, 1), dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "scales must be"):
            probe.pack_expert(high, low, torch.zeros((1, 4), dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "divisible by 128"):
            probe.pack_expert(torch.zeros((4, 64), dtype=torch.int8),
                              torch.zeros((4, 64), dtype=torch.int8),
                              torch.zeros((4, 1), dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
