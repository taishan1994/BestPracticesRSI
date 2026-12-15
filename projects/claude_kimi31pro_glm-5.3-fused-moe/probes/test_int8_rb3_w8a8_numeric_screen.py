import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                    "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools"))
import int8_rb3_w8a8_numeric_screen as probe
import int8_int4_residual_bits_scaling_screen as r035


torch = probe.torch


class W8A8ActivationQuantizationTest(unittest.TestCase):
    def test_zero_block_uses_unit_scale_and_zero_codes(self):
        x = torch.zeros((2, 128), dtype=torch.bfloat16)
        high, scales, decoded = probe.quantize_int8_blocks(x)
        self.assertEqual(int(high.abs().max()), 0)
        self.assertEqual(scales.tolist(), [[1.0], [1.0]])
        self.assertTrue(torch.equal(decoded, x))

    def test_blocks_have_independent_scales_and_symmetric_range(self):
        x = torch.zeros((1, 256), dtype=torch.bfloat16)
        x[0, 0] = 1.27
        x[0, 128] = -0.0127
        x[0, 1] = 0.04
        x[0, 129] = 0.0004
        high, scales, decoded = probe.quantize_int8_blocks(x)
        self.assertEqual(high.shape, (1, 2, 128))
        self.assertEqual(scales.shape, (1, 2))
        self.assertEqual(int(high[0, 0, 0]), 127)
        self.assertEqual(int(high[0, 1, 0]), -127)
        self.assertEqual(int(high.abs().max()), 127)
        self.assertAlmostEqual(float(scales[0, 0]),
                               float(x[0, 0].float().abs() / 127.0), places=8)
        self.assertAlmostEqual(float(scales[0, 1]),
                               float(x[0, 128].float().abs() / 127.0), places=8)
        self.assertEqual(decoded.dtype, torch.bfloat16)
        self.assertTrue(bool(torch.isfinite(decoded).all()))
        self.assertLessEqual(float((decoded.float() - x.float()).abs().max()), 0.05)

    def test_quantizer_rejects_unsupported_dtype_and_partial_block(self):
        with self.assertRaises(ValueError):
            probe.quantize_int8_blocks(torch.zeros((2, 128), dtype=torch.float32))
        with self.assertRaises(ValueError):
            probe.quantize_int8_blocks(torch.zeros((2, 127), dtype=torch.bfloat16))

    def test_frozen_r035_hash_guard_matches_original(self):
        source = (Path(r035.__file__).read_bytes())
        self.assertEqual(hashlib.sha256(source).hexdigest(),
                         "0d2439320e06232cdcd80adb74e187ada39f70206139e6df53eea871e9124be5")

    def test_shared_zero_expert_control_all_three_modes(self):
        # E=0 isolates the shared expert and avoids any routed-work simulation.
        h, i, top_k = 128, 128, 1
        weights1 = torch.zeros((1, 2 * i, h), dtype=torch.bfloat16)
        weights2 = torch.zeros((1, h, i), dtype=torch.bfloat16)
        ref = SimpleNamespace(E=0, top_k=top_k, H=h, I=i,
                              w1_shared=weights1, w2_shared=weights2)
        w1 = r035.r030.quantize_int8_int4_blocks(weights1, residual_bits=3)
        w2 = r035.r030.quantize_int8_int4_blocks(weights2, residual_bits=3)
        weights_q = (w1[0], w1[1], w1[2], w2[0], w2[1], w2[2])
        generator = torch.Generator().manual_seed(91)
        x = torch.randn((3, h), generator=generator, dtype=torch.bfloat16)
        ids = torch.zeros((3, top_k), dtype=torch.int64)
        route_weights = torch.ones_like(ids, dtype=torch.bfloat16)
        for mode in probe.MODES:
            output = probe.simulate_w8a8(ref, weights_q, mode, x, ids, route_weights)
            self.assertEqual(output.shape, (3, h))
            self.assertEqual(int(output.abs().max()), 0)

    def test_r035_frozen_control_is_unchanged_for_zero_weights(self):
        h, i, top_k = 128, 128, 1
        weights1 = torch.zeros((1, 2 * i, h), dtype=torch.bfloat16)
        weights2 = torch.zeros((1, h, i), dtype=torch.bfloat16)
        ref = SimpleNamespace(E=0, top_k=1, H=h, I=i,
                              w1_shared=weights1, w2_shared=weights2)
        w1 = r035.r030.quantize_int8_int4_blocks(weights1, residual_bits=3)
        w2 = r035.r030.quantize_int8_int4_blocks(weights2, residual_bits=3)
        weights_q = (w1[0], w1[1], w1[2], w2[0], w2[1], w2[2])
        x = torch.ones((1, h), dtype=torch.bfloat16)
        ids = torch.zeros((1, 1), dtype=torch.int64)
        route_weights = torch.ones_like(ids, dtype=torch.bfloat16)
        output = r035.simulate_modes(ref, weights_q, 3, 0, x, ids, route_weights)
        self.assertEqual(int(output.abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
