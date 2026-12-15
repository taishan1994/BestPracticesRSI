"""Real-shape T=1 GEMV regression on two selected nonzero experts + shared."""
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools"
sys.path.insert(0, str(TOOLS))
import t1_packed_gemv_probe as probe


torch = probe.torch


@unittest.skipUnless(torch.cuda.is_available(), "requires UUID-masked CUDA GPU")
class T1PackedGemvTest(unittest.TestCase):
    def test_official_nested_tolerance_adapter(self):
        sys.path.insert(0, str(TOOLS.parent))
        from src.eval.correctness import check_correctness, tolerance_for_dtype
        from src.eval.numeric_stress import numeric_stress_cases, tolerance_for_case
        problem = TOOLS.parent / "problems-rtxpro6000/01_glm52_fused_moe_c010_device_groups_lda"
        metadata = probe.base.yaml.safe_load((problem / "problem.yaml").read_text())
        cases = numeric_stress_cases(metadata["name"])
        self.assertEqual([case.name for case in cases],
                         ["nominal", "small_hidden", "large_hidden"])
        expected = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
        for case in cases:
            tolerance = tolerance_for_case(metadata["tolerance"], case)
            effective = tolerance_for_dtype(torch.bfloat16, tolerance)
            with self.subTest(case=case.name):
                self.assertEqual(set(effective), {"atol", "rtol"})
                self.assertTrue(all(isinstance(value, float) for value in effective.values()))
                result = probe.error_metrics(expected.clone(), expected, check_correctness,
                                             tolerance, effective)
                self.assertTrue(result["passed"])
                self.assertEqual(result["tolerance"], effective)
                self.assertLessEqual(result["max_excess"], 0.0)
                wrong = expected + 4
                rejected = probe.error_metrics(wrong, expected, check_correctness,
                                               tolerance, effective)
                expected_excess = 4 - effective["atol"] - effective["rtol"]
                self.assertFalse(rejected["passed"])
                self.assertEqual(rejected["bad_elements"], 2)
                self.assertAlmostEqual(rejected["max_excess"], expected_excess, delta=1e-6)

    def test_dynamic_routes_intermediate_roundtrip_and_fresh_computation(self):
        if torch.cuda.device_count() != 1:
            self.skipTest("requires exactly one masked GPU")
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        self.assertEqual(uuid, probe.helpers.REQUIRED_GPU_UUID.removeprefix("GPU-"))
        build = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/runs/r044-t1-packed-gemv/build-gemv-unit-v1"
        ext = probe.extension(build)
        e, h, i = 256, 4096, 2048
        with torch.device("cuda:0"), torch.no_grad():
            # Unselected experts are zero; correctness cannot come from a dense
            # approximation or from always selecting expert 0.
            w1 = torch.zeros((e, h, h), dtype=torch.bfloat16)
            w2 = torch.zeros((e, i, h), dtype=torch.bfloat16)
            w1s = torch.zeros((1, h, h), dtype=torch.bfloat16)
            w2s = torch.zeros((1, i, h), dtype=torch.bfloat16)
            generator = torch.Generator(device="cuda").manual_seed(91)
            for weight, indices in ((w1, (13, 254)), (w2, (13, 254)),
                                    (w1s, (0,)), (w2s, (0,))):
                for index in indices:
                    weight[index].normal_(0, 0.02, generator=generator)
            ids = torch.tensor([[13, 254, 13, 0, 254, 17, 32, 13]], dtype=torch.int64)
            route_weights = torch.linspace(-0.8, 1.2, 8, dtype=torch.bfloat16).reshape(1, 8)
            x = torch.randn((1, h), dtype=torch.bfloat16, generator=generator) * 0.02
            workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)

            def reference():
                hidden_parts, down_parts = [], []
                for route, expert in enumerate([13, 254, 13, 0, 254, 17, 32, 13, None]):
                    first = w1s[0].t().contiguous() if expert is None else w1[expert].t().contiguous()
                    # Undo gate/up interleave before the mathematical GEMM.
                    plain = first.reshape(i, 2, h).permute(1, 0, 2).reshape(2 * i, h)
                    accum = x.float() @ plain.float().t()
                    gate = accum[:, :i].bfloat16().float()
                    up = accum[:, i:].bfloat16().float()
                    hidden = (torch.nn.functional.silu(gate) * up).bfloat16()
                    second = w2s[0] if expert is None else w2[expert]
                    down = (hidden.float() @ second.float()).bfloat16()
                    hidden_parts.append(hidden)
                    down_parts.append(down)
                hidden_all = torch.cat(hidden_parts)
                down_all = torch.cat(down_parts)
                total = down_all[8].float().clone()
                for route in range(8):
                    total += down_all[route].float() * route_weights[0, route].float()
                return total.bfloat16().reshape(1, h), hidden_all, down_all

            expected, expected_hidden, expected_down = reference()
            actual = ext.forward(x, ids, route_weights, w1, w2, w1s, w2s, workspace)
            actual_hidden = workspace[:9 * i * 2].view(torch.bfloat16).reshape(9, i)
            actual_down = workspace[9 * i * 2:].view(torch.bfloat16).reshape(9, h)
            for name, got, want in (("hidden", actual_hidden, expected_hidden),
                                    ("down", actual_down, expected_down),
                                    ("output", actual, expected)):
                difference = (got.float() - want.float()).abs().max().item()
                self.assertLess(difference, 0.002, f"{name} difference={difference}")
            original = actual.clone()
            x.mul_(1.25)
            refreshed = ext.forward(x, ids, route_weights, w1, w2, w1s, w2s, workspace)
            self.assertTrue(torch.equal(original, actual), "outputs must have independent storage")
            self.assertFalse(torch.equal(original, refreshed), "input must be recomputed")
            expected_refreshed = reference()[0]
            self.assertLess((refreshed.float() - expected_refreshed.float()).abs().max().item(), 0.002)


if __name__ == "__main__":
    unittest.main()
