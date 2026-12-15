"""R051 no-cap W1 compact partial mapping, frozen cap6 comparison, routes and numeric regression."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools"
sys.path.insert(0, str(TOOLS))
import t1_packed_mma_w1_ablation_probe as probe
import t1_packed_mma_w1_compact_partial_probe as capped_driver

torch = probe.torch


@unittest.skipUnless(torch.cuda.is_available(), "requires UUID-masked CUDA GPU")
class T1MmaW1SplitTest(unittest.TestCase):
    def test_fragment_mapping_dynamic_routes_and_fresh_computation(self):
        if torch.cuda.device_count() != 1:
            self.skipTest("requires exactly one masked GPU")
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        self.assertEqual(uuid, probe.helpers.REQUIRED_GPU_UUID.removeprefix("GPU-"))
        torch.set_float32_matmul_precision("highest")
        project = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE"
        default_build = project / "runs/r051-t1-mma-w1-launch-bound-ablation/build-unit-v1"
        ext = probe.extension(os.environ.get("R051_TEST_BUILD_DIR", default_build), probe.VARIANT)
        parent_run = project / "runs/r050-t1-mma-w1-compact-partial"
        cap_manifest = json.loads((parent_run / "evidence-manifest-v1.json").read_text())
        assert (parent_run / cap_manifest['build']['probe_object']).is_file()
        assert hashlib.sha256((parent_run / cap_manifest['build']['probe_object']).read_bytes()).hexdigest() == cap_manifest['build']['probe_object_sha256']
        cap_ext = capped_driver.extension(parent_run / "build-unit-v1", "mma8w1kcompact")
        cap_values = cap_ext.resource_probe()
        self.assertEqual(cap_values[:7], [40, 6, 0, 0, 256, 40, 6])
        self.assertEqual(cap_values[7:], [0, 0, 256])
        self.assertEqual(cap_manifest["speed_gate"]["H16_speed_passed"], False)
        e, h, i = 256, 4096, 2048
        with torch.device("cuda:0"), torch.no_grad():
            # Unselected experts remain zero. Multiple actual dynamic routes and
            # a duplicate token ID catch fixed-expert or skipped-work shortcuts.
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
            original_sample = (w1[13].clone(), w2[254].clone())
            packed = ext.pack_weights(w1, w2, w1s, w2s)
            self.assertTrue(all(t.data_ptr() != s.data_ptr()
                                for t, s in zip(packed, (w1, w2, w1s, w2s))))
            self.assertTrue(torch.equal(w1[13], original_sample[0]))
            self.assertTrue(torch.equal(w2[254], original_sample[1]))
            self.assertTrue(all(t.dtype == torch.bfloat16 and t.is_contiguous()
                                for t in packed))
            self.assertEqual(sum(t.numel() * t.element_size() for t in packed),
                             sum(t.numel() * t.element_size() for t in (w1, w2, w1s, w2s)))
            self.assertEqual(tuple(packed[0].shape), (e, h // 8, h // 16, 32, 4))
            self.assertEqual(tuple(packed[1].shape), (e, h // 8, i // 16, 32, 4))

            # Independent all-lane coordinate test over the first W2 tile.
            # b0=(k=2*p+inner,n=q), b1=(k=8+2*p+inner,n=q).
            original = w2s[0, :16, :8].float().reshape(2, 4, 2, 8)
            # Original dimensions are [k_half, k_pair, k_inner, column].
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            actual_fragment = packed[3][0, 0, 0].float()
            self.assertTrue(torch.equal(actual_fragment, expected_fragment),
                            "every lane's four BF16 values must match CUTLASS BLayout")
            # Validate W1 at a later tile as well, not only its origin.
            original = w1s[0, 32:48, 16:24].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 2, 2].float(), expected_fragment))
            # The final tile of the low half starts at K=2032, not K=2048.
            original = w1s[0, 2032:2048, 120:128].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 15, 127].float(), expected_fragment))
            # The first tile of the high half must preserve the same ABI.
            original = w1s[0, 2048:2064, 256:264].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 32, 128].float(), expected_fragment))

            values = ext.resource_probe()
            self.assertEqual(len(values), 10)
            self.assertLessEqual(values[0], 44, "No-cap W1 must remain within its 44-register parent budget")
            self.assertLessEqual(values[1], 5, "No-cap W1 should not retain cap6 register pressure")
            self.assertEqual(values[2:4], [0, 0], "W1 local/static shared bytes")
            self.assertEqual(values[4], 256)
            self.assertEqual(values[7:9], [0, 0], "W2 local/static shared bytes")
            self.assertEqual(values[9], 256)
            workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)
            cap_workspace = torch.empty_like(workspace)
            partial_bytes = 2 * 9 * h * 4
            hidden_bytes = 9 * i * 2
            down_bytes = 9 * h * 2
            self.assertEqual(workspace.numel(), partial_bytes + hidden_bytes + down_bytes)

            def reference():
                hidden_parts, down_parts = [], []
                for expert in ids[0].tolist() + [None]:
                    first = w1s[0].t().contiguous() if expert is None else w1[expert].t().contiguous()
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
            actual = ext.forward(x, ids, route_weights, *packed, workspace)
            actual_partial = workspace[:partial_bytes].view(torch.float32).reshape(2, 9, h)
            actual_hidden = workspace[partial_bytes:partial_bytes + hidden_bytes].view(torch.bfloat16).reshape(9, i)
            actual_down = workspace[partial_bytes + hidden_bytes:].view(torch.bfloat16).reshape(9, h)
            # Read true partial values before the finish epilogue. This verifies
            # both actual weight/input K offsets, not just the Python packer.
            for route, expert in ((0, 13), (8, None)):
                # Partial N is the original interleaved [gate0,up0,...] layout,
                # not the grouped [all gate, all up] layout used by full reference.
                source = w1s[0] if expert is None else w1[expert]
                for split in range(2):
                    begin = split * (h // 2)
                    expected_part = x[:, begin:begin + h // 2].float() @ source[begin:begin + h // 2].float()
                    difference = (actual_partial[split, route] - expected_part[0]).abs().max().item()
                    self.assertLess(difference, 0.002,
                                    f"partial route={route} split={split} difference={difference}")
            # This is an additional small-input engineering check, not the
            # official tolerance or any part of the H20 full-stress decision.
            for name, got, want in (("hidden", actual_hidden, expected_hidden),
                                    ("down", actual_down, expected_down),
                                    ("output", actual, expected)):
                difference = (got.float() - want.float()).abs().max().item()
                self.assertLess(difference, 0.002, f"{name} difference={difference}")
            original = actual.clone()
            x.mul_(1.25)
            refreshed = ext.forward(x, ids, route_weights, *packed, workspace)
            self.assertTrue(torch.equal(original, actual), "outputs must have independent storage")
            self.assertFalse(torch.equal(original, refreshed), "input must be recomputed")
            capped = cap_ext.forward(x, ids, route_weights, *packed, cap_workspace)
            self.assertTrue(torch.equal(actual, capped), "launch bound must not change output")
            self.assertTrue(torch.equal(workspace, cap_workspace), "all partial/hidden/down data must agree")
            expected_refreshed = reference()[0]
            self.assertLess((refreshed.float() - expected_refreshed.float()).abs().max().item(), 0.002)
            ids[0, 0] = 17
            route_zero = ext.forward(x, ids, route_weights, *packed, workspace)
            self.assertLess((route_zero.float() - reference()[0].float()).abs().max().item(), 0.002,
                            "route IDs must be consumed afresh without prepacked outputs")


if __name__ == "__main__":
    unittest.main()
