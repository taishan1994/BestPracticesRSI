"""R059 parallel finish/combine with complete GEMM/reference, mapping and dynamic-route checks."""
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE/benchmarks/tools"
sys.path.insert(0, str(TOOLS))
import t1_packed_mma_parallel_epilogue_probe as probe

torch = probe.torch


@unittest.skipUnless(torch.cuda.is_available(), "requires UUID-masked CUDA GPU")
class T1MmaParallelEpilogueTest(unittest.TestCase):
    def test_fragment_mapping_dynamic_routes_and_fresh_computation(self):
        if torch.cuda.device_count() != 1:
            self.skipTest("requires exactly one masked GPU")
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        self.assertEqual(uuid, probe.helpers.REQUIRED_GPU_UUID.removeprefix("GPU-"))
        torch.set_float32_matmul_precision("highest")
        project = ROOT / "projects/claude_kimi31pro_GLM-5.3-Fused-MoE"
        default_build = project / "runs/r059-t1-mma-parallel-epilogue/build-unit-v1"
        ext = probe.extension(os.environ.get("R059_TEST_BUILD_DIR", default_build), "mma8parallelepilogue")
        e, h, i = 256, 4096, 2048
        finish_map = [(route, col) for route in range(9) for slice_index in range(8)
                      for col in range(slice_index * 256, (slice_index + 1) * 256)]
        self.assertEqual(len(finish_map), len(set(finish_map)))
        self.assertEqual(set(finish_map), {(route, col) for route in range(9) for col in range(2048)})
        combine_map = [block * 256 + thread for block in range(16) for thread in range(256)]
        self.assertEqual(len(combine_map), len(set(combine_map)))
        self.assertEqual(set(combine_map), set(range(4096)))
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
            self.assertEqual(tuple(packed[0].shape), (e, h // 32, h // 8, 32, 2, 4))
            self.assertEqual(tuple(packed[1].shape), (e, h // 8, i // 16, 32, 4))
            self.assertEqual(tuple(packed[0].stride()),
                             (h // 32 * h // 8 * 256, h // 8 * 256, 256, 8, 4, 1))
            self.assertEqual((packed[0].data_ptr() | packed[2].data_ptr()) % 16, 0)

            # Both K16 pieces share one contiguous 16-byte lane record. Test every lane
            # and both pieces at non-origin and both-half boundary coordinates.
            for expert, tensor, k_group, n_tile in ((13, packed[0], 127, 511),
                                                     (13, packed[0], 63, 3),
                                                     (0, packed[2], 64, 5),
                                                     (0, packed[2], 1, 3)):
                source = w1s if tensor is packed[2] else w1
                for k_piece in (0, 1):
                    k_tile = 2 * k_group + k_piece
                    original = source[expert, 16*k_tile:16*(k_tile+1),
                                      8*n_tile:8*(n_tile+1)].float().reshape(2, 4, 2, 8)
                    expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
                    self.assertTrue(torch.equal(tensor[expert, k_group, n_tile, :, k_piece, :].float(),
                                                expected_fragment),
                                    f'W1 pair128 coordinate mismatch {expert}/{k_tile}/{n_tile}')

            # Independent all-lane coordinate test over the first W2 tile.
            # b0=(k=2*p+inner,n=q), b1=(k=8+2*p+inner,n=q).
            original = w2s[0, :16, :8].float().reshape(2, 4, 2, 8)
            # Original dimensions are [k_half, k_pair, k_inner, column].
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            actual_fragment = packed[3][0, 0, 0].float()
            self.assertTrue(torch.equal(actual_fragment, expected_fragment),
                            "every lane's four BF16 values must match CUTLASS BLayout")
            # Prove both original half boundaries map to distinct, correct packed fragments.
            for half, k_group, n_tile in ((0, 7, 3), (1, 63, 7)):
                k_begin = half * (i // 2) + 16 * k_group
                original = w2s[0, k_begin:k_begin + 16, 8*n_tile:8*(n_tile+1)].float().reshape(2, 4, 2, 8)
                expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
                actual_fragment = packed[3][0, n_tile, half * 64 + k_group].float()
                self.assertTrue(torch.equal(actual_fragment, expected_fragment),
                                f'W2 half={half} K-group={k_group} non-origin fragment')
            # Standalone non-origin, low-end and high-start paired-K32 checks.
            original = w1s[0, 32:48, 24:32].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 1, 3, :, 0, :].float(), expected_fragment))
            original = w1s[0, 2032:2048, 120:128].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 63, 15, :, 1, :].float(), expected_fragment))
            original = w1s[0, 2048:2064, 256:264].float().reshape(2, 4, 2, 8)
            expected_fragment = original.permute(3, 1, 0, 2).reshape(32, 4)
            self.assertTrue(torch.equal(packed[2][0, 64, 32, :, 0, :].float(), expected_fragment))

            values = ext.resource_probe()
            self.assertEqual(len(values), 9)
            self.assertLessEqual(values[0], 40, "Fused register target must preserve six-CTA W1 capacity")
            self.assertGreaterEqual(values[1], 6, "Theoretical CTA/SM must make 1128 resident")
            self.assertEqual(values[2], 0, "No local spill")
            # The API reports 32 B of declared route weights; cuobjdump additionally
            # reports the cooperative launch's 1024 B reserved shared allocation.
            self.assertEqual(values[3], 32, "Eight FP32 route weights only")
            self.assertEqual(values[4], 256)
            self.assertEqual(values[5], 1, "Device cooperative launch is mandatory")
            self.assertEqual(values[6], 188)
            self.assertEqual(values[7], 1128)
            self.assertEqual(values[8], 1, "Cooperative grid capacity must be checked on the actual GPU")
            self.assertGreaterEqual(values[6] * values[1], values[7])
            # No counter-zero initialization is hidden outside the timed forward.
            workspace = torch.empty(ext.workspace_bytes(), dtype=torch.uint8)
            workspace.fill_(0xA5)
            partial_bytes = 2 * 9 * h * 4
            hidden_bytes = 9 * i * 2
            w2_partial_bytes = 2 * 9 * h * 4
            self.assertEqual(workspace.numel(), partial_bytes + hidden_bytes + w2_partial_bytes)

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
            actual_down_parts = workspace[partial_bytes + hidden_bytes:].view(torch.float32).reshape(2, 9, h)
            actual_down = (actual_down_parts[0] + actual_down_parts[1]).bfloat16()
            # Verify the real CUDA K offsets and FP32 stores, not only packed aliases.
            for route, expert in ((0, 13), (8, None)):
                source = w2s[0] if expert is None else w2[expert]
                for split in range(2):
                    expected_part = (expected_hidden[route:route+1, split*i//2:(split+1)*i//2].float()
                                     @ source[split*i//2:(split+1)*i//2].float())
                    difference = (actual_down_parts[split, route:route+1] - expected_part).abs().max().item()
                    self.assertLess(difference, 0.002,
                                    f'W2 partial route={route} split={split} difference={difference}')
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
            repeated_outputs = []
            for _ in range(16):
                workspace.fill_(0xA5)
                repeated = ext.forward(x, ids, route_weights, *packed, workspace)
                repeated_outputs.append(repeated)
                self.assertTrue(torch.equal(repeated, original),
                                "same input routes/weights must be deterministic after grid barriers")
                self.assertNotEqual(repeated.data_ptr(), actual.data_ptr())
            self.assertTrue(torch.equal(actual, original), "earlier output must not be overwritten")
            x.mul_(1.25)
            workspace.fill_(0xA5)
            refreshed = ext.forward(x, ids, route_weights, *packed, workspace)
            self.assertTrue(torch.equal(original, actual), "outputs must have independent storage")
            self.assertFalse(torch.equal(original, refreshed), "input must be recomputed")
            expected_refreshed = reference()[0]
            self.assertLess((refreshed.float() - expected_refreshed.float()).abs().max().item(), 0.002)
            ids[0, 0] = 17
            workspace.fill_(0xA5)
            route_zero = ext.forward(x, ids, route_weights, *packed, workspace)
            self.assertLess((route_zero.float() - reference()[0].float()).abs().max().item(), 0.002,
                            "route IDs must be consumed afresh without prepacked outputs")

            # A misaligned tensor would be invalid for the actual uint4 ABI. Reject it
            # before forward launches any kernel; do not silently repair or reinterpret it.
            misaligned = list(packed)
            odd_storage = torch.empty(packed[2].numel() + 1, dtype=torch.bfloat16)
            misaligned[2] = odd_storage[1:].view_as(packed[2])
            self.assertNotEqual(misaligned[2].data_ptr() % 16, 0)
            with self.assertRaisesRegex(RuntimeError, "16-byte aligned"):
                ext.forward(x, ids, route_weights, *misaligned, workspace)
            torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
