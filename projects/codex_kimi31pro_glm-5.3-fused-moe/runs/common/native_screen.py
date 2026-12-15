"""Explicit native CUDA screener, never a replacement official evaluator."""
from __future__ import annotations
import math, statistics, os
from collections.abc import Callable
import torch

GPU5_UUID = "GPU-2a744e7c-1aff-5d3f-4f90b-legacy"  # replaced below
def assert_gpu5(env=os.environ):
    required = "GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b"
    if env.get("CUDA_VISIBLE_DEVICES") != required:
        raise ValueError(f"GPU5 UUID required, got {env.get('CUDA_VISIBLE_DEVICES')!r}")

def geometric_mean(xs):
    a = list(xs)
    if not a or any((not math.isfinite(x) or x <= 0) for x in a):
        raise ValueError("expected finite positive values")
    return math.exp(statistics.mean(map(math.log, a)))

def make_schedule(order, repeats=2):
    if not order or len(set(order)) != len(order):
        raise ValueError("nonempty unique method IDs are required")
    out = []
    for _ in range(repeats):
        out += [order, list(reversed(order))]
    return out

def check_equivalent(actual, expected, *, bitwise=True):
    if not torch.is_tensor(actual):
        raise TypeError("native candidate did not return a tensor")
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("shape/dtype changed")
    if not actual.is_contiguous():
        raise ValueError("noncontiguous output is outside contract")
    if not torch.isfinite(actual).all():
        raise FloatingPointError("nonfinite native output")
    delta = (actual.float() - expected.float()).abs()
    bad = int((delta > .08 + .08 * expected.float().abs()).sum())
    if bitwise and not torch.equal(actual, expected):
        raise AssertionError(f"output not bitwise equal: {float(delta.max())}, {bad} mismatches")
    if not bitwise and bad:
        raise AssertionError(f"output tolerance mismatch: {float(delta.max())}, {bad} mismatches")
    return {"max_abs_error": float(delta.max()), "tolerance_bad": bad,
            "bitwise_equal": torch.equal(actual, expected)}

def measure(*args, fn, expected=None, warmup=10, samples=15,
            flush=None, require_bitwise=True):
    if expected is None:
        expected = fn(*args)
    check_equivalent(expected, expected, bitwise=require_bitwise)
    flush = torch.empty(32 * 1024 * 1024, dtype=torch.float32,
                        device=expected.device) if flush is None else flush
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(samples):
        flush.zero_(); torch.cuda.synchronize()
        first, second = torch.cuda.Event(True), torch.cuda.Event(True)
        first.record(); actual = fn(*args); second.record(); second.synchronize()
        check_equivalent(actual, expected, bitwise=require_bitwise)
        times.append(first.elapsed_time(second))
    return {"median_ms": statistics.median(times), "samples_ms": times}

class NativeScreen(unittest := __import__("unittest").TestCase):
    def test_invalid_values_do_not_make_a_score(self):
        for bad in [[], [0], [-1], [float('nan')], [float('inf')]]:
            with self.assertRaises(ValueError):
                geometric_mean(bad)
        self.assertAlmostEqual(geometric_mean([1, 4, 16]), 4)
    def test_schedule_is_reversal_not_interleaving_stages(self):
        self.assertEqual(make_schedule(["parent", "candidate"], 1),
                         [["parent", "candidate"], ["candidate", "parent"]])
        with self.assertRaises(ValueError):
            make_schedule(["dupe", "dupe"])

if __name__ == '__main__':
    __import__('unittest').main()
