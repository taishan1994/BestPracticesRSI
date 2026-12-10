"""Generate a cache-controlled replay without changing the frozen scorer."""
from pathlib import Path
import sys


def main():
    source, output = map(Path, sys.argv[1:])
    original = source.read_text(encoding="utf-8")
    marker = '    best = float("inf")\n    for _ in range(trials):\n        t0 = time.perf_counter()\n'
    if original.count(marker) != 1:
        raise ValueError("The frozen timing loop does not match the expected source")
    insertion = '''    # Apply the same eviction to both isolated children, outside the timer.
    props = torch.cuda.get_device_properties(0)
    l2 = getattr(props, "L2_cache_size", getattr(props, "l2_cache_size", 0))
    device_bytes = max(512 * 1024**2, 4 * l2)
    scratch = torch.zeros(device_bytes, device="cuda", dtype=torch.uint8)
    print(f"L2 sweep bytes={device_bytes} reported_l2_bytes={l2} context={ctx} trials={trials}",
          file=sys.stderr, flush=True)
    best = float("inf")
    for _ in range(trials):
        scratch.bitwise_xor_(1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
'''
    output.write_text(original.replace(marker, insertion), encoding="utf-8")


if __name__ == "__main__":
    main()
