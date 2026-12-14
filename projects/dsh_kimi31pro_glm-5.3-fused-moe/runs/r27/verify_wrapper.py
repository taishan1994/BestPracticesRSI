"""Only R27 source validation; does not modify any implementation or baseline."""
from pathlib import Path
import hashlib

old = Path("candidates/r23/solution.py").read_bytes()
source = Path("candidates/r27/solution.py").read_bytes()
prefix = b'"""R27: double the CUTLASS threadblock and warp N tile extents.\n\nBoth grouped GEMMs retain BF16 inputs, K=32, five stages, device-only\nscheduling, SwiGLU, the shared expert, and weighted FP32 scatter. The current\nexpert counts, row offsets, coordinates, pointers, and CPU total-row check are\nretained. This version does not cache routed outputs or change other paths.\n"""\n\n'
start = b"from pathlib import Path"
body = start + old.split(start, 1)[1].replace(b"r23", b"r27")
print("byte_exact_body_after_r23_names=", source.split(start, 1)[1] == body.split(start, 1)[1])
print("source_len", len(source), "generation_len", len(prefix + body), file=__import__("sys").stderr)
assert prefix + body == source
print("final_sha256", hashlib.sha256(Path("candidates/r27/solution.py").read_bytes()).hexdigest())
compile(Path("candidates/r27/solution.py").read_text(), "candidates/r27/solution.py", "exec")
print("compile=PASS")
Path("runs/r27/wrapper-canonical.sha256").write_text(hashlib.sha256(Path("candidates/r27/solution.py").read_bytes()).hexdigest() + "\n", encoding="ascii")
