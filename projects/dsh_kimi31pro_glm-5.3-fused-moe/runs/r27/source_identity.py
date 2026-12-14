"""Read-only source identity verification for R27."""
from pathlib import Path
import ast
import hashlib

r23_cuda = Path("candidates/r23/r23_cutlass_grouped.cu").read_bytes()
r27_cuda = Path("candidates/r27/r27_cutlass_grouped.cu").read_bytes()
old_tb = "  using TB = cutlass::gemm::GemmShape<32, 128, 32>;"
new_tb = "  using TB = cutlass::gemm::GemmShape<32, 256, 32>;"
old_warp = "  using Warp = cutlass::gemm::GemmShape<16, 64, 32>;"
new_warp = "  using Warp = cutlass::gemm::GemmShape<16, 128, 32>;"
derived = r23_cuda.replace(old_tb.encode(), new_tb.encode()).replace(old_warp.encode(), new_warp.encode())
assert derived == r27_cuda
assert hashlib.sha256(r23_cuda).hexdigest() == "a8266c5393fc6272c76806b7501295aba1cd9d159aa5abc56540b70d311fdf71"
print("cuda_only_N_and_warpN_config_changed=", derived == r27_cuda)
print("inverse_N_config_restores_R23=", r27_cuda.replace(new_tb.encode(), old_tb.encode()).replace(new_warp.encode(), old_warp.encode()) == r23_cuda)
print("r27_cuda_sha256=", hashlib.sha256(r27_cuda).hexdigest())

r23_wrapper = Path("candidates/r23/solution.py").read_bytes()
r27_wrapper = Path("candidates/r27/solution.py").read_bytes()
prefix = "from pathlib import Path".encode()
old_body = r23_wrapper.replace("r23".encode(), "r27".encode()).split(prefix, 1)[1]
new_body = r27_wrapper.split(prefix, 1)[1]
assert old_body == new_body
print("wrapper_only_release_names_after_docstring=", old_body == new_body)
ast.parse(r27_wrapper.decode())
print("wrapper_syntax=PASS")
print("r27_wrapper_sha256=", hashlib.sha256(r27_wrapper).hexdigest())
