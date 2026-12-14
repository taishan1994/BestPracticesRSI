"""Build the R16-only standalone candidate from its bundled authorized baseline."""
from pathlib import Path
root = Path(__file__).resolve().parent
base = (root / 'r16_r12_fallback.py').read_text()
# Exact fallback code except names that would collide with R16 builds/classes.
base = base.replace('.build_r16_fallback', '.build_r12')
base = base.replace('class Model(nn.Module):', 'class _R12Model(nn.Module):')
base += '\nfrom torch.utils.cpp_extension import load as _load\n'
base += """_r16_build = Path(__file__).resolve().parent / '.build_r16'
_r16_build.mkdir(exist_ok=True)
_r16 = _load(name='glm52_moe_r16',
    sources=[str(Path(__file__).with_name('r16_fused.cu'))],
    extra_cuda_cflags=['-O3', '-std=c++17'], build_directory=str(_r16_build))
"""
base += (root / 'r16_model_append.py').read_text().replace('class Model(_R12Model):', 'class Model(_R12Model):')
(root / 'solution.py').write_text(base)
print('assembled', root / 'solution.py')
