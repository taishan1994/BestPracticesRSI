"""Build the R1 component-screen solution from the pinned public fixture."""
import argparse
from pathlib import Path
import re


def build(fixture: Path, output: Path, indexed_moe: bool = False, absorb_mla: bool = False,
          cooperative_kda: bool = False, cooperative_moe: bool = False,
          cooperative_prefix: bool = False, split_mla: bool = False, packed_mla: bool = False,
          full_decode: bool = False):
    reference = (fixture / "reference.py").read_text()
    reference, marker, _ = reference.partition('if __name__ == "__main__":')
    if not marker:
        raise ValueError("Unexpected reference layout")
    baseline = (fixture / "baseline.py").read_text()
    start = baseline.index("class KDA(R.KDA):")
    baseline = baseline[start:].replace("R.", "")
    replacements = {
        r"x @ _wbf\((self\.\w+)\)": r"packed_gemv(x, \1)",
        r"\(o\.reshape\(H \* Dk\)\.to\(torch\.bfloat16\)\) @ _wbf\(self\.o_proj\)":
            "packed_gemv(o.reshape(H * Dk).to(torch.bfloat16), self.o_proj)",
        r"\(o\.reshape\(H \* cfg\.v_head\)\) @ _wbf\(self\.o_proj\)":
            "packed_gemv(o.reshape(H * cfg.v_head), self.o_proj)",
    }
    for pattern, replacement in replacements.items():
        baseline, count = re.subn(pattern, replacement, baseline)
        if not count:
            raise ValueError(f"Unexpected baseline layout for {pattern}")
    if baseline.count("_wbf(self.kv_b)") != 1 or baseline.count("packed_gemv(") != 8:
        raise ValueError("Projection replacements do not cover the pinned baseline")
    imports = "\nfrom packed_gemv import packed_gemv\n"
    if absorb_mla or split_mla or packed_mla:
        start = baseline.index("        kvb = ")
        end = baseline.index("\n\n\ndef _batch_wbf(", start)
        baseline = (
            baseline[:start]
            + '        o = absorbed_attention(q_nope, q_rope, st["c_kv"], st["k_rope"],\n'
            + f'                               self.kv_b, self.scale, split={split_mla}, '
              f'packed={packed_mla})\n'
              '        return packed_gemv(o.reshape(H * cfg.v_head), self.o_proj)\n'
            + baseline[end:]
        )
        imports += "from absorbed_mla import absorbed_attention\n"
    if indexed_moe:
        start = baseline.index("def _batch_wbf(")
        end = baseline.index("class Block(", start)
        baseline = (baseline[:start]
                    + "class MoE(MoE):\n    def step(self, x):\n        return moe_step(self, x)\n\n\n"
                    + baseline[end:])
        imports += "from indexed_moe import moe_step\n"
    binders = []
    if full_decode:
        if cooperative_prefix or cooperative_kda or cooperative_moe:
            raise ValueError("The fused decode owns all sublayers")
        imports += "from cooperative_decode import bind_decode\n"
        binders.append("        bind_decode(self)\n")
        loop = "        for i, blk in enumerate(self.blocks):\n            hidden = blk.step(hidden, state[i])\n        return hidden, state"
        if baseline.count(loop) != 1:
            raise ValueError("Unexpected decode loop")
        baseline = baseline.replace(loop, "        return self.single_launch_decode.step(hidden, state)")
    if cooperative_prefix:
        if cooperative_kda:
            raise ValueError("The cooperative prefix already owns KDA")
        imports += "from kda_prefix import bind_prefix\n"
        binders.append("        bind_prefix(self)\n")
        loop = "        for i, blk in enumerate(self.blocks):\n            hidden = blk.step(hidden, state[i])"
        if baseline.count(loop) != 1:
            raise ValueError("Unexpected decode loop")
        baseline = baseline.replace(loop,
                                    "        hidden = self.kda_prefix.step(hidden, state[:3])\n"
                                    "        hidden = self.blocks[3].step(hidden, state[3])")
    if cooperative_kda:
        imports += "from cooperative_kda import bind_kda\n"
        binders.append("        bind_kda(self)\n")
    if cooperative_moe:
        imports += "from cooperative_moe import bind_moe\n"
        binders.append("        bind_moe(self)\n")
    if binders:
        marker = "    def step(self, hidden, state):"
        if baseline.count(marker) != 1:
            raise ValueError("Unexpected benchmark Model definition")
        baseline = baseline.replace(
            marker,
            "    def load_state_dict(self, state_dict, strict=True, assign=False):\n"
            "        result = super().load_state_dict(state_dict, strict=strict, assign=assign)\n"
            + "".join(binders)
            + "        return result\n\n" + marker,
        )
    output.write_text(
        reference + imports
        + "\ndef _wbf(layer):\n    return layer.weight_bf()\n\n"
        + baseline,
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--indexed-moe", action="store_true")
    parser.add_argument("--absorb-mla", action="store_true")
    parser.add_argument("--cooperative-kda", action="store_true")
    parser.add_argument("--cooperative-moe", action="store_true")
    parser.add_argument("--cooperative-prefix", action="store_true")
    parser.add_argument("--split-mla", action="store_true")
    parser.add_argument("--packed-mla", action="store_true")
    parser.add_argument("--full-decode", action="store_true")
    args = parser.parse_args()
    build(args.fixture, args.output, args.indexed_moe, args.absorb_mla, args.cooperative_kda,
          args.cooperative_moe, args.cooperative_prefix, args.split_mla, args.packed_mla,
          args.full_decode)
