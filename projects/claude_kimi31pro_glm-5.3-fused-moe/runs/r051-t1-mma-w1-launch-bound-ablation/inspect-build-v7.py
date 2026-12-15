"""Run the verified parent static analyzer with only the R051 source/admission substitutions.

Preserve the full expanded analyzer as inspect-generated-v1.py. This launcher does
not call forward; the analyzer imports CUDA only after the external UUID-masked
run_logged launcher has established its environment.
"""
from pathlib import Path
import hashlib
import json


run = Path(__file__).resolve().parent
project = run.parents[1]
parent = run.parent / "r050-t1-mma-w1-compact-partial"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parent_audit = json.loads((parent / "source-audit-v1.json").read_text())
audit = json.loads((run / "source-audit-v1.json").read_text())
template_path = parent / "inspect-build-v1.py"
assert sha(template_path) == "49943312fc50213ee1c56feb4d5f11c609aefeb807bb44a9e0c89fa9eb33794f"
assert sha(parent / "evidence-manifest-v1.json") == audit["parent_r050_manifest_sha256"]
text = template_path.read_text()
for old, new in sorted((
    ('run.parent / "r048-t1-mma-w1-cross-cta-k-split"', 'run.parent / "r050-t1-mma-w1-compact-partial"'),
    ('"t1_packed_mma_w1_compact_partial_probe.cu"', '"t1_packed_mma_w1_ablation_probe.cu"'),
    ('"t1_packed_mma_w1_compact_partial_probe.py"', '"t1_packed_mma_w1_ablation_probe.py"'),
    ('"tests/test_t1_mma_w1_compact_partial_probe.py"', '"tests/test_t1_mma_w1_ablation_probe.py"'),
    ('"t1_packed_mma_w1_compact_partial_probe.cuda.o"', '"t1_packed_mma_w1_ablation_probe.cuda.o"'),
    ('"t1_bf16_mma_w1_compact_v1.so"', '"t1_bf16_mma_w1_nocap_v1.so"'),
    ('"t1_bf16_mma_w1_compact_v1"', '"t1_bf16_mma_w1_nocap_v1"'),
    ('parent / "sass-unit-v4.txt"', 'parent / "sass-unit-v1.txt"'),
    ('audit["cuda_frozen"]', 'audit["frozen"]["cuda"]'),
    ('audit["driver_frozen"]', 'audit["frozen"]["driver"]'),
    ('audit["unit_frozen"]', 'audit["frozen"]["unit"]'),
    ('audit[key]', 'audit["source_sha256"][key]'),
    ("R050", "R051"),
), key=lambda item: len(item[0]), reverse=True):
    # Long paths include the shorter CUDA/driver filenames; replace them first.
    assert old in text, old
    text = text.replace(old, new)
text = text.replace(
    '"w1_registers_at_most_measured_six_cta_budget": resources_api["w1"]["num_regs"] <= 42\n'
    '                                                  and usage["w1"]["registers"] <= 42,\n'
    '    "w1_theoretical_six_active_blocks_per_sm": resources_api["w1"]["theoretical_max_active_blocks_per_sm"] == 6,',
    '"w1_registers_within_44_parent_budget": resources_api["w1"]["num_regs"] <= 44\n'
    '                                           and usage["w1"]["registers"] <= 44,\n'
    '    "w1_theoretical_at_most_five_without_six_cta_target": '
    'resources_api["w1"]["theoretical_max_active_blocks_per_sm"] <= 5,\n'
    '    "launch_bound_removed_from_all_branches": '
    '"__launch_bounds__(THREADS)" in source.read_text() and "First ? 6 : 1" not in source.read_text(),')
text = text.replace('"W1 compact equivalent partial address; inherited six-CTA target; K mapping/grid/finish/W2/combine unchanged"',
                    '"Only remove the six-CTA target; compact address/K mapping/grid/finish/W2/combine unchanged"')
text = text.replace('output = run / "compile-resource-v1.json"',
                    'report["analyzer_template_sha256"] = sha(template_path)\n'
                    'report["expanded_analyzer_sha256"] = sha(run / "inspect-generated-v1.py")\n'
                    'report["source_generation_audit_sha256"] = sha(run / "prepare-ablation-v2.py")\n'
                    'report["frozen_cap6_object_sha256"] = json.loads((parent / "evidence-manifest-v1.json").read_text())["build"]["probe_object_sha256"]\n'
                    'output = run / "compile-resource-v1.json"')
assert text.count('output = run / "compile-resource-v1.json"') == 1
assert '"w1_theoretical_at_most_five' in text and '42,' not in text
assert 'audit["frozen"]["cuda"]' in text
text = text.replace('build.mkdir()', 'build.mkdir(exist_ok=True)\n'
                    'assert (build / "t1_bf16_mma_w1_nocap_v1.so").is_file()\n'
                    '# v5 compiled this unchanged source before failing on an obsolete dump filename.\n'
                    'assert not (run / "compile-resource-v1.json").exists()')
text = text.replace('inspect-generated-v1.py', 'inspect-generated-v3.py')
# v6 already dumped these closed files from the unchanged object. Do not accept a changed byte on resume.
resume_names = ("sass-unit-v1.txt", "resource-usage-unit-v1.txt", "w1-loop-carried-chain-sass-unit-v1.txt")
prior_artifacts = {name: sha(run / name) for name in resume_names if (run / name).is_file()}
text = text.replace('    assert not (run / name).exists(), name',
                    '    if name == "compile-resource-v1.json":\n'
                    '        assert not (run / name).exists(), name\n'
                    '    elif (run / name).exists():\n'
                    '        assert sha(run / name) == prior_artifacts[name], name')
text = text.replace('output = run / "compile-resource-v1.json"',
                    'assert all(sha(run / name) == digest for name, digest in prior_artifacts.items())\n'
                    'report["resume_static_artifacts"] = prior_artifacts\n'
                    'output = run / "compile-resource-v1.json"')
assert '__file__' in text  # Required: Path(__file__) anchors execution in the new R051 run.
generated = run / "inspect-generated-v3.py"
assert not generated.exists()
generated.write_text(text)
exec(compile(text, str(generated), "exec"),
     {"__name__": "__main__", "__file__": str(generated),
      "template_path": template_path, "parent": parent, "prior_artifacts": prior_artifacts})
