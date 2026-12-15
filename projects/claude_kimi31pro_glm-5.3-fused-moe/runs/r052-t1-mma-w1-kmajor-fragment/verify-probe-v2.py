"""Fix only the host verifier's two-implementations-per-seed/case multiplicity assertion."""
from pathlib import Path
import ast

run = Path(__file__).resolve().parent
source = (run / "verify-probe-v1.py").read_text()
old = 'assert collections.Counter((item["seed"], item["case"]) for item in records) == collections.Counter(expected_pairs)'
new = 'assert collections.Counter((item["seed"], item["case"]) for item in records) == collections.Counter({pair: 2 for pair in expected_pairs})'
assert source.count(old) == 1
code = source.replace(old, new)
code = code.replace('"status": status, "failure_stage": failure_stage, "round": 52,',
                    '"status": status, "failure_stage": failure_stage, "round": 52,\n'
                    '    "host_verification_attempts": ["verify-probe-v1.log", "verify-probe-v2.log"],\n'
                    '    "first_verifier_stopped_before_object_dump_on_expected_two_per_pair_wrongly_written_as_one": True,')
ast.parse(code)
assert '"raw_probe_status": raw["status"]' in code
assert 'raw["passed"] == joint_speed_passed' in code
exec(compile(code, str(Path(__file__).resolve()), "exec"), {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"})
