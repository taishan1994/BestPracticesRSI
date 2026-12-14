"""Regression coverage for structural upstream-evidence guards; no CUDA used."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from tools.evaluation_identity import (
    assess_candidate, assert_source_hash, public_cwd_matches_collector,
)


def package(tmp: Path):
    root = tmp / "benchmarks" / "cuda"
    (root / "src" / "eval").mkdir(parents=True)
    problem = root / "problems-rtxpro6000" / "02_deepseek_nsa"
    problem.mkdir(parents=True)
    (problem / "check.py").write_text("ROOT=Path(__file__).resolve().parents[2]")
    (problem / "reference.py").write_text("# original reference identifier")
    (problem / "solution.py").write_bytes(b"my_candidate_kernel")
    return root, problem


def fixture(tmp: Path):
    root, problem = package(tmp)
    frozen = tmp / "frozen" / "solution.py"
    frozen.parent.mkdir()
    frozen.write_bytes((problem / "solution.py").read_bytes())
    report = tmp / "check.log"
    report.write_text("cuda_language: ok\nPASS\n")
    return root, problem, frozen, report


def expect_error(action, message: str):
    try:
        action()
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"must reject {message}")


def test_binding_to_hash_and_package_not_to_pass_text():
    with tempfile.TemporaryDirectory() as td:
        root, problem, frozen, report = fixture(Path(td))
        evidence = assess_candidate(frozen, problem / "solution.py", report, problem, root)
        assert evidence["structure_compatible"]
        assert "validation_required" in evidence
        assert len(evidence["source_sha256"]) == 64
        assert public_cwd_matches_collector(problem / "check.py", problem, root)


def test_empty_report_is_never_a_proof_file():
    with tempfile.TemporaryDirectory() as td:
        root, problem, frozen, report = fixture(Path(td))
        report.write_text("")
        expect_error(lambda: assess_candidate(frozen, problem / "solution.py", report, problem, root), "empty")


def test_public_candidate_needs_the_declared_problems_path():
    with tempfile.TemporaryDirectory() as td:
        root, problem, frozen, report = fixture(Path(td))
        other = frozen.parent / "other-solution.py"
        other.write_bytes(frozen.read_bytes())
        expect_error(lambda: assess_candidate(frozen, other, report, problem, root), "declared public problem")


def test_same_digest_accepts_case_and_real_substitution_still_fails():
    assert_source_hash("DEADbeef" * 8, "deadBEEF" * 8)
    expect_error(lambda: assert_source_hash("a" * 64, "b" * 64), "hash mismatch")
    with tempfile.TemporaryDirectory() as td:
        root, problem, frozen, report = fixture(Path(td))
        (problem / "solution.py").write_bytes(b"different")
        expect_error(lambda: assess_candidate(frozen, problem / "solution.py", report, problem, root), "hash mismatch")


def test_nested_checker_directory_is_rejected():
    with tempfile.TemporaryDirectory() as td:
        root, _ = package(Path(td))
        nested = root / "problems-rtxpro6000/02_deepseek_nsa/deeper"
        nested.mkdir()
        copied = nested / "check.py"
        copied.write_text("ROOT=Path(__file__).resolve().parents[2]")
        expect_error(lambda: public_cwd_matches_collector(copied, nested, root), "parents")
