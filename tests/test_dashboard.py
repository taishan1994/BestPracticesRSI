import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dashboard.__main__ import render, server
from dashboard.model import record_file, snapshot, validate_record, within


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / "projects/test").mkdir(parents=True)
        (self.root / "projects/test/README.md").write_text("# Test project\n", encoding="utf-8")
        (self.root / "evidence.md").write_text("Actual evidence", encoding="utf-8")
        self.record = {"schema_version": 1, "id": "r1", "project": "projects/test", "round": 1,
                       "recorded_at": "2026-12-03T12:00:00+08:00", "title": "candidate", "workload": "C20 p90",
                       "status": "observed", "metrics": {"throughput_tok_s": 0, "ttft_ms": None}, "evidence": ["evidence.md"]}

    def write_record(self, record=None):
        path = self.root / "input.json"
        path.write_text(json.dumps(record or self.record), encoding="utf-8")
        return record_file(self.root, "iteration", path)

    def test_missing_metrics_and_zero_are_distinct(self):
        self.write_record()
        row = snapshot(self.root)["iterations"][0]
        self.assertEqual(row["metrics"]["throughput_tok_s"], 0)
        self.assertIsNone(row["metrics"]["ttft_ms"])
        self.assertNotIn("tpot_ms", row["metrics"])
        self.assertNotIn("comparison_key", row)

    def test_knowledge_usage_counts_records_with_an_explicit_application(self):
        ref = "knowledge/methodologies/lesson.md"
        source = self.root / ref
        source.parent.mkdir(parents=True)
        source.write_text("# A methodology\n", encoding="utf-8")
        usage = {"ref": ref, "usage": "Used the independent reference to check the new kernel"}
        self.write_record(dict(self.record, knowledge_refs=[ref]))
        self.write_record(dict(self.record, id="r2", knowledge_refs=[ref], knowledge_uses=[usage]))
        other_project = self.root / "projects/other"
        other_project.mkdir()
        self.write_record(dict(self.record, project="projects/other", id="r2",
                               knowledge_uses=[dict(usage, usage="Used it to select the validation shapes")]))
        with self.assertRaisesRegex(ValueError, "knowledge_uses"):
            self.write_record(dict(self.record, id="invalid", knowledge_uses=[dict(usage, usage=" ")]))
        with self.assertRaisesRegex(ValueError, "重复"):
            self.write_record(dict(self.record, id="duplicate", knowledge_uses=[usage, usage]))

        data = snapshot(self.root)
        card = next(card for card in data["knowledge"] if card["id"] == ref)
        self.assertEqual(card["usage_count"], 2)
        self.assertEqual({use["uid"] for use in card["uses"]}, {"projects/test::r2", "projects/other::r2"})
        self.assertEqual({use["usage"] for use in card["uses"]},
                         {usage["usage"], "Used it to select the validation shapes"})
        for row in data["iterations"]:
            self.assertEqual(row["knowledge_refs"], [ref])
        self.assertEqual(data["warnings"], [])

    def test_record_is_exclusive_and_no_temporary_file_remains(self):
        target = self.write_record()
        before = target.read_bytes()
        with self.assertRaises(FileExistsError): self.write_record(dict(self.record, title="overwrite"))
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    def test_record_project_must_match_its_directory(self):
        path = self.write_record()
        (self.root / "projects/other").mkdir()
        path.write_text(json.dumps(dict(self.record, project="projects/other")), encoding="utf-8")
        result = snapshot(self.root)
        self.assertEqual(result["iterations"], [])
        self.assertTrue(any("不一致" in warning for warning in result["warnings"]))

    def test_invalid_numeric_and_time_contracts(self):
        for value in (-1, float("nan"), float("inf"), True, "100"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_record(dict(self.record, metrics={"ttft_ms": value}), "iteration", self.root)
        with self.assertRaises(ValueError): validate_record(dict(self.record, recorded_at="2026-12-03T12:00:00"), "iteration", self.root)
        with self.assertRaises(ValueError): validate_record(dict(self.record, stages="running"), "iteration", self.root)

    def test_confirmed_requires_evidence_and_decision(self):
        with self.assertRaises(ValueError): validate_record(dict(self.record, status="confirmed", evidence=[]), "iteration", self.root)
        validate_record(dict(self.record, status="confirmed", decision="caller verified gates"), "iteration", self.root)

    def test_accuracy_uses_percentage_and_preserves_null(self):
        self.write_record(dict(self.record, metrics={"accuracy_pct": 79}))
        self.write_record(dict(self.record, id="r2", metrics={"accuracy_pct": None}))
        result = snapshot(self.root)
        self.assertEqual(result["metrics"]["accuracy_pct"]["unit"], "%")
        self.assertEqual([row["metrics"]["accuracy_pct"] for row in result["iterations"]], [79, None])
        with self.assertRaises(ValueError):
            validate_record(dict(self.record, metrics={"accuracy_pct": 100.01}), "iteration", self.root)

    def test_paths_cannot_escape_workspace(self):
        for path in ("../secret", "projects/../../secret", "/etc/passwd", "C:\\secret", "projects\\test"):
            with self.subTest(path=path), self.assertRaises(ValueError): within(self.root, path)

    def test_dangling_links_and_partial_json_are_visible(self):
        self.write_record(dict(self.record, knowledge_refs=["knowledge/missing.md"], change_refs=["missing-change"]))
        directory = self.root / "projects/test/observability/iterations"
        (directory / "partial.json").write_text('{"schema_version":', encoding="utf-8")
        result = snapshot(self.root)
        self.assertEqual(len(result["iterations"]), 1)
        self.assertEqual(len(result["warnings"]), 3)

    def test_snapshot_version_does_not_change_without_new_data(self):
        self.write_record()
        self.assertEqual(snapshot(self.root)["version"], snapshot(self.root)["version"])
        self.write_record(dict(self.record, id="r2", round=2))
        self.assertEqual(len(snapshot(self.root)["iterations"]), 2)

    def test_legacy_import_retains_verdict_and_does_not_make_gains(self):
        directory = self.root / "projects/test/reports/closeout/data"
        directory.mkdir(parents=True)
        (directory / "optimization-iterations.csv").write_text(
            "workload,round,change,explanation,throughput_tok_s,status\n"
            "8192/1,0,baseline,base,100,正式基准\n"
            "8192/1,1,change,test,120,单轮筛选，未晋级\n", encoding="utf-8")
        rows = snapshot(self.root)["iterations"]
        self.assertEqual([r["status"] for r in rows], ["baseline", "not_promoted"])
        self.assertEqual([r["source_line"] for r in rows], [2, 3])
        self.assertTrue(all(r["comparison_key"] is None and r["recorded_at"] is None for r in rows))

    def test_research_is_not_imported_as_local_performance(self):
        directory = self.root / "projects/test/research/paper"
        directory.mkdir(parents=True)
        (directory / "REPORT.md").write_text("# External measurement\n1000 tok/s\n", encoding="utf-8")
        result = snapshot(self.root)
        self.assertEqual(result["iterations"], [])
        self.assertEqual(result["knowledge"][0]["category"], "research")

    def test_historical_associations_are_explicit_and_scope_preserved(self):
        directory = self.root / "projects/test/reports/closeout/data"
        directory.mkdir(parents=True)
        csv_path = directory / "optimization-iterations.csv"
        csv_path.write_text("workload,round,change,throughput_tok_s,status\nC20,confirmation,check,120,已完整确认并发布\n", encoding="utf-8")
        (self.root / "knowledge/confirmed").mkdir(parents=True)
        (self.root / "knowledge/confirmed/lesson.md").write_text("# Lesson\n", encoding="utf-8")
        (self.root / "dashboard").mkdir()
        index = {"schema_version": 1, "historical": [{"source": csv_path.relative_to(self.root).as_posix(), "round": "confirmation", "workloads": ["C20"], "knowledge_refs": ["knowledge/confirmed/lesson.md"], "note": "Project-level index, not causal proof"}]}
        (self.root / "dashboard/associations.json").write_text(json.dumps(index), encoding="utf-8")
        result = snapshot(self.root)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["iterations"][0]["knowledge_refs"], ["knowledge/confirmed/lesson.md"])
        self.assertEqual(result["iterations"][0]["association_note"], "Project-level index, not causal proof")

    def test_untrusted_document_cannot_break_out_of_data_script(self):
        (self.root / "knowledge/confirmed").mkdir(parents=True)
        (self.root / "knowledge/confirmed/x.md").write_text('# Test\n</script><script>alert("x")</script>', encoding="utf-8")
        html = render(snapshot(self.root))
        payload = html.split('<script id="dashboard-data" type="application/json">')[1].split('</script>')[0]
        decoded = json.loads(payload)
        self.assertNotIn("<", payload)
        self.assertIn("</script>", decoded["documents"]["knowledge/confirmed/x.md"]["text"])
        self.assertNotIn("/* DASHBOARD_", html)

    def test_change_contract_and_knowledge_relation(self):
        (self.root / "knowledge/confirmed").mkdir(parents=True)
        (self.root / "knowledge/confirmed/x.md").write_text("# Lesson\nScope\n", encoding="utf-8")
        change = {"schema_version": 1, "id": "change-1", "recorded_at": self.record["recorded_at"], "title": "Framework", "status": "implemented", "files": ["evidence.md"], "evidence": ["evidence.md"]}
        path = self.root / "change-input.json"
        path.write_text(json.dumps(change), encoding="utf-8")
        record_file(self.root, "change", path)
        self.write_record(dict(self.record, knowledge_refs=["knowledge/confirmed/x.md"], change_refs=["change-1"]))
        result = snapshot(self.root)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(len(result["changes"]), 1)

    def test_server_only_serves_read_only_snapshot_and_page(self):
        self.write_record()
        httpd = server(self.root, 0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_port}"
            with urlopen(url + "/api/snapshot") as response:
                self.assertEqual(len(json.load(response)["iterations"]), 1)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
            with urlopen(url) as response: self.assertIn(b'data-mode="live"', response.read())
            for path in ("/evidence.md", "/../evidence.md", "/api/record"):
                with self.assertRaises(HTTPError) as error: urlopen(url + path)
                self.assertEqual(error.exception.code, 404)
            with self.assertRaises(HTTPError) as error: urlopen(Request(url + "/api/snapshot", data=b"{}"))
            self.assertEqual(error.exception.code, 501)
        finally:
            httpd.shutdown(); httpd.server_close(); thread.join()


if __name__ == "__main__": unittest.main()
