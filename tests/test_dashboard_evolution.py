import tempfile
import unittest
from pathlib import Path
from dashboard.model import validate_record


class EvolutionOwnershipTests(unittest.TestCase):
    def test_explicit_source_and_framework_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'projects/example').mkdir(parents=True)
            record = dict(schema_version=1, id='evolution-test', title='test',
                          recorded_at='2026-12-08T12:00:00+08:00', status='proposed',
                          project=None, source_project='projects/example',
                          frameworks=['ReproduceRSI', 'Dashboard'], files=[], evidence=[])
            validate_record(record, 'change', root)
            for invalid in ('Dashboard', [None], ['']):
                with self.subTest(frameworks=invalid):
                    with self.assertRaises(ValueError):
                        validate_record(dict(record, frameworks=invalid), 'change', root)
            for invalid in ('../outside', 'projects/missing'):
                with self.subTest(source_project=invalid):
                    with self.assertRaises(ValueError):
                        validate_record(dict(record, source_project=invalid), 'change', root)
            # Old global records remain valid without new fields.
            record.pop('source_project')
            record.pop('frameworks')
            validate_record(record, 'change', root)
