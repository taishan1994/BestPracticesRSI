import copy
import tempfile
import unittest
from pathlib import Path
from dashboard.hardware import analyze


class HardwareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'raw.txt').write_text('test fixture', encoding='utf-8')
        self.report = {'schema_version':1,'title':'fixture','node':'node','recorded_at':'2026-12-04T00:00:00+08:00','specifications':[], 'measurements':[{
            'name':'HBM','unit':'GB/s','measured':900,'official':1000,'official_source':'https://example.com/spec',
            'measured_basis':'single GPU read+write','official_basis':'single GPU read+write',
            'command':'fixture','tool_version':'v1','evidence':['raw.txt'],
            'load':{'coverage':1,'warmup_seconds':5,'steady_seconds':30,'repeats':3,
                    'sweep':[{'size':1,'rate':500},{'size':2,'rate':890},{'size':4,'rate':900}],
                    'telemetry':['raw.txt'],'limit_analysis':'fixture'}}]}

    def row(self): return analyze(self.report,self.root)['measurements'][0]

    def test_full_evidence_and_ratio(self):
        row=self.row()
        self.assertTrue(row['saturation_complete'])
        self.assertEqual(row['attainment_pct'],90)

    def test_utilization_alone_does_not_establish_saturation(self):
        self.report['measurements'][0]['load']={'utilization':100}
        self.assertFalse(self.row()['saturation_complete'])

    def test_mismatched_basis_and_missing_values(self):
        self.report['measurements'][0]['official_basis']='two GPU aggregate'
        self.assertIsNone(self.row()['attainment_pct'])
        self.report['measurements'][0]['measured']=None
        self.assertIn('未测',self.row()['saturation_gaps'])

    def test_unstable_sweep_partial_coverage_missing_telemetry(self):
        load=self.report['measurements'][0]['load']
        load['sweep'][-1]['rate']=1800
        load['coverage']=.5
        load['telemetry']=[]
        self.assertGreaterEqual(len(self.row()['saturation_gaps']),3)

    def test_escape_and_nonfinite_rejected(self):
        self.report['measurements'][0]['evidence']=['../outside']
        with self.assertRaises(ValueError): self.row()
        self.report['measurements'][0]['evidence']=[]
        self.report['measurements'][0]['measured']=float('inf')
        with self.assertRaises(ValueError): self.row()
