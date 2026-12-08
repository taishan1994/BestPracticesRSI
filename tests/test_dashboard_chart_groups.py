import copy
import unittest
from dashboard.chart_groups import validate_groups


class ChartGroupTests(unittest.TestCase):
    def setUp(self):
        self.config = {'schema_version':1, 'default_group':'same-config', 'groups':[
            {'id':'same-config','title':'fixed recipe','note':'concurrency scan',
             'points':[{'id':'c64','label':'C64'},{'id':'c373','label':'C373'}]}]}

    def test_explicit_group_does_not_change_input(self):
        before=copy.deepcopy(self.config)
        validate_groups(self.config, {'c64','c373'})
        self.assertEqual(self.config, before)

    def test_missing_or_duplicate_record_rejected(self):
        with self.assertRaises(ValueError): validate_groups(self.config, {'c64'})
        self.config['groups'][0]['points'].append({'id':'c64','label':'repeat'})
        with self.assertRaises(ValueError): validate_groups(self.config, {'c64','c373'})

    def test_unknown_default_rejected(self):
        self.config['default_group']='missing'
        with self.assertRaises(ValueError): validate_groups(self.config, {'c64','c373'})
