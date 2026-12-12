"""Reporting and score protocol isolation regressions."""
import unittest

import pandas as pd

from .benchmark_audit import describe
from .vendor_reports import merge_into_matrix, ranking_view


class BenchmarkAuditTests(unittest.TestCase):
    def test_same_label_without_shared_protocol_keeps_independent_report_runs(self):
        frame = pd.DataFrame({'Benchmark': ['Vendor', 'Release Date', 'Example'],
                              'A': ['Maker A', '', '77'], 'B': ['Maker B', '', '88'], 'GitHub': [''] * 3})
        observations = [{
            'benchmark': f'Example [Vendor report: {source}]', 'model': model, 'vendor': 'Maker ' + model,
            'score': score, 'source_id': source, 'locator': 'table=1', 'release_date': '',
        } for source, model, score in [('report1', 'A', 55), ('report2', 'B', 65)]]
        merged, evidence = merge_into_matrix(frame, observations, strict_protocols=True)
        ranked, aliases = ranking_view(merged, set(), keep_report_protocols=True)
        rows = ranked.set_index('Benchmark')
        self.assertNotIn('Example', rows.index)
        self.assertEqual(list(rows.loc['Example [Vendor report: report1]', ['A', 'B']]), ['0.55', ''])
        self.assertEqual(list(rows.loc['Example [Vendor report: report2]', ['A', 'B']]), ['', '0.65'])
        self.assertEqual(evidence['conflicts'], 0)
        self.assertIn('Example', aliases)

    def test_diagnostics_show_original_impact_and_processing(self):
        name = 'Example [Vendor report: verified]'
        evidence = {'rows': {name: [{'score_unit': 'percent', 'publisher': 'P', 'condition': 'tools off',
                                    'status': 'accepted', 'source_status': 'cached'}, {'status': 'conflict'}]}}
        summary = describe(name, {'Numerator_Cap': 3.6, 'Denominator_Cap': 10, 'S_Imp_Raw': .36, 'S_Imp': .6},
                           evidence, [], None, None, observed_only=True, archived_input=True)
        self.assertEqual(summary['impact']['weighted_coverage'], .36)
        self.assertEqual(summary['scoring']['protocols'], ['tools off'])
        self.assertEqual(summary['processing']['counts'], {'accepted': 1, 'conflict': 1})
        self.assertEqual(summary['processing']['source_statuses'], {'cached': 1})
