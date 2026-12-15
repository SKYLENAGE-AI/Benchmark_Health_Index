"""Separate protocol evidence from family display and source labels."""
import unittest

import pandas as pd

from .benchmark_groups import descriptor, primary_reason, strategy_order
from .score_provenance import build_score_provenance
from .vendor_reports import merge_into_matrix
from .verified_report_protocols import configured_index, protocol_index, verified_protocol


class VerifiedReportProtocolsTests(unittest.TestCase):
    def setUp(self):
        self.name = 'ExampleBench (Pass@1) [Vendor report: verified-example-v1-pass1]'
        self.frame = pd.DataFrame({'Benchmark': ['Vendor', 'Release Date'], 'GitHub': ['', '']})
        self.index = protocol_index([{
            'id': 'example-v1-pass1', 'label': 'ExampleBench (Pass@1)',
            'dataset': 'v1 locked test split', 'metric': 'Pass@1',
            "settings": "No tools; organizer's grading", 'unit': 'percent',
            'members': [{'source_id': s, 'source_url': f'https://{s}.example/report',
                         'raw_benchmark': 'ExampleBench (Pass@1)', 'condition': 'no tools',
                         'evidence_url': f'https://{s}.example/methodology', 'evidence': 'Source documents the same test and pass@1.'}
                        for s in ['alpha', 'beta']],
        }])

    def row(self, source, model, score, metric='Pass@1', condition='no tools'):
        return dict(benchmark=f'ExampleBench ({metric}) [Vendor report: {source}]',
                    raw_benchmark=f'ExampleBench ({metric})', model=model, raw_model=model,
                    score=score, score_unit='percent', condition=condition, source_id=source,
                    source_url=f'https://{source}.example/report', publisher=source.title(),
                    vendor='Captured', release_date='', locator='table=1;row=2;column=3')

    def merge(self, *obs):
        return merge_into_matrix(self.frame, obs, strict_protocols=True, protocol_index=self.index)

    def test_complementary_models_join_and_duplicate_evidence_is_preserved(self):
        merged, info = self.merge(self.row('alpha', 'Model One', 42), self.row('beta', 'Model Two', 53),
                                  self.row('beta', 'Model One', 42), self.row('alpha', 'Model Three', 64))
        payload = merged.set_index('Benchmark').loc[self.name]
        self.assertEqual({name: payload[name] for name in ('Model One', 'Model Two', 'Model Three')},
                         {'Model One': '0.42', 'Model Two': '0.53', 'Model Three': '0.64'})
        self.assertEqual(len(info['evidence'][self.name]), 4)
        self.assertEqual(info['verified_merges'][0]['models'], 3)
        visible, ledger = build_score_provenance(merged, {'rows': info['evidence']})
        self.assertEqual(ledger['diagnostics']['observed_cells'], 3)
        self.assertEqual(visible.set_index('Benchmark').at[self.name, 'Model One'], '0.42')

    def test_different_metrics_settings_and_unlisted_sources_never_join(self):
        rows = [self.row('alpha', 'One', 42), self.row('beta', 'Two', 53, metric='Pass@3'),
                self.row('beta', 'Three', 64, condition='with tools'), self.row('other', 'Four', 90)]
        merged, info = self.merge(*rows)
        self.assertEqual(merged.set_index('Benchmark').loc[self.name, ['One', 'Two', 'Three', 'Four']].tolist(),
                         ['0.42', '', '', ''])
        self.assertEqual(len(info['verified_merges']), 0)
        changed_url = dict(rows[0], source_url='https://alpha.example/another-release')
        self.assertIsNone(verified_protocol(changed_url, self.index))

    def test_conflict_even_if_other_source_labels_effort_differently(self):
        merged, info = self.merge(self.row('alpha', 'Model One (max)', 40), self.row('beta', 'Model One', 62),
                                  self.row('alpha', 'Model Two', 52), self.row('beta', 'Model Three', 64))
        self.assertNotIn('Model One', merged.columns)
        self.assertEqual([r['status'] for r in info['evidence'][self.name] if r['matrix_model'] == 'Model One'],
                         ['conflict', 'conflict'])
        self.assertEqual(info['verified_merges'][0]['models'], 2)

    def test_same_protocol_keeps_high_and_both_sources_in_ledger(self):
        merged, info = self.merge(self.row('alpha', 'Model One', 40), self.row('beta', 'Model One', 62),
                                  self.row('alpha', 'Model Two', 52), self.row('beta', 'Model Three', 64))
        visible, _ = build_score_provenance(merged, {'rows': info['evidence']})
        self.assertEqual(visible.set_index('Benchmark').at[self.name, 'Model One'], '0.62')
        cells = {r['source_id']: r for r in info['evidence'][self.name] if r['matrix_model'] == 'Model One'}
        self.assertEqual(cells['alpha']['status'], 'lower_same_protocol_score')
        self.assertEqual(cells['alpha']['selected_score'], 62)
        self.assertEqual(cells['beta']['status'], 'accepted')
        self.assertEqual(cells['beta']['verification_url'], 'https://beta.example/methodology')
        self.assertEqual(cells['alpha']['locator'], 'table=1;row=2;column=3')

    def test_same_source_priority_prefers_verified_join_not_unknown_settings(self):
        other = 'ExampleBench [Vendor report: sample]'
        group = {n: descriptor(n) for n in (other, self.name)}
        self.assertLess(strategy_order(self.name, group[self.name]), strategy_order(other, group[other]))
        self.assertIn('评分设置对齐', primary_reason(self.name, group))

    def test_production_registry_is_nonempty(self):
        self.assertGreater(len(configured_index()), 1)
