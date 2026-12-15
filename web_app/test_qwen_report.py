"""Official Qwen article identity and explicit score unit regressions."""
import json
import unittest

import pandas as pd

from .score_provenance import build_score_provenance
from .vendor_report_discovery import _from_qwen_blog, new_sources
from .vendor_report_sources import REPORT_SOURCES
from .vendor_reports import merge_into_matrix, parse_report


class QwenReportTests(unittest.TestCase):
    def setUp(self):
        self.source = next(s for s in REPORT_SOURCES if s['id'] == 'qwen_blog_qwen4_max')

    def article(self, content, path='qwen4-max'):
        return json.dumps({'success': True, 'data': {'path': path, 'language': 'en-US',
                          'type': 'qwen_ai', 'content': content}})

    def test_work360_only_explicit_overall_scores_not_costs_or_images(self):
        body = ('<p>We developed the Work360 benchmark to evaluate performance. In the latest evaluation, '
                '<b>Qwen4-Max</b> scored 52.69, up from 47.74 for Qwen3.8-Max, marking an improvement. '
                'Average cost fell from $4.43 to $1.67.</p><img src="example.png">')
        obs = parse_report(self.article(body), self.source)
        self.assertEqual([(r['model'], r['score']) for r in obs], [('Qwen4-Max', 52.69), ('Qwen3.8-Max', 47.74)])
        self.assertTrue(all(r['source_url'] == self.source['url'] and r['payload_url'] == self.source['fetch_url'] for r in obs))
        with self.assertRaisesRegex(ValueError, 'identity'):
            parse_report(self.article(body, 'something-else'), self.source)

    def test_elo_through_parser_merge_and_observed_gate(self):
        body = '''<table><tr><th>Benchmark</th><th>Qwen4-Max</th></tr>
        <tr><td>CodeArena (Elo)</td><td>1800.5</td></tr>
        <tr><td>Unspecified Index</td><td>94.2</td></tr>
        <tr><td>Video-Index</td><td>76.3%</td></tr>
        <tr><td>Latency</td><td>5%</td></tr>
        <tr><td>AA-Briefcase v1.1 (Elo)</td><td>82%</td></tr></table>'''
        obs = parse_report(self.article(body), self.source)
        self.assertEqual([(r['raw_benchmark'], r['score_unit']) for r in obs], [('CodeArena (Elo)', 'elo'), ('Video-Index', 'percent')])
        self.assertIn('(no limited)', obs[0]['benchmark'])
        frame = pd.DataFrame({'Benchmark': ['Vendor', 'Release Date'], 'Qwen4-Max': ['Alibaba', '2026-11-16'], 'GitHub': ['', '']})
        merged, evidence = merge_into_matrix(frame, obs)
        filtered, ledger = build_score_provenance(merged, {'rows': evidence['evidence']})
        scores = dict(zip(filtered.Benchmark, filtered['Qwen4-Max']))
        self.assertEqual(scores['CodeArena (Elo)(no limited) [Vendor report: shared]'], '1800.5')
        self.assertEqual(scores['Video-Index [Vendor report: shared]'], '0.763')
        self.assertEqual(ledger['diagnostics']['observed_cells'], 2)

    def test_discovered_posts_keep_distinct_query_id(self):
        make = lambda path: {'path': path, 'type': 'qwen_ai', 'language': 'en-US',
                             'extra': {'tags': ['Release'], 'date': '2026-11-16'}}
        articles = [make('qwen4-max'), make('qwen4-35b-a3b'), make('unrelated')]
        sources = _from_qwen_blog(json.dumps({'data': {'articles': articles}}))
        self.assertEqual([s['article_path'] for s in new_sources(sources, (self.source,))], ['qwen4-35b-a3b'])
