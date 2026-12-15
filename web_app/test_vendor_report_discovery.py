"""Regression tests for rolling official model discovery (no network)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import vendor_report_discovery as discovery, vendor_reports


class DiscoveryTests(unittest.TestCase):
    def test_new_family_version_sorted_numerically(self):
        xml = '''<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://www.anthropic.com/claude-sonnet-5-9</loc></url>
          <url><loc>https://www.anthropic.com/claude-sonnet-5-10</loc></url>
          <url><loc>https://www.anthropic.com.evil.example/claude-sonnet-99-1</loc></url>
          <url><loc>https://www.anthropic.com/news/claude-sonnet-5-10</loc></url>
          <url><loc>https://www.anthropic.com/claude-haiku-5-11</loc></url>
        </urlset>'''
        items = discovery._from_index(xml, 'anthropic', 'Anthropic')
        self.assertEqual([r['primary_model'] for r in items], ['claude-haiku-5-11', 'claude-sonnet-5-10'])
        self.assertEqual(items[1]['url'], 'https://www.anthropic.com/claude-sonnet-5-10')

    def test_hf_only_official_models_and_not_precision_variants(self):
        items = discovery._from_hf(json.dumps([{'id': name} for name in (
            'ThirdParty/Qwen9-200B', 'Qwen/Qwen9-200B-NVFP4', 'Qwen/Qwen9-200B',
            'Qwen/Qwen9-200B-Assistant', 'Qwen/Qwen9-200B-MXFP8', 'Qwen/Qwen9-Fast',
        )]), 'Qwen')
        self.assertEqual([r['primary_model'] for r in items], ['Qwen9-200B', 'Qwen9-Fast'])
        fixed = ({'url': items[0]['url'].replace('/raw/', '/resolve/')},)
        self.assertEqual(discovery.new_sources(items, fixed), items[1:])

    def test_dynamic_parse_keeps_rates_not_unknown_bare_or_cost(self):
        document = '''<table><tr><th>Benchmark</th><th>Notes</th><th>Gemini 9 Pro</th><th>GPT-9 Astra</th></tr>
          <tr><td>GPQA Diamond</td><td>No tools</td><td>72.8</td><td>61.2%</td></tr>
          <tr><td>GPQA Diamond</td><td>With tools</td><td>82%</td><td>71.2%</td></tr>
          <tr><td>New Metric</td><td></td><td>24</td><td>79%</td></tr>
          <tr><td>Model cost</td><td></td><td>21%</td><td>12%</td></tr>
          <tr><td>Chart error rate</td><td></td><td>5%</td><td>10%</td></tr></table>'''
        source = {'id': 'dynamic', 'url': 'https://deepmind.google/example/', 'vendor': 'Google', 'dynamic': True}
        records = vendor_reports.parse_report(document, source)
        self.assertEqual(len(records), 5)
        self.assertEqual(len({r['benchmark'] for r in records if r['raw_benchmark'] == 'GPQA Diamond'}), 2)
        self.assertEqual({r['vendor'] for r in records}, {'Google', 'OpenAI'})

    def test_embedded_public_chart_data_requires_explicit_percentage(self):
        spec = {'$schema': 'https://vega.github.io/schema/vega-lite/v6.json',
                'title': {'text': 'AutomationBench 9.0'},
                'encoding': {'y': {'field': 'score', 'format': '.1%'}},
                'data': {'values': [{'model': 'GPT-9 Astra', 'effortLabel': 'High', 'score': 0.654},
                                    {'model': 'GPT-9 Astra', 'effortLabel': 'Low', 'score': 0.542}]}}
        source = {'id': 'dynamic', 'url': 'https://openai.com/index/new', 'vendor': 'OpenAI', 'dynamic': True}
        def parse():
            return vendor_reports.parse_report(f'<script>self.__next_f.push({json.dumps([1, json.dumps(spec)])})</script>', source)
        records = parse()
        self.assertEqual([(r['model'], r['condition'], r['score'], r['raw_score']) for r in records],
                         [('GPT-9 Astra', 'effort: High', 65.4, '0.654'), ('GPT-9 Astra', 'effort: Low', 54.2, '0.542')])
        self.assertTrue(all(r['locator'].startswith('table=vega-') for r in records))
        spec['encoding']['y'].pop('format')
        self.assertEqual(parse(), [])
        spec['encoding']['y']['format'] = '.1%'
        spec['title']['text'] = 'AutomationBench (Internal)'
        self.assertEqual(parse(), [])

    def test_identical_checkpoint_mirrors_do_not_duplicate_matrix_rows(self):
        fixed = {'id': 'fixed', 'url': 'https://deepmind.google/a', 'vendor': 'Google',
                 'models': {'gemini 9 pro': {'name': 'Gemini 9 Pro', 'vendor': 'Google'}}}
        dynamic = {'id': 'new', 'url': 'https://deepmind.google/b', 'vendor': 'Google', 'dynamic': True}
        html = '<table><tr><th>Benchmark</th><th>Gemini 9 Pro</th></tr><tr><td>GPQA</td><td>45%</td></tr></table>'
        with patch.object(vendor_reports, '_fetch_text', return_value=html):
            observations, status = vendor_reports.collect_reports((fixed, dynamic))
        self.assertEqual([r['source_id'] for r in observations], ['fixed'])
        self.assertEqual((status[1]['status'], status[1]['stats']['duplicate_of']), ('duplicate', 'fixed'))

    def test_discovery_outage_keeps_last_good_archived_observations(self):
        source = {'id': 'test-report', 'url': 'https://deepmind.google/example/', 'vendor': 'Google',
                  'dynamic': True, 'primary_model': 'gemini-9-pro'}
        html = '<table><tr><th>Benchmark</th><th>Gemini 9 Pro</th></tr><tr><td>GPQA</td><td>45%</td></tr></table>'
        with tempfile.TemporaryDirectory() as d, patch('web_app.vendor_report_sources.REPORT_SOURCES', ()):
            cache = Path(d) / 'cache.json'
            with patch.object(discovery, 'discover_reports', return_value=([source], [])), patch.object(vendor_reports, '_fetch_text', return_value=html):
                observations, _ = vendor_reports.collect_reports(cache_path=cache)
            self.assertEqual(observations[0]['score'], 45)
            with patch.object(discovery, 'discover_reports', return_value=([], [])), patch.object(vendor_reports, '_fetch_text') as fetch:
                observations, status = vendor_reports.collect_reports(cache_path=cache)
                fetch.assert_not_called()
            self.assertEqual(observations[0]['source_status'], 'cached')
            self.assertTrue(status[0]['stats']['archived'])