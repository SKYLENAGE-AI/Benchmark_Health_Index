"""Tests for immediately surfacing missing metadata, not estimating it."""
import unittest

from .benchmark_facts import get_benchmark_facts
from .benchmark_metadata_queue import build_queue, has_chinese_description


class MetadataQueueTests(unittest.TestCase):
    def test_arc_agi_3_is_translated_in_each_current_setting(self):
        for name in ('ARC-AGI-3 (Standard)', 'ARC-AGI-3 (Provider adapter)'):
            facts = get_benchmark_facts(name)
            self.assertTrue(has_chinese_description(facts))
            self.assertIn('交互游戏', facts['benchmark']['description'])

    def test_new_family_and_new_protocol_are_identified_without_guessing(self):
        new = 'FreshBench [Vendor report: alpha]'
        existing = 'ExampleBench'
        alternate = 'ExampleBench (Pass@1) [Vendor report: alpha]'
        arena = 'LMArena(no limited)'
        def facts(name, family):
            return {'benchmark': {'description': '已核验的介绍' if name in (arena, existing) else ''}, 'task_count': None}
        todo, summary = build_queue([existing, new, alternate, arena, new], [existing, arena],
                                    fact_lookup=facts, project_lookup=lambda n: {'url': 'javascript:alert(1)'},
                                    ranked_names=[existing, new], evidence={'rows': {new: [
                                        {'source_url': 'https://example.com/report', 'publisher': 'Publisher', 'status': 'accepted'},
                                    ]}})
        self.assertEqual([row['new'] for row in todo], ['family', None, 'strategy'])
        self.assertEqual(summary, dict(scanned=4, pending=3, new_families=1, new_strategies=1,
                                       missing_description=2, missing_task_count=3,
                                       missing_category=3, ranked_uncategorized=2))
        self.assertIsNone(todo[0]['project_url'])
        self.assertEqual(todo[0]['report_sources'], [{'url': 'https://example.com/report', 'publisher': 'Publisher'}])
        self.assertEqual(todo[0]['display_name'], 'FreshBench')
        self.assertEqual(todo[1]['missing'], ['task_count', 'category'])

    def test_ranked_unclassified_is_flagged_even_with_complete_metadata(self):
        facts = lambda *_: {'benchmark': {'description': '已核验的介绍'}, 'task_count': {'unit': 'tasks', 'value': 21}}
        rows, summary = build_queue(['Julius DeepFinance', 'Existing Codename', 'New Codename'],
                                    ['Existing Codename'], fact_lookup=facts, project_lookup=lambda _: None,
                                    evidence={}, ranked_names=['Julius DeepFinance', 'Existing Codename'])
        self.assertEqual([(r['benchmark'], r['missing']) for r in rows],
                         [('Existing Codename', ['category']), ('New Codename', ['category'])])
        self.assertEqual(summary['missing_category'], 2)
        self.assertEqual(summary['ranked_uncategorized'], 1)

    def test_a_new_report_suffix_is_not_a_new_protocol(self):
        old = 'ExampleBench (Pass@1) [Vendor report: old]'
        new = 'ExampleBench (Pass@1) [Vendor report: new]'
        todo, summary = build_queue([new], [old], fact_lookup=lambda *_: {},
                                    project_lookup=lambda _: None, evidence={})
        self.assertIsNone(todo[0]['new'])
        self.assertEqual(summary['new_strategies'], 0)

    def test_no_previous_generation_does_not_invent_new_status(self):
        todo, summary = build_queue(['New'], None, fact_lookup=lambda *_: {},
                                    project_lookup=lambda _: None, evidence={})
        self.assertIsNone(todo[0]['new'])
        self.assertEqual(summary['new_families'], 0)
