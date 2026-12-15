import unittest
from datetime import date

import pandas as pd

from .latest_score_panel import build_panel, model_generation, select_score


class LatestScorePanelTests(unittest.TestCase):
    def test_newest_report_can_win_with_lower_score(self):
        rows = [dict(source_id='old', source_url='a', locator='1', score=90),
                dict(source_id='new', source_url='b', locator='1', score=72)]
        d1, d2 = date(2026, 1, 1), date(2026, 2, 1)
        latest, stamp, status = select_score(rows, {('old','a'):d1, ('new','b'):d2})
        self.assertEqual((latest['score'], stamp, status), (72, d2, 'latest_report'))
        self.assertEqual(select_score(rows, {('new','b'):d2})[-1], 'conflicting_score_date_unknown')
        self.assertEqual(select_score(rows, {('new','b'):d2, ('old','a'):d2})[-1], 'conflicting_latest_scores')

    def test_two_observed_generations_keep_all_variants_per_scoring_row(self):
        cols = ['Benchmark', 'GPT-5.6 Sol', 'GPT-6.2 Sol', 'GPT-6.2 Luna', 'GPT-6.3 Astra', 'Unrecognized 2', 'GitHub']
        input_frame = pd.DataFrame([['A', '.91', '.73', '.67', '.78', '.50', ''],
                                    ['B', '.55', '', '', '.60', '.40', '']], columns=cols)
        frame, audit = build_panel(input_frame, {}, {})
        self.assertEqual(frame.iloc[0, 1:6].tolist(), ['', '.73', '.67', '.78', '.50'])
        self.assertEqual(frame.iloc[1, 1:6].tolist(), ['.55', '', '', '.60', '.40'])
        self.assertEqual([(r['model'], r['status'], r['selected_generations']) for r in audit],
                         [('GPT-5.6 Sol', 'older_generation', ['6.3', '6.2'])])
        self.assertEqual(input_frame.iloc[0, 1], '.91')

    def test_unrelated_lines_not_superseded_by_similar_numbers(self):
        self.assertIsNone(model_generation('gpt-oss-120b'))
        self.assertIsNone(model_generation('GPT-6.2 Sol (custom harness)'))
        self.assertNotEqual(model_generation('Claude Opus 5.5')[0],model_generation('Claude Sonnet 4.6')[0])
