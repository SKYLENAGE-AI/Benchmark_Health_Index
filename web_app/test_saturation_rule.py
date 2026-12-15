import unittest

import numpy as np
import pandas as pd

from src.bhi_indicators import dynamic_saturation
from .scraper import _score_evidence_release_dates


class DynamicSaturationRuleTests(unittest.TestCase):
    def test_negative_only_falls_back_in_new_scope(self):
        scores = pd.DataFrame([[80., 60.], [60., 80.], [70., 70.], [80., np.nan]])
        dates = pd.Series(pd.to_datetime(['2026-01-01', '2026-01-31']))
        static = np.array([.5, .5, .5, .5])
        np.testing.assert_allclose(dynamic_saturation(scores, dates, static), [.5, .1, .3, .5])
        # Use a distinct static number to show negative-slope fallback.
        static[0] = .4
        np.testing.assert_allclose(dynamic_saturation(scores, dates, static, negative_slope_static=True), [.4, .1, .3, .5])

    def test_only_agreeing_report_dates_are_used(self):
        entry = dict(status='accepted', source_url='https://example.org/report', locator='table=1')
        evidence = {'rows': {'r': [dict(entry, matrix_model='A', release_date='2026-01-01'),
                                   dict(entry, matrix_model='A', release_date='2026-01-02'),
                                   dict(entry, matrix_model='B', release_date='2026-01-02'),
                                   dict(entry, matrix_model='C', observed_at='2026-01-02'),
                                   dict(entry, matrix_model='D', release_date='2026-02-31')]}}
        self.assertEqual(_score_evidence_release_dates(evidence), {'B': '2026-01-02'})
