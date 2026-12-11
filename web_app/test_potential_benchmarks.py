import unittest
from unittest.mock import patch

from .potential_benchmarks import rank_candidates


class PotentialLeaderboardTests(unittest.TestCase):
    def test_requires_no_report_not_just_zero_impact(self):
        rows = [dict(benchmark=n, s_disc=.6, s_sat=.8, s_imp=s) for n, s in
                [('Unreported', 0), ('Reported', 0), ('Unknown', 0), ('Positive', .1)]]
        coverage = {'unreported': {'vendor_reports': 0, 'independent_boards': 4},
                    'reported': {'vendor_reports': 1, 'independent_boards': 5},
                    'positive': {'vendor_reports': 0, 'independent_boards': 4}}
        dates = {name: {'date': '2026-06-10'} for name in coverage}
        with patch('web_app.potential_benchmarks.release_dates', return_value=dates):
            result = rank_candidates(rows, coverage, {'s_disc': .3, 's_sat': .3}, generation='test', snapshot_date='2026-12-10')
        self.assertEqual(result['weights'], {'s_disc': .5, 's_sat': .5})
        self.assertEqual([(r['benchmark'], r['potential'], r['models']) for r in result['items']],
                         [('Unreported', .7, 4)])
        self.assertEqual(rows[0]['s_disc'], .6)

    def test_six_calendar_months_excludes_old_unknown_and_future(self):
        names = ['Boundary', 'Old', 'Unknown', 'Future']
        items = [dict(benchmark=n, s_disc=.6, s_sat=.8, s_imp=0, benchmark_date='2026-12-01') for n in names]
        coverage = {n.lower(): {'vendor_reports': 0, 'independent_boards': 5} for n in names}
        dates = {'boundary': {'date': '2026-06-10'}, 'old': {'date': '2026-06-09'}, 'future': {'date': '2026-12-11'}}
        with patch('web_app.potential_benchmarks.release_dates', return_value=dates):
            result = rank_candidates(items, coverage, {'s_disc': .3, 's_sat': .3}, generation='test', snapshot_date='2026-12-10')
        self.assertEqual([x['benchmark'] for x in result['items']], ['Boundary'])
        self.assertEqual(result['window_start'], '2026-06-10')
