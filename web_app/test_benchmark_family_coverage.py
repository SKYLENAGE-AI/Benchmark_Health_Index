"""Family adoption joins model identities but never combines original scores."""
import math
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from .benchmark_family_coverage import apply_impact, compute_family_coverage, coverage_for_master, report_cells


class FamilyCoverageTests(unittest.TestCase):
    def setUp(self):
        missing = np.nan
        self.scores = np.array([[9, 3, missing, missing, missing],
                                [missing, 1, 5, missing, missing],
                                [missing, missing, missing, missing, 0],
                                [100, 100, missing, 0, missing],
                                [missing, missing, 20, 60, missing]])
        self.names = ['target', 'target', 'target', 'outside-a', 'outside-b']

    def compute(self, scores):
        return compute_family_coverage(scores, ~np.isnan(scores), self.names, min_count=2)['target']

    def test_union_deduplicates_and_includes_subthreshold_observation(self):
        result = self.compute(self.scores)
        self.assertEqual(result['distinct_models'], 4)
        self.assertEqual(result['score_records'], 5)
        self.assertEqual(result['deduplicated_records'], 1)
        self.assertEqual(result['strategy_count'], 3)
        self.assertEqual(result['excluded_calibration_rows'], 2)
        self.assertEqual(result['calibration_rows'], 2)
        self.assertEqual(result['models_without_external_comparisons'], 1)
        # A and B tie for first on the external 3-model row. D wins a single
        # external comparison out of three and is not part of the family's union.
        numerator = 1.5 * (math.log(2) / math.log(3)) ** .25
        denominator = numerator + 1 / 3
        self.assertAlmostEqual(result['numerator'], numerator)
        self.assertAlmostEqual(result['denominator'], denominator)
        self.assertAlmostEqual(result['weighted_coverage'], numerator / denominator)
        self.assertAlmostEqual(result['impact'], math.sqrt(numerator / denominator))

    def test_changing_target_scores_does_not_change_its_adoption_or_weights(self):
        altered = self.scores.copy()
        altered[0, :2] = [0, 100]
        altered[1, 1:3] = [100, 0]
        self.assertEqual(self.compute(altered), self.compute(self.scores))

    def test_disjoint_model_samples_can_be_joined(self):
        missing = np.nan
        scores = np.array([[10, 20, missing, missing], [missing, missing, 7, 3], [12, 25, 33, 90]])
        result = compute_family_coverage(scores, ~np.isnan(scores), ['target', 'target', 'other'], min_count=2)['target']
        self.assertEqual(result['distinct_models'], 4)
        self.assertEqual(result['deduplicated_records'], 0)
        self.assertEqual(result['weighted_coverage'], 1.0)

    def test_formal_impact_transform_shares_family_scores_not_model_counts(self):
        scores = pd.DataFrame(self.scores)
        names = ['Terminal-Bench 4.1', 'Terminal-Bench 4.1 (Cheating adjusted accuracy)',
                 'Terminal-Bench 4.1 (Pass@1)', 'Outside A', 'Outside B']
        master = SimpleNamespace(sat_scores=scores, availability=scores.notna(), benchmark_names=names)
        impacts = pd.DataFrame({'N_Models_With_Score': [2, 2, 3, 2], 'S_Imp': [0.1, 0.2, 0.3, 0.4]})
        official = apply_impact(master, impacts, [0, 1, 3, 4], 2)
        expected = self.compute(self.scores)
        np.testing.assert_allclose(official['S_Imp'][:2], expected['impact'])
        np.testing.assert_allclose(official['S_Imp_Raw'][:2], expected['weighted_coverage'])
        self.assertEqual(official['N_Models_With_Score'].tolist(), [2, 2, 3, 2])

    def test_report_scope_filters_adoption_and_calibration_without_changing_other_scores(self):
        columns = ['A', 'B', 'C', 'D']
        names = ['Target', 'Outside', 'Independent']
        scores = pd.DataFrame([[20, 30, 40, 50], [10, 70, 80, 90], [90, 0, 0, 0]], columns=columns)
        master = SimpleNamespace(sat_scores=scores, availability=scores.notna(), benchmark_names=names, model_columns=columns)
        verified = {'observed': True, 'source_kind': 'vendor_report', 'source_id': 'card',
                    'source_url': 'https://example.com', 'locator': 'r1', 'value_written': '0'}
        entries = [dict(verified, row=row, model_column=model) for row, model in
                   [('Target', 'A'), ('Outside', 'A'), ('Outside', 'B'), ('Outside', 'C')]]
        entries += [dict(verified, row='Target', model_column='C', source_kind='official_board'),
                    dict(verified, row='Outside', model_column='D', observed=False)]
        cells = report_cells({'cells': entries})
        result = coverage_for_master(master, 3, report_only_cells=cells)
        self.assertEqual(result['target']['distinct_models'], 1)
        self.assertEqual(result['target']['calibration_rows'], 1)
        self.assertEqual(result['target']['report_models'], 3)
        self.assertEqual(result['target']['denominator'], 1.5)
        self.assertEqual(result['independent']['impact'], 0)
        self.assertEqual(scores.iloc[0, 2], 40)

    def test_no_external_pool_does_not_treat_missing_as_zero_coverage(self):
        scores = np.array([[0, 2], [3, 1]])
        result = compute_family_coverage(scores, ~np.isnan(scores), ['target', 'target'], min_count=2)['target']
        self.assertEqual(result['distinct_models'], 2)
        self.assertIsNone(result['weighted_coverage'])
        self.assertIsNone(result['impact'])
