"""Coverage gates distinguish missing boards from successful calculation."""
import unittest
import pandas as pd
from .quality_gate import assess


class QualityGateTests(unittest.TestCase):
    def test_missing_code_arena_is_reported_even_with_other_ranked_rows(self):
        inclusion = pd.DataFrame([{'Benchmark': 'other', 'Impact_Evaluated_Count': 1, 'Included_In_Final': True}])
        ledger = {'cells': [dict(row='other', model_column='model', observed=True)]}
        result = assess(inclusion, ledger)
        self.assertFalse(result['complete'])
        self.assertEqual(result['core_benchmarks'][0]['status'], 'missing')

    def test_missing_score_provenance_blocks_unsafe_release(self):
        inclusion = pd.DataFrame([{'Benchmark': 'other', 'Impact_Evaluated_Count': 3, 'Included_In_Final': True}])
        with self.assertRaisesRegex(ValueError, 'without complete observed cell coverage'):
            assess(inclusion, {'cells': []})