"""Verified version, provenance isolation, and representative strategy for Vals."""
import unittest

import pandas as pd

from . import benchmark_family_coverage as coverage, benchmark_groups, bhi_service, official_benchmark_boards
from . import official_vals as vals
from .latest_score_panel import build_panel
from .score_provenance import build_score_provenance
from .test_vendor_reports import frame


def fixture():
    names = [('GPT-6.3 Astra', 'openai_gpt-6.3-astra', '71.74%'),
             ('GPT-6.2 Astra', 'openai_gpt-6.2-astra', '66.91%'),
             ('Inkling', 'thinkingmachines_inkling', '28.31%'),
             ('Inkling Small', 'thinkingmachines_inkling-small', '26.62%')]
    body = ''.join(f'<tr><td>{i}</td><th><a href="/models/{slug}">{name}</a></th><td>{score}</td>'
                   '<td>$99.00</td><td>2m</td><td>10s</td></tr>' for i, (name, slug, score) in enumerate(names, 1))
    return ('<h1>Vals Index</h1><button aria-haspopup="listbox">Version 2.3</button><h2>Vals Index leaderboard</h2>'
            '<table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in vals._HEADERS) + '</tr></thead><tbody>'
            + body + '</tbody></table><h2>Results</h2><table><tr><td>component</td><td>99%</td></tr></table>')


class OfficialValsTests(unittest.TestCase):
    def test_only_versioned_headline_percent_scores_parse(self):
        scores, skipped = vals.parse_vals_index(fixture())
        self.assertEqual((len(scores), skipped), (4, 0))
        self.assertEqual((scores[0]['score'], scores[0]['published_value']), (71.74, '71.74%'))
        self.assertEqual(scores[0]['protocol'], vals.PROTOCOL)
        self.assertIn('Accuracy', scores[0]['locator'])
        for wrong in (fixture().replace('Version 2.3', 'Version 2.2'),
                      fixture().replace('<th>Accuracy</th>', '<th>Cost</th>'),
                      fixture().replace('71.74%', '$71.74').replace('66.91%', '—')):
            with self.assertRaises(ValueError):
                vals.parse_vals_index(wrong)

    def test_conflicting_duplicate_model_id_is_withheld(self):
        scores, skipped = vals.parse_vals_index(fixture().replace(
            '</tbody>', '<tr><td>5</td><th><a href="/models/openai_gpt-6.3-astra">GPT-6.3 Astra</a></th>'
            '<td>88%</td><td>—</td><td>—</td><td>—</td></tr></tbody>'))
        self.assertEqual((len(scores), skipped), (3, 2))
        self.assertNotIn('GPT-6.3 Astra', {s['model'] for s in scores})

    def test_ambiguous_existing_model_identity_is_reported_not_guessed(self):
        scores, _ = vals.parse_vals_index(fixture())
        matrix = frame({'Vendor': {}, 'Release Date': {}}, models=['GPT-6.2 Astra', 'gpt-6.2-astra'])
        cells = []
        _, summary, _, _ = official_benchmark_boards.apply(matrix, [dict(
            id=vals.BOARD_ID, name='Vals AI', benchmark=vals.BENCHMARK, status='online',
            url=vals.PAGE, scores=scores)], evidence_cells=cells)
        self.assertEqual(summary[0]['valid_models'], 3)
        self.assertIn('GPT-6.2 Astra', summary[0]['details'])
        self.assertNotIn('GPT-6.2 Astra', {c['raw_model'] for c in cells})

    def test_board_scores_stay_separate_and_get_primary_strategy(self):
        scores, _ = vals.parse_vals_index(fixture())
        report = vals.BENCHMARK + ' [Vendor report: astra_report]'
        source = frame({'Vendor': {}, 'Release Date': {}, report: {}, 'Vals Index v2.2': {}},
                       models=['gpt-6.3-astra', 'GPT-6.2 Astra', 'Inkling'])
        cells = []
        matrix, _, _, _ = official_benchmark_boards.apply(source, [dict(
            id=vals.BOARD_ID, name='Vals AI', benchmark=vals.BENCHMARK, status='online',
            url=vals.PAGE, scores=scores)], evidence_cells=cells)
        board = matrix.set_index('Benchmark').loc[vals.BENCHMARK]
        self.assertEqual([float(board[m]) for m in ('gpt-6.3-astra', 'GPT-6.2 Astra', 'Inkling', 'Inkling Small')],
                         [0.7174, 0.6691, 0.2831, 0.2662])
        _, ledger = build_score_provenance(matrix, {'official_board_cells': cells})
        self.assertEqual(sum(c['source_kind'] == 'official_board' and c['observed'] for c in ledger['cells']), 4)
        self.assertFalse(coverage.report_cells(ledger))
        panel, _ = build_panel(matrix, {}, {}, official_only_rows={vals.BENCHMARK})
        self.assertEqual(panel.set_index('Benchmark').loc[vals.BENCHMARK, 'GPT-6.2 Astra'], board['GPT-6.2 Astra'])
        self.assertEqual(benchmark_groups.archived_scoring_family(vals.BENCHMARK), benchmark_groups.archived_scoring_family(report))
        self.assertNotEqual(benchmark_groups.archived_scoring_family(vals.BENCHMARK), benchmark_groups.archived_scoring_family('Vals Index v2.2'))
        # Families share report-derived adoption; a vendor row with a better BHI
        # still does not displace the corresponding eligible official row.
        table = pd.DataFrame({'Benchmark': [report, vals.BENCHMARK, 'Vals Index v2.2'],
                              'Rank': [1, 2, 3], 'S_Imp': [.2, .2, .3]})
        rows, _, _ = bhi_service._group_rankings(table, table['Benchmark'], positive_impact=True)
        self.assertEqual(list(rows['Benchmark']), [vals.BENCHMARK, 'Vals Index v2.2'])
