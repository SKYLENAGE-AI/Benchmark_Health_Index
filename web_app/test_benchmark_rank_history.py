from datetime import date, timedelta
import unittest

from .benchmark_groups import family_key
from .benchmark_rank_history import collect_first_ranked, is_recent_ranked, rank_history_key


class FirstRankedHistoryTests(unittest.TestCase):
    def test_new_expires_on_day_seven_and_future_dates_never_count(self):
        entered = date(2026, 12, 1)
        for age in (0, 1, 6):
            self.assertTrue(is_recent_ranked(entered, as_of=entered + timedelta(days=age)))
        for age in (-1, 7, 8, 100):
            self.assertFalse(is_recent_ranked(entered, as_of=entered + timedelta(days=age)))

    def test_snapshot_seed_reentry_and_representative_switch_do_not_restart_badge(self):
        old = date(2026, 6, 30)
        baseline = date(2026, 12, 1)
        first_observed = date(2026, 12, 2)
        returned = date(2026, 12, 12)
        terminal = family_key('Terminal-Bench 4.1')
        variant = family_key('Terminal-Bench 4.1 (Cheating adjusted accuracy) [Vendor report: sample]')
        dates, confirmed = collect_first_ranked([(old, {'historical'})], [
            (baseline, {'seed'}), (first_observed, {terminal, 'historical'}),
            (first_observed + timedelta(days=1), {'seed'}), (returned, {variant, 'historical'}),
        ])
        self.assertEqual(dates, {'historical': old, 'seed': baseline, terminal: first_observed})
        self.assertEqual(confirmed, {terminal})
        self.assertFalse(is_recent_ranked(dates[terminal], as_of=returned))

    def test_shortened_names_and_harness_aliases_share_existing_history(self):
        for original, alias in [('AIME 2026', 'AIME26'), ('HMMT Nov. 2025', 'HMMT Nov 25'),
                                ('Terminal-Bench 2.0', 'Terminal-Bench 2.0-Terminus'),
                                ("Humanity's Last Exam", "Humanity's Last Exam w/ tool")]:
            self.assertEqual(rank_history_key(original), rank_history_key(alias))
        self.assertNotEqual(rank_history_key('AIME 2025'), rank_history_key('AIME 2026'))

    def test_additions_in_second_publication_on_same_day_are_detected(self):
        day = date(2026, 12, 9)
        _, confirmed = collect_first_ranked([], [(day, {'existing'}), (day, {'existing', 'new'})])
        self.assertEqual(confirmed, {'new'})
