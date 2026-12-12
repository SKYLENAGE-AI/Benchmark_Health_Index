"""Regression tests for the committed snapshot pointer and historical inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import bhi_service, snapshot_publication as publication


class SnapshotPublicationTests(unittest.TestCase):
    def stage(self, root, key, marker):
        stage = root / f'.staging-{key}'
        stage.mkdir()
        for name in publication._REQUIRED:
            data = '{}' if name.endswith('.json') else f'Benchmark,Model,GitHub\n{marker},.42,\n'
            (stage / name).write_text(data)
        return stage

    def test_failure_keeps_previous_pointer_and_archived_input(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = publication.publish(root, self.stage(root, 'first', 'old'), 'run-first')
            broken = self.stage(root, 'broken', 'broken')
            (broken / publication.INPUT).unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete release'):
                publication.publish(root, broken, 'run-broken')
            self.assertEqual(publication.current(root), first)
            second = publication.publish(root, self.stage(root, 'second', 'new'), 'run-second')
            with patch.object(bhi_service, 'SNAPSHOT_ROOT', root):
                self.assertEqual(bhi_service.snapshot_matrix_path(), second / publication.INPUT)
                self.assertEqual(bhi_service.snapshot_matrix_path('run-first'), first / publication.INPUT)
                self.assertEqual(bhi_service._benchmark_model_scores('old', matrix_path=first / publication.INPUT)['models'][0]['score'], .42)
                self.assertEqual(bhi_service._benchmark_model_scores('new')['models'], [])
            self.assertIn('old', (first / publication.INPUT).read_text())

    def test_rolling_page_and_panel_are_published_together(self):
        import json

        with TemporaryDirectory() as temp:
            root = Path(temp)
            original = publication.publish(root, self.stage(root, 'old', 'old'), 'run-old')
            stage = self.stage(root, 'recent', 'recent')
            (stage / 'recent_main.json').write_text('{"snapshot":"run-recent","items":[{"rank":1}]}')
            with self.assertRaisesRegex(ValueError, 'rolling main'):
                publication.publish(root, stage, 'run-recent')
            self.assertEqual(publication.current(root), original)
            (stage / 'recent_score_panel.csv').write_text('Benchmark,Model\nnew,0.5\n')
            path = publication.publish(root, stage, 'run-recent')
            hashes = json.loads((path / 'release_manifest.json').read_text())['sha256']
            self.assertIn('recent_main.json', hashes)
            self.assertIn('recent_score_panel.csv', hashes)
            self.assertEqual(publication.current(root), path)

    def test_snapshot_picker_does_not_compute_historical_comparisons(self):
        items = [{'snapshot_id': 'latest_daily'}, {'snapshot_id': 'april_baseline'}]
        with patch.object(bhi_service, 'discover_snapshots', return_value=items) as discover, \
                patch.object(bhi_service, 'compare_snapshots', side_effect=AssertionError('picker must not compare')):
            payload = bhi_service.get_snapshots_payload(summary_only=True)
        discover.assert_called_once_with(summary_only=True)
        self.assertEqual(payload['snapshots'], items)
        self.assertNotIn('comparisons', payload)

    def test_path_traversal_cannot_select_an_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / publication.POINTER).write_text('{"generation":"../outside"}')
            self.assertIsNone(publication.current(root))
            with patch.object(bhi_service, 'SNAPSHOT_ROOT', root):
                self.assertIsNone(bhi_service._snapshot_dir('../outside'))