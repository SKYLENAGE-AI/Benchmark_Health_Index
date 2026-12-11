"""Read-only API contract, without starting the scheduler or crawling."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from . import bhi_service, scheduler, scraper
from .server import app


class ReadOnlyApiTest(unittest.TestCase):
    def setUp(self):
        # Not a context manager: the test must not run application startup.
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_only_get_routes_are_registered(self):
        paths = app.openapi()['paths']
        self.assertIn('/api/overview', paths)
        self.assertIn('/api/recent-main', paths)
        self.assertFalse(any(path.startswith('/api/scraper/') for path in paths))
        for route in app.routes:
            if route.path.startswith('/api/'):
                self.assertEqual(route.methods, {'GET'}, route.path)

    def test_removed_actions_are_not_get_routes(self):
        for path in ('/api/scraper/trigger', '/api/upload/csv',
                     '/api/sandbox/calculate', '/api/calculate/custom'):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)
                self.assertEqual(self.client.post(path).status_code, 405)

    def test_non_get_methods_are_rejected_before_routing(self):
        for method in ('POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS'):
            with self.subTest(method=method):
                response = self.client.request(method, '/api/overview')
                self.assertEqual(response.status_code, 405)
                self.assertEqual(response.headers['allow'], 'GET')

    def test_snapshot_query_does_not_create_missing_snapshot_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Path(directory) / 'not-created'
            with patch.object(bhi_service, 'SNAPSHOT_ROOT', snapshots):
                self.assertEqual(self.client.get('/api/snapshots?summary_only=true').status_code, 200)
            self.assertFalse(snapshots.exists())

    def test_public_snapshot_and_experiment_data_omit_server_directories(self):
        for query in ('', '?summary_only=true'):
            with self.subTest(query=query):
                response = self.client.get('/api/snapshots' + query)
                self.assertEqual(response.status_code, 200)
                payload = response.json()
                self.assertTrue(payload['snapshots'])
                self.assertTrue(payload['active_snapshot'])
                for snapshot in payload['snapshots']:
                    self.assertNotIn('dir', snapshot)
                    self.assertIn('snapshot_id', snapshot)
        response = self.client.get('/api/experiments')
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertNotIn('paths', payload)
        self.assertIn('indicator_correlation', payload)

    def test_crawler_routes_are_not_public(self):
        with patch.object(scheduler, 'get_schedule') as get_schedule, \
             patch.object(scraper, 'fetch_job') as fetch_job, \
             patch.object(scraper, 'source_status') as source_status:
            for path in ('status', 'jobs/example', 'schedule', 'metadata-queue'):
                with self.subTest(path=path):
                    self.assertEqual(self.client.get('/api/scraper/' + path).status_code, 404)
            get_schedule.assert_not_called()
            fetch_job.assert_not_called()
            source_status.assert_not_called()

    def test_api_docs_are_not_public_but_methodology_is(self):
        for path in ('/docs', '/redoc', '/openapi.json', '/docs/oauth2-redirect'):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)
        response = self.client.get('/docs/METHODOLOGY.md')
        self.assertEqual(response.status_code, 200)
        self.assertIn('BHI', response.text)

    def test_raw_crawler_artifacts_are_not_downloadable(self):
        for name in ('run_metadata.json', 'vendor_report_evidence.json', 'score_provenance.json',
                     'release_manifest.json'):
            with self.subTest(name=name):
                response = self.client.get('/api/download/csv', params={'file': name})
                self.assertEqual(response.status_code, 400)

    def test_daily_scheduler_still_registers_the_internal_job(self):
        self.addCleanup(scheduler.shutdown_scheduler)
        with patch.object(scraper, 'init_db'), patch.object(scraper, 'get_state', return_value={}), \
             patch.object(scheduler, 'run_scheduled_scrape', autospec=True) as run_scrape, \
             patch.dict('os.environ', {'BHI_DISABLE_SCHEDULER': '0'}):
            with TestClient(app):
                job = scheduler.get_scheduler().get_job(scheduler.JOB_ID)
                self.assertIsNotNone(job)
                self.assertIs(job.func, run_scrape)
                self.assertEqual(job.next_run_time.hour, 2)
                self.assertEqual(job.next_run_time.minute, 0)
                run_scrape.assert_not_called()
