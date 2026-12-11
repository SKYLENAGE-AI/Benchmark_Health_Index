import json
import unittest

from .benchmark_groups import family_key, source_kind
from .official_china_eval import parse_sky, parse_compass, parse_sky_index, sky_discovery
from .official_independent_orgs import parse_epoch


class IndependentAggregateTests(unittest.TestCase):
    def test_sky_uses_declared_maximum_not_100_and_retains_original(self):
        payload = {'success': True, 'data': {'总体': [
            {'model': 'Good model', 'modelId': 1, 'score': '360', 'maxScore': 450, 'corp': 'Test'},
            {'model': 'Wrong scale', 'modelId': 2, 'score': '21', 'maxScore': 100},
            {'model': 'Not a number', 'modelId': 3, 'score': 'NaN', 'maxScore': 450},
            {'model': 'Tool mode (w.Tool)', 'modelId': 4, 'score': '300', 'maxScore': 450},
        ]}}
        result = parse_sky('Gaokao2026', json.dumps(payload))
        self.assertEqual(result['scores'][0]['score'], 80)
        self.assertEqual(result['scores'][0]['published_value'], '360')
        self.assertEqual(len(result['scores']), 1)
        self.assertIn('maxScore=450', result['scores'][0]['locator'])

    def test_sky_index_reads_completed_atomic_scores_not_composites(self):
        spec = dict(scopeCode='SPEC2REPO', directionCode='CODING', benchmarkSet='Spec2Repo',
                    scopeCategory='BENCHMARK', evalStatus='已完成', score=26, totalCaseCount=50,
                    validCaseCount=50, passCaseCount=13, harness='')
        work = dict(spec, scopeCode='WORK_EVAL_HARD', directionCode='AGENTIC', scopeCategory='HARD',
                    benchmarkSet='WorkEval', totalCaseCount=58, score=32, harness='Codex')
        doc = {'success': True, 'data': {'models': [{'modelName': 'Model A', 'composite': {'score': 99},
               'records': [spec, dict(spec, evalStatus='部分完成'), dict(spec, passCaseCount=20),
                           dict(spec, scopeCode='WEIGHTED'), dict(spec, validCaseCount=49), work,
                           dict(work, harness='Qoder', score=18)]}]}}
        rows = {r['id']: r for r in parse_sky_index(json.dumps(doc))}
        valid = rows['skyeval_index_spec2repo']
        self.assertEqual([r['score'] for r in valid['scores']], [26])
        self.assertIn('/records/0/score', valid['scores'][0]['locator'])
        self.assertEqual(valid['benchmark_metadata']['task_count']['value'], 50)
        self.assertEqual(rows['skyeval_index_work_eval_hard_codex']['scores'][0]['score'], 32)
        self.assertEqual(rows['skyeval_index_work_eval_hard_qoder']['scores'][0]['score'], 18)
        self.assertEqual(rows['skyeval_index_work_eval_hard_dsh']['status'], 'no_scores')
        discovered = sky_discovery({'NewBoard': {'id': 42}}, {'benchmarks': [{'name': 'HalluBench'}, {'name': 'Spec2Repo'}]}, list(rows.values()))
        self.assertEqual([x['id'] for x in discovered], ['skyeval_catalog_42', 'skyeval_component_hallubench', 'skyeval_catalog'])
        self.assertTrue(all(row['status'] == 'metadata_only' and not row['scores'] for row in discovered))

    def test_compass_ignores_composite_and_base_mode(self):
        doc = {'OverallTable': [{'chat_or_base': 'Chat', 'model': 'Model A', 'org': 'V', 'GPQA-Diamond': 45, 'Average': 80},
                               {'chat_or_base': 'Base', 'model': 'Model B', 'GPQA-Diamond': 55}]}
        data = parse_compass(json.dumps(doc))
        scores = [r for board in data for r in board['scores']]
        self.assertEqual([(r['model'], r['score']) for r in scores], [('Model A', 45)])
        self.assertIn('重复 4 次', scores[0]['protocol'])
        self.assertEqual(family_key(next(b['benchmark'] for b in data if b['scores'])), family_key('GPQA Diamond'))

    def test_epoch_preserves_version_and_rejects_manual_or_nonbase_configs(self):
        raw = ('task,task version,Status,mean_score,Model,id_runs,Unique display name,Manual evaluation\n'
               'FrontierMath-Tier-4-v2-Private,2.0.0,Success,0.5,Model A,first,Model A (high),\n'
               'FrontierMath-Tier-4-v2-Private,2.1.0,Success,0.6,Model B,second,Model B,\n'
               'FrontierMath-Tier-4-v2-Private,2.1.0,Success,0.7,Model C,third,Model C,yes\n'
               'FrontierMath-Tier-4-v2-Private,2.1.0,Success,0.8,Model D,fourth,Model D (Q4_1 GGUF),\n')
        boards = [b for b in parse_epoch(raw) if b['scores']]
        self.assertEqual([b['release'] for b in boards], ['2.0.0', '2.1.0'])
        self.assertEqual([b['scores'][0]['score'] for b in boards], [50, 60])
        self.assertEqual(boards[0]['scores'][0]['effort'], 'high')
        self.assertEqual(boards[0]['scores'][0]['model'], 'Model A')
        self.assertEqual(source_kind(boards[0]['benchmark']), 'third_party')
