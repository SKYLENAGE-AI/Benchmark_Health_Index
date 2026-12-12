"""Regression tests for grouped ranking display and official score assembly."""
import unittest

import pandas as pd

from . import benchmark_groups, benchmark_links, bhi_service, live_boards, official_benchmark_boards, official_programbench, official_bfcl, official_arc_prize


class GroupTests(unittest.TestCase):
    def test_frontiercode_twenty_official_and_aa_share_display_not_raw_scores(self):
        from . import benchmark_groups as groups

        official, aa = 'FrontierCode (Diamond)', 'FrontierCode-AA 2.0'
        self.assertEqual(groups.family_key(official), groups.family_key(aa))
        self.assertEqual(groups.family_key(aa), groups.family_key('FrontierCode 2.0 [Vendor report: sample]'))
        self.assertNotEqual(groups.family_key(aa), groups.family_key('FrontierCode 1.1'))
        self.assertNotEqual(groups.family_key(aa), groups.family_key('FrontierCode (Diamond) [Vendor report: sample]'))
        self.assertNotEqual(groups.descriptor(official)['metric'], groups.descriptor(aa)['metric'])
        self.assertLess(groups.strategy_order(official), groups.strategy_order(aa))
        self.assertNotEqual(groups.archived_scoring_family(official), groups.archived_scoring_family(aa))

    def test_aa_same_tasks_mapping_does_not_strip_aa_globally(self):
        from . import benchmark_groups as groups

        for aa, base in [('Terminal-Bench-AA 4.1', 'Terminal-Bench 4.1'),
                         ('AutomationBench-AA', 'AutomationBench'), ('SWE-Atlas-QnA-AA', 'SWE-Atlas-QnA')]:
            self.assertEqual(groups.family_key(aa), groups.family_key(base))
            self.assertNotEqual(groups.descriptor(aa)['metric'], groups.descriptor(base)['metric'])
        self.assertNotEqual(groups.family_key('Harvey-LAB-AA v1.1'), groups.family_key("Harvey's Legal Agent Benchmark"))
        self.assertNotEqual(groups.family_key('SWE-Atlas-QnA-AA'), groups.family_key('SWE-Atlas Test Writing'))
        self.assertEqual(groups.family_label('AA-LCR'), 'AA-LCR')

    def test_project_links_prefer_benchmark_and_not_vendor_reports(self):
        cases = {
            'ProgramBench (Resolved; mini-SWE-agent)': 'https://programbench.com/',
            'TOMATO': 'https://github.com/yale-nlp/TOMATO',
            'NOVA-63': 'https://aclanthology.org/2025.emnlp-main.364/',
            'Creative Writing v3(no limited)': 'https://eqbench.com/creative_writing.html',
            'ZeroBench-main (with tools) (Pass@5) [Vendor report: shared]': 'https://zerobench.github.io/',
            'Terminal-Bench 2.0 (Terminus-2)': 'https://www.tbench.ai/news/announcement-2-0',
            'FrontierSWE 2': 'https://www.frontierswe.com/blog/v2',
            "Agents' Last Exam v1.1 (Score) [Vendor report: shared]": 'https://agents-last-exam.org/',
            'Harvey-LAB-AA v1.1 [Vendor report: shared]': 'https://artificialanalysis.ai/evaluations/harvey-lab-aa',
            'Terminal-Bench 4.0 [Vendor report: shared]': 'https://www.tbench.ai/benchmarks/terminal-bench-4',
        }
        for name, url in cases.items():
            self.assertEqual(benchmark_links.project_link(name)['url'], url)
        self.assertIsNone(benchmark_links.project_link('NanoGPT [Vendor report: shared]'))
        self.assertIsNone(benchmark_links.project_link('Unknown Bench', board_url='javascript:alert(1)'))

    def test_primary_programbench_is_declared_metric_not_best_bhi(self):
        resolved = 'ProgramBench (Resolved; mini-SWE-agent)'
        almost = 'ProgramBench (Almost; mini-SWE-agent)'
        unknown = 'ProgramBench [Vendor report: shared]'
        table = pd.DataFrame({'Benchmark': [almost, unknown, resolved], 'BHI': [.9, .8, .3]})
        visible, groups, _ = bhi_service._group_rankings(table, table['Benchmark'])
        self.assertEqual(visible['Benchmark'].tolist(), [resolved])
        self.assertEqual(len(groups['programbench']), 3)
        self.assertEqual(groups['programbench'][unknown]['metric'], 'unspecified')

    def test_primary_exposes_actual_source_priority_and_excludes_unranked(self):
        official = 'Terminal-Bench 4.1'
        report = 'Terminal-Bench 4.1 (Cheating adjusted accuracy) [Vendor report: sample]'
        names = [official, report]
        group = benchmark_groups.index(names)[benchmark_groups.family_key(official)]
        visible, _, _ = bhi_service._group_rankings(pd.DataFrame({'Benchmark': names, 'BHI': [0.1, 0.9]}), names)
        self.assertEqual(visible['Benchmark'].tolist(), [official])
        self.assertIn('官方榜单排在模型厂商报告之前', benchmark_groups.primary_reason(official, group))
        self.assertTrue(any('版本号相同' in part for part in benchmark_groups.merge_notes(group)))
        visible, _, _ = bhi_service._group_rankings(pd.DataFrame({'Benchmark': [report], 'BHI': [0.9]}), names)
        self.assertEqual(visible['Benchmark'].tolist(), [report])

    def test_same_display_name_reports_explain_tie_break(self):
        a = 'ExampleBench [Vendor report: a]'
        b = 'ExampleBench [Vendor report: b]'
        group = benchmark_groups.index((a, b))[benchmark_groups.family_key(a)]
        self.assertEqual(min(group, key=lambda name: benchmark_groups.strategy_order(name, group[name])), a)
        self.assertIn('后台行标识的固定字母序', benchmark_groups.primary_reason(a, group))

    def test_internal_evals_are_not_inferred_from_missing_links(self):
        self.assertEqual(benchmark_links.benchmark_visibility('NanoGPT [Vendor report: shared]'), 'internal')
        self.assertEqual(benchmark_links.benchmark_visibility('Internal Design Tasks'), 'internal')
        self.assertIsNone(benchmark_links.benchmark_visibility('Unidentified Benchmark'))
        self.assertEqual(benchmark_links.benchmark_visibility('Harvey-LAB-AA v1.1 [Vendor report: shared]'), 'private')
        self.assertIsNotNone(benchmark_links.project_link('Harvey-LAB-AA v1.1 [Vendor report: shared]'))
        self.assertIsNone(benchmark_links.benchmark_visibility("Harvey's Legal Agent Benchmark"))
        self.assertEqual(benchmark_links.benchmark_visibility('CorpFin v2'), 'private')
        self.assertEqual(benchmark_links.benchmark_visibility('QwenWebBench(no limited)'), 'internal')
        self.assertEqual(benchmark_links.benchmark_visibility('Kimi Code Bench 2.0'), 'internal')
        self.assertIsNone(benchmark_links.benchmark_visibility('QwenClawBench'))

    def test_source_fields_allow_private_intro_and_distinguish_unknown(self):
        source = bhi_service._benchmark_source_fields('Harvey-LAB-AA v1.1')
        self.assertEqual(source['benchmark_visibility'], 'private')
        self.assertEqual(source['benchmark_link']['url'], 'https://artificialanalysis.ai/evaluations/harvey-lab-aa')
        self.assertEqual(bhi_service._benchmark_source_fields('Unlisted bench'),
                         {'benchmark_link': None, 'benchmark_visibility': None})

    def test_eligibility_checks_all_three_components(self):
        """The min_model_count gate applies to disc, sat and impact alike."""
        import numpy as np
        from src.bhi_indicators import eligible_benchmarks

        disc = np.array([[25., 50., np.nan], [25., 50., 75.], [30., 60., 70.]])
        sat = np.array([[25., 50., np.nan], [25., 50., np.nan], [30., 60., 70.]])
        impact = np.array([[True, True, False], [True, False, False], [True, True, True]])
        names = ['Two valid', 'Missing impact', 'Three valid']
        frames = [pd.DataFrame(a) for a in (disc, sat, impact)]
        at_two = eligible_benchmarks(*frames, min_count=2, benchmark_names=names)
        at_three = eligible_benchmarks(*frames, min_count=3, benchmark_names=names)
        self.assertEqual(set(at_two), {'Two valid', 'Three valid'})
        self.assertEqual(list(at_three), ['Three valid'])

    def test_excluded_pool_does_not_show_already_ranked_families(self):
        inclusion = pd.DataFrame({'Benchmark': ['MMLU', 'MMLU (5-shot)', 'GSM8K (EM)', 'GSM8K (8-shot)'],
                                  'Included_In_Final': [True, False, False, False]})
        pending = bhi_service._excluded_groups(inclusion, ['MMLU'])
        self.assertEqual(list(pending), ['gsm8k'])
        self.assertEqual(len(pending['gsm8k']), 2)

    def test_visible_rank_starts_at_one_without_overwriting_strategy_rank(self):
        names = ['ProgramBench (Almost; mini-SWE-agent)', 'Unrelated', 'ProgramBench (Resolved; mini-SWE-agent)']
        table = pd.DataFrame({'Benchmark': names, 'Rank': [1, 2, 4], 'BHI': [.9, .8, .3]})
        visible, _, _ = bhi_service._group_rankings(table, names)
        self.assertEqual(visible['Rank'].tolist(), [1, 2])
        self.assertEqual(visible['strategy_rank'].tolist(), [2, 4])
        self.assertEqual(table['Rank'].tolist(), [1, 2, 4])

    def test_different_versions_and_subsets_do_not_share_groups(self):
        key = lambda name: benchmark_groups.descriptor(name)['id']
        self.assertNotEqual(key('Terminal-Bench 3.0'), key('Terminal-Bench 4.0'))
        self.assertNotEqual(key('SWE-bench Pro (Public) (Single attempt)'), key('SWE-bench Pro'))
        self.assertEqual(key('Humanity’s Last Exam (no tools)'), key("Humanity's Last Exam (with tools)"))

    def test_agents_last_exam_groups_spelling_versions_and_metrics_for_display(self):
        names = ["Agent's Last Exam (Pass rate)", "Agent’s Last Exam (Pass@1)",
                 "Agents' Last Exam", "Agents' Last Exam v1.1", "Agents' Last Exam v1.1 (Score)",
                 "Agents' Last Exam (ALE-CLI)", "Agents' Last Exam (ALL)", "Agents' Last Exam (CLI)"]
        names = [name + ' [Vendor report: shared]' for name in names]
        hle = "Humanity's Last Exam (Pass@1) [Vendor report: shared]"
        table = pd.DataFrame({'Benchmark': [*names, hle], 'BHI': [.9] * 4 + [.2] + [.9] * 4})
        visible, groups, _ = bhi_service._group_rankings(table, table['Benchmark'])
        self.assertEqual(visible['Benchmark'].tolist(), [names[4], hle])
        variants = groups['agents-last-exam']
        self.assertEqual(len(variants), 8)
        self.assertEqual(len({variant['metric'] for variant in variants.values()}), 8)

    def test_future_report_names_group_without_an_allowlist(self):
        names = ['NewBench v7 (8-shot, CoT)', 'NewBench-v7 (EM)',
                 'NewBench v7 (with tools) (Pass@1)', 'NewBench v7 (Expert subset)',
                 'NewBench v8 (Pass@1)', 'NewBench+ (Pass@1)']
        visible, groups, _ = bhi_service._group_rankings(pd.DataFrame({'Benchmark': names}), names)
        self.assertEqual(len(visible), 4)
        self.assertEqual(list(groups['newbench v7']), names[:3])
        self.assertEqual(groups['newbench v7'][names[2]]['title'], 'with tools · Pass@1')

    def test_repeated_official_helm_settings_group_by_scenario_and_release(self):
        def key(scenario, version, settings):
            label = f'HELM Capabilities (helm-{version}; percent (%) | {scenario} - Acc; {settings})'
            return benchmark_groups.descriptor(label)['id']
        self.assertEqual(key('GPQA', 'v1.15.0', 'base'), key('GPQA', 'v1.15.0', 'num_output_tokens=2048'))
        self.assertNotEqual(key('GPQA', 'v1.15.0', 'base'), key('IFEval', 'v1.15.0', 'base'))
        self.assertNotEqual(key('GPQA', 'v1.15.0', 'base'), key('GPQA', 'v1.16.0', 'base'))

    def test_livecodebench_version_spelling_does_not_merge_releases(self):
        key = lambda name: benchmark_groups.descriptor(name)['id']
        self.assertEqual(key('LiveCodeBench (v6)'), key('LiveCodeBench-V6'))
        self.assertNotEqual(key('LiveCodeBench (v6)'), key('LiveCodeBench v7'))
        self.assertNotEqual(key('HumanEval+'), key('HumanEval (Pass@1)'))

    def test_programbench_parses_two_rates_and_ignores_cost(self):
        page = '<table><tr><th>Model</th><th>Agent</th><th>Resolved help</th><th>Almost help</th><th>Cost</th></tr>' \
               '<tr><td>A</td><td>mini-SWE-agent</td><td>1.5%</td><td>31%</td><td>$8</td></tr></table>'
        scores = official_programbench.parse_programbench(page)
        self.assertEqual([scores[key][0]['score'] for key in ('resolved', 'almost')], [1.5, 31.])

    def test_cross_version_proxy_rows_are_never_published(self):
        names = ['Terminal-Bench 4.1', 'Terminal-Bench-V3', 'Terminal-Bench-Hard',
                 'Terminal-Bench 3.0 [Vendor report: shared]', 'Terminal-Bench (hard subset) [Vendor report: shared]']
        frame = pd.DataFrame({'Benchmark': names, 'Real Model': ['55', '47', '40', '.33', '.31'],
                              'Unmeasured Model': ['99', '80', '72', '', ''], 'GitHub': ''})
        aligned = {'harbor_tb_4_1': {'matrix_row': 'Terminal-Bench 4.1', 'scores': {'Real Model': 56.0}},
                   'unapproved_source': {'matrix_row': 'Terminal-Bench-V3', 'scores': {'Real Model': 44.0}}}
        out, summary = live_boards.merge_into_matrix(frame, {'alignments': aligned})
        self.assertEqual(out['Benchmark'].tolist(), [names[0], *names[3:]])
        self.assertEqual(out.loc[0, 'Unmeasured Model'], '')
        self.assertEqual(set(summary['rows']), {names[0]})
        self.assertEqual(out.iloc[1]['Real Model'], '.33')
        self.assertTrue(live_boards.RETIRED_PROXY_ROWS.isdisjoint(live_boards.PROMOTION_TARGETS))

    def test_native_scale_and_system_entries(self):
        frame = pd.DataFrame([{'Benchmark': 'Vendor', 'Model X': 'Vendor X', 'GitHub': ''},
                              {'Benchmark': 'Code Arena(no limited)', 'Model X': '12', 'GitHub': ''}])
        boards = [dict(id='board', benchmark='Code Arena(no limited)', status='online', scores=[
            {'model': 'Model X', 'vendor': 'Vendor X', 'score': 1520.25},
            {'model': 'A submitted system', 'score': 87, 'entry_type': 'agent'}])]
        output, rows, _, added = official_benchmark_boards.apply(frame, boards)
        self.assertEqual(output.iloc[1]['Model X'], '1520.25')
        self.assertEqual(rows[0]['valid_models'], 1)
        self.assertEqual(rows[0]['system_entries'], 1)
        self.assertFalse(added)

    def test_bfcl_modes_are_separate(self):
        out = official_bfcl.parse_bfcl('Model,Overall Acc,Organization\nModel X (FC),72%,Vendor\nModel X (Prompt),51%,Vendor\n')
        self.assertEqual([out[key][0]['score'] for key in ('FC', 'Prompt')], [72, 51])

    def test_arc_keeps_standard_and_provider_scores_separate(self):
        page = '<div data-model-key="[&quot;Vendor&quot;,&quot;Model X&quot;,&quot;date&quot;]">' \
               '<table><tr><th>ARC-AGI-3 · Standard</th><th>ARC-AGI-3 · Provider adapter</th></tr>' \
               '<tr><td>10%</td><td>50%</td></tr></table></div>'
        out = official_arc_prize.parse_arc(page)
        self.assertEqual([out[key][0]['score'] for key in ('standard', 'adapter')], [10, 50])
