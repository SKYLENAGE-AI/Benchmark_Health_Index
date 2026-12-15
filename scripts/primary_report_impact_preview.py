"""Preview first-party primary-model adoption on a pinned published release.

Run with PYTHONPATH=. from the repository root. Never updates the live pointer.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.bhi_indicators import aggregation
from src.preprocessor import MasterDataPreprocessor
from web_app import benchmark_family_coverage as coverage, benchmark_groups, bhi_service

# Explicit published subjects; older/same-vendor comparison columns are not
# automatically included. Deliberately omit ambiguous configurations.
PRIMARY_MODELS = {
    'anthropic_claude_fable_5_2': ['Claude Fable 5.2'],
    'anthropic_claude_haiku_5_5': ['Claude Haiku 5.5'],
    'anthropic_claude_opus_5_5': ['Claude Opus 5.5'],
    'deepseek_v4_model_card': ['DeepSeek-V4-Flash', 'DeepSeek-V4-Pro', 'DeepSeek-V4-Flash-Base', 'DeepSeek-V4-Pro-Base'],
    'google_gemini_3_1_pro_card': ['Gemini 3.1 Pro'],
    'google_gemini_4_carbon_card': ['Gemini 4 Carbon'],
    'google_gemma_4_card': ['Gemma-4-12B-it', 'Gemma-4-26B-A4B-it', 'Gemma-4-31B-it', 'Gemma-4-E2B-it', 'Gemma-4-E4B-it'],
    'latest_anthropic_claude-sonnet-5-5': ['Claude Sonnet 5.5'],
    'latest_gemini_gemini-4-argon': ['Gemini 4 Argon'],
    'latest_gemini_gemini-4-hydrogen': ['Gemini 4 Hydrogen'],
    'latest_gemini_gemini-4-neon': ['Gemini 4 Neon'],
    'latest_hf_deepseek-ai_deepseek-v4-flash-0731': ['DeepSeek-V4-Flash-0731'],
    'latest_hf_deepseek-ai_deepseek-v4-pro-0813': ['DeepSeek-V4-Pro-0813'],
    'latest_hf_deepseek-ai_deepseek-v4.1-flash': ['DS-V4.1-Flash', 'DeepSeek-V4.1-Flash-Base'],
    'latest_hf_deepseek-ai_deepseek-v4.1-flash-1017': ['DS-V4.1-Flash-1017'],
    'latest_hf_deepseek-ai_deepseek-v4.1-flash-1214': ['DeepSeek-V4.1-Flash-1214', 'deepseek-v4.1-flash-1214'],
    'latest_hf_minimaxai_minimax-m3.1-flash': ['MiniMax M3.1 Flash'],
    'latest_hf_moonshotai_kimi-k2.7-code': ['Kimi K2.7 Code'],
    'latest_hf_moonshotai_kimi-k3.1-pro': ['Kimi-K3.1-Pro'],
    'latest_hf_qwen_qwen3.8-flash-next': ['Qwen3.8-Flash-Next'],
    'latest_hf_zai-org_glm-5.1': ['GLM-5.1'],
    'latest_openai_gpt-6-astra': ['GPT-6 Astra'],
    'latest_openai_introducing-gpt-6-1-sol': ['GPT-6.1 Sol'],
    'latest_openai_introducing-gpt-6-2-astra-sol': ['GPT-6.2 Astra', 'GPT-6.2 Sol'],
    'latest_openai_introducing-gpt-6-3-astra': ['GPT-6.3 Astra', 'gpt-6.3-astra'],
    'latest_openai_introducing-gpt-6-sol-and-luna': ['GPT-6 Sol', 'GPT-6 Luna'],
    'meta_llama_4_base_card': ['Llama-4-Maverick-17B-128E-Base', 'Llama-4-Scout-17B-Base'],
    'meta_llama_4_instruct_card': ['Llama-4-Maverick-17B-128E', 'Llama-4-Scout-17B'],
    'microsoft_phi_4_mini_card': ['Phi-4-mini-instruct'],
    'minimax_m2_5_model_card': ['MiniMax-M2.5'],
    'mistral_small_3_1_model_card': ['Mistral-Small-3.1', 'Mistral-Small-3.1-24B-Base'],
    'moonshot_kimi_k2_6_card': ['Kimi K2.6'],
    'moonshot_kimi_k3_card': ['Kimi K3'],
    'nvidia_nemotron_3_nano_card': ['NVIDIA-Nemotron-3-Nano-30B-A3B-BF16'],
    'openai_gpt_5_6': ['GPT-5.6 Luna', 'GPT-5.6 Sol', 'GPT-5.6 Terra'],
    'qwen_3_8_max_model_card': ['Qwen3.8-Max'],
    'qwen_blog_qwen3.6': ['Qwen3.6-Plus'],
    'qwen_blog_qwen3.7': ['Qwen3.7-Max'],
    'qwen_blog_qwen3.7_plus': ['Qwen3.7-Plus'],
    'qwen_blog_qwen4_max': ['Qwen4-Max'],
    'zhipu_glm_5_3_model_card': ['GLM-5.3'],
}


def primary_scores(evidence, report_cells):
    reports = {r['id']: r.get('url') for r in evidence.get('sources', ())}
    accepted = []
    for name, rows in evidence['rows'].items():
        for row in rows:
            source, model = row.get('source_id'), row.get('matrix_model')
            if ((name, model) in report_cells and row.get('status') == 'accepted'
                    and row.get('source_url') and row.get('source_url') == reports.get(source)
                    and row.get('locator') and row.get('publisher') and row['publisher'] == row.get('vendor')
                    and model in PRIMARY_MODELS.get(source, ())):
                accepted.append({'benchmark': name, **{k: row.get(k) for k in
                                 ('matrix_model', 'raw_model', 'source_id', 'publisher', 'source_url', 'locator', 'raw_score')}})
    return accepted


def run(snapshot, output, *, report_window=None):
    snap = bhi_service.load_snapshot(snapshot)
    config = snap.metadata['configuration']
    if config.get('impact_scope') != coverage.REPORT_IMPACT_VERSION:
        raise ValueError('Select a published report-only impact snapshot for a like-for-like comparison')
    evid = bhi_service._benchmark_evidence(snap.snapshot_id, directory=snap.directory)
    master = MasterDataPreprocessor(config).load_and_process_master(snap.directory / 'ranking_input.csv')
    report = coverage.load_report_cells(snap.directory)
    origins = primary_scores(evid, report)
    cumulative = frozenset((r['benchmark'], r['matrix_model']) for r in origins)
    if report_window is not None:
        origins, date_audit = report_window(origins, snap.snapshot_date)
    else:
        date_audit = None
    own = frozenset((r['benchmark'], r['matrix_model']) for r in origins)
    if not own or not own <= report:
        raise ValueError('No valid primary report evidence')
    old_cov = coverage.coverage_for_master(master, config['min_model_count'], report_only_cells=report)
    new_cov = coverage.coverage_for_master(master, config['min_model_count'], report_only_cells=report, adoption_only_cells=own)
    table = snap.frame.copy()
    families = table.Benchmark.map(benchmark_groups.family_key)
    table['S_Imp'] = families.map(lambda f: new_cov[f]['impact'] or 0.0)
    assert (table['S_Imp'] <= snap.frame['S_Imp'] + 1e-12).all()
    weights, table['BHI'] = aggregation(table)
    table = table.sort_values(['BHI','S_Imp','Benchmark'], ascending=[False,True,True])
    table['Rank'] = range(1, len(table)+1)
    before, _, _ = bhi_service._group_rankings(snap.frame, snap.inclusion.Benchmark, positive_impact=True)
    after, _, _ = bhi_service._group_rankings(table, snap.inclusion.Benchmark, positive_impact=True)
    all_after, _, _ = bhi_service._group_rankings(table, snap.inclusion.Benchmark)
    def short(frame, suffix):
        frame = frame[['Benchmark','Rank','BHI','S_Imp']].copy()
        frame.insert(0, 'Family', frame.Benchmark.map(benchmark_groups.family_key))
        return frame.rename(columns={k:k+'_'+suffix for k in ('Benchmark','Rank','BHI','S_Imp')})
    both = short(before,'current').merge(short(after,'trial'),on='Family',how='outer',validate='one_to_one')
    both['BHI_trial'] = both['BHI_trial'].fillna(both.Family.map(all_after.set_index(all_after.Benchmark.map(benchmark_groups.family_key)).BHI))
    both['S_Imp_trial'] = both.Family.map(lambda k:new_cov[k]['impact'] or 0)
    both['Rank_gain'] = both.Rank_current-both.Rank_trial
    both['Models_reported'] = both.Family.map(lambda k:old_cov[k]['distinct_models'])
    both['Models_primary'] = both.Family.map(lambda k:new_cov[k]['distinct_models'])
    if date_audit is not None:
        prior = coverage.coverage_for_master(master, config['min_model_count'], report_only_cells=report, adoption_only_cells=cumulative)
        both['Models_primary_all_time'] = both.Family.map(lambda k:prior[k]['distinct_models'])
        both['S_Imp_primary_all_time'] = both.Family.map(lambda k:prior[k]['impact'] or 0)
    both = both.sort_values(['Rank_trial','Rank_current'])
    output.mkdir(parents=True,exist_ok=True)
    both.to_csv(output/'rank-comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(origins).to_csv(output/'primary-report-evidence.csv',index=False,encoding='utf-8-sig')
    summary = {'snapshot':snap.directory.name,'current_weights':snap.critic_weights,'trial_weights':weights.to_dict(),
               'report_cells':len(report),'primary_cells':len(own),'accepted_primary_sources':len({r['source_id'] for r in origins}),
               'current_main_rows':len(before),'trial_main_rows':len(after),
               'rank_changed':int((both.Rank_gain.notna() & both.Rank_gain.ne(0)).sum())}
    if date_audit is not None:
        pd.DataFrame(date_audit['reports']).to_csv(output/'report-date-audit.csv',index=False,encoding='utf-8-sig')
        summary.update({k:v for k,v in date_audit.items() if k != 'reports'}, cumulative_primary_cells=len(cumulative))
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(summary)
    print(both.head(8).to_string(index=False))
    print(both[both.Family.isin({'swe-bench verified','frontiercode 1.1','spec2repo','finance agent v2'})].to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--snapshot',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run(args.snapshot,args.output)
