"""Build the rolling, source-audited six-month homepage during snapshot staging."""
from datetime import date
import json

import numpy as np
import pandas as pd

from scripts.primary_report_impact_preview import primary_scores
from scripts.recent_report_impact_preview import recent
from src.bhi_indicators import compute_indicators
from src.preprocessor import MasterDataPreprocessor
from . import benchmark_family_coverage as coverage, benchmark_groups as groups, bhi_service as b
from .latest_score_panel import build_panel, GENERATIONS_PER_SERIES
from .official_vals import BENCHMARK as VALS_INDEX, BOARD_ID as VALS_BOARD_ID, PROTOCOL as VALS_PROTOCOL

ARTIFACT = 'recent_main.json'


def build(*, generation, snapshot_date, stage, evidence, ledger):
    metadata = json.loads((stage / 'run_metadata.json').read_text(encoding='utf-8'))
    dates_config = metadata['configuration']
    path = stage / 'ranking_input.csv'
    master = MasterDataPreprocessor(dates_config).load_and_process_master(path)
    report = coverage.report_cells(ledger)
    origins = primary_scores(evidence, report)
    window_hits, date_audit = recent(origins, snapshot_date)
    all_dates = {(r['source_id'], r['report_url']): date.fromisoformat(r['date'])
                 for r in date_audit['reports'] if r['date'] and r['date'] <= snapshot_date}
    selected = {(r['benchmark'], r['matrix_model']) for r in window_hits}
    if not selected:
        raise ValueError('No verified recent primary report scores; previous publication retained')
    minimum = dates_config['min_model_count']
    # Keep the same capability population and formula as the pinned preview.
    adoption = coverage.coverage_for_master(master, minimum, report_only_cells=report, adoption_only_cells=selected)
    display = coverage.coverage_for_master(master, minimum, group_key=groups.family_key)
    source_stats = coverage.summarize_sources(ledger)
    matrix = pd.read_csv(path, keep_default_na=False, dtype=str)
    # Apply the same generation filter to the verified Vals board, but never
    # replace cells in its separate official row with a vendor report score.
    vals_models = {cell['model_column'] for cell in ledger['cells']
                   if cell.get('row') == VALS_INDEX and cell.get('observed')
                   and cell.get('source_kind') == 'official_board'
                   and cell.get('source_id') == VALS_BOARD_ID and cell.get('protocol') == VALS_PROTOCOL}
    panel, changes = build_panel(matrix, evidence, all_dates,
                                 official_only_rows={VALS_INDEX} if len(vals_models) >= minimum else ())
    score_path = stage / 'recent_score_panel.csv'
    panel.to_csv(score_path, index=False)
    recent_master = MasterDataPreprocessor(dates_config).load_and_process_master(score_path)
    valid = (recent_master.disc_scores.notna().sum(axis=1) >= minimum) & (recent_master.sat_scores.notna().sum(axis=1) >= minimum)
    for scores in (recent_master.disc_scores, recent_master.sat_scores):
        scores.loc[~valid, :] = np.nan
    def impact(master, imp, positions, min_count):
        imp = imp.copy()
        imp['S_Imp'] = [adoption[groups.archived_scoring_family(master.benchmark_names[i])]['impact'] or 0.0 for i in positions]
        return imp
    scored = compute_indicators(recent_master, min_count=minimum, edr_threshold=dates_config['edr_threshold'],
                                weight_static=metadata['weight_static'], weight_dynamic=metadata['weight_dynamic'],
                                negative_slope_static=True, impact_transform=impact)
    table = scored['indicators']
    shown, variants, grouped = b._group_rankings(table, master.benchmark_names, positive_impact=True)
    board_urls = {x.get('benchmark'):x.get('url') for x in evidence.get('official_boards', [])}
    items = []
    for r in shown.itertuples():
        name = r.Benchmark
        family = groups.family_key(name)
        group = None
        if name in grouped:
            group_id, item = grouped[name]
            group = dict(item, title=groups.strategy_title(name,item), strategy_count=len(variants[group_id]), search_terms=list(variants[group_id]))
        all_sources = display[family]
        items.append({'rank':r.Rank, 'strategy_rank':r.strategy_rank, 'benchmark':name, 'benchmark_group':group,
                     **b._benchmark_source_fields(name, group, board_urls.get(name)),
                     'category':b.infer_category(name), 'bhi':b._round(r.BHI), 's_disc':b._round(r.S_Disc),
                     's_sat':b._round(r.S_Sat), 's_imp':b._round(r.S_Imp), 'robust_cv':b._round(r.Robust_CV),
                     'edr':b._round(r.EDR), 's_static':b._round(r.S_Static), 's_dynamic':b._round(r.S_Dynamic),
                     'n_models':int(r.N_Models_With_Score), 'total_models':len(master.model_columns),
                     'coverage_rate':all_sources['distinct_models']/all_sources['snapshot_models'], 'family_coverage':all_sources,
                     'source_coverage':{k:v for k,v in source_stats.get(family,{}).items() if k!='board_sources'},
                     'tier':b.tier_for_bhi(r.BHI), 'impact_scope':'recent-primary-report',
                     'recent_primary_models':adoption[groups.archived_scoring_family(name)]['distinct_models'],
                     'score_sample_models':int(r.N_Models)})
    if not items:
        raise ValueError('Recent report main board has no eligible benchmark')
    return {'snapshot':generation, 'rolling':True, 'frontier_score_panel':True,
             'generations_per_series':GENERATIONS_PER_SERIES, 'items':items,
            'trial_weights':scored['weights'].to_dict(), 's_disc_internal_weights':scored['internal_weights'],
            'trial_main_rows':len(items), 'score_panel_audit':pd.Series([r['status'] for r in changes]).value_counts().to_dict(),
            'score_panel_changes':changes, 'date_audit':date_audit['reports'],
            **{k:v for k,v in date_audit.items() if k!='reports'}, 'selected_report_cells':len(selected)}
