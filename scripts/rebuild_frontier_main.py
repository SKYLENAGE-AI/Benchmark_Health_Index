"""Recompute the pinned website main board; keep its half-year impact unchanged."""
import argparse
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.bhi_indicators import compute_indicators
from src.preprocessor import MasterDataPreprocessor
from web_app import bhi_service as b, benchmark_groups as groups
from web_app.latest_score_panel import build_panel


def run(publication, dates_path, recent_ranks, audit_path):
    data = json.loads(publication.read_text(encoding='utf-8'))
    snap = b.load_snapshot(data['snapshot'])
    ev = b._benchmark_evidence(snap.snapshot_id, directory=snap.directory)
    report_dates = pd.read_csv(dates_path).dropna(subset=['date'])
    dates = {(r.source_id,r.report_url):date.fromisoformat(r.date) for r in report_dates.itertuples()}
    source = pd.read_csv(snap.directory/'ranking_input.csv',keep_default_na=False,dtype=str)
    frame, audit = build_panel(source,ev,dates)
    with TemporaryDirectory() as work:
        path = Path(work)/'score-panel.csv'
        frame.to_csv(path,index=False)
        config = snap.metadata['configuration']
        master = MasterDataPreprocessor(config).load_and_process_master(path)
    previous = pd.read_csv(recent_ranks)
    impacts = previous.set_index('Family')['S_Imp_trial'].to_dict()
    # The original trial considered only families appearing in either primary
    # ranking. Families absent from both have zero six-month impact.
    def recent_impact(master, imp, positions, min_count):
        imp = imp.copy()
        imp['S_Imp'] = [impacts.get(groups.archived_scoring_family(master.benchmark_names[i]),0.0) for i in positions]
        return imp
    # Remove only rows that cannot meet both score gates. This avoids mixing
    # independently eligible disc and sat rows in the shared positional kernel.
    minimum = config['min_model_count']
    valid = (master.disc_scores.notna().sum(axis=1)>=minimum)&(master.sat_scores.notna().sum(axis=1)>=minimum)
    # Existing shared scorer has an eligibility intersection; pass the exact
    # same eligible panel into both dimensions for this research publication.
    for panel in (master.disc_scores,master.sat_scores):
        panel.loc[~valid,:]=np.nan
    result = compute_indicators(master,min_count=minimum,edr_threshold=config['edr_threshold'],
                                weight_static=snap.metadata['weight_static'],weight_dynamic=snap.metadata['weight_dynamic'],
                                negative_slope_static=b._saturation_rule(snap.metadata),impact_transform=recent_impact)
    table, _, _ = b._group_rankings(result['indicators'],snap.inclusion.Benchmark,positive_impact=True)
    rows = table.set_index('Benchmark')
    previous_items = data['items']
    source_rows = b.get_rankings(snap.directory.name,compare_to=None,include_zero_impact=True)['items']
    # A formerly secondary row may become primary after sample filtering.
    index = {r['benchmark']:r for r in source_rows}
    index.update({r['benchmark']:r for r in previous_items})
    base_by_family = {groups.family_key(n):r for n,r in index.items()}
    six_counts = previous.set_index('Family')['Models_primary'].to_dict()
    variants = groups.index(snap.inclusion.Benchmark)
    output = []
    for name,r in rows.iterrows():
        family = groups.family_key(name)
        item = dict(index.get(name) or base_by_family[family]);group = variants[family]
        item.update(benchmark=name, rank=int(r.Rank), strategy_rank=int(r.strategy_rank), bhi=round(float(r.BHI),4),
                    s_imp=round(float(r.S_Imp),4),s_disc=round(float(r.S_Disc),4),s_sat=round(float(r.S_Sat),4),
                    robust_cv=round(float(r.Robust_CV),4),edr=round(float(r.EDR),4),s_static=round(float(r.S_Static),4),
                    s_dynamic=round(float(r.S_Dynamic),4),tier=b.tier_for_bhi(float(r.BHI)),score_sample_models=int(r.N_Models),
                    recent_primary_models=int(six_counts.get(groups.archived_scoring_family(name),0)),
                    rank_delta=None,bhi_delta=None,is_new=False,impact_scope='recent-primary-report')
        item['benchmark_group'] = (dict(group[name], title=groups.strategy_title(name,group[name]),strategy_count=len(group),search_terms=list(group)) if len(group)>1 else None)
        output.append(item)
    assert output and [r['rank'] for r in output]==list(range(1,len(output)+1))
    data.update(items=output,trial_main_rows=len(output),trial_weights=result['weights'].to_dict(),
                frontier_score_panel=True,score_panel_audit=pd.Series([r['status'] for r in audit]).value_counts().to_dict())
    pd.DataFrame(audit).to_csv(audit_path,index=False,encoding='utf-8-sig')
    temp = publication.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
    temp.replace(publication)
    print('main',len(previous_items),'→',len(output),data['score_panel_audit'], result['weights']);print([(x['rank'],x['benchmark'],x['bhi']) for x in output[:6]])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publication',type=Path,required=True)
    parser.add_argument('--dates',type=Path,required=True)
    parser.add_argument('--recent-ranks',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    a=parser.parse_args();run(a.publication,a.dates,a.recent_ranks,a.audit)
