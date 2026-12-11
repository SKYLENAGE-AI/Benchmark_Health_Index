"""Two-axis view of published rankings for evaluations with no reported adoption."""
from datetime import date
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd

from .benchmark_groups import family_key


@lru_cache(maxsize=1)
def release_dates():
    return json.loads(Path(__file__).with_name('potential_release_dates.json').read_text(encoding='utf-8'))


def rank_candidates(items, coverage, weights, *, generation, snapshot_date):
    """Reuse published indicators, excluding even sub-threshold report adoption."""
    disc, sat = (float(weights[k]) for k in ('s_disc', 's_sat'))
    total = disc + sat
    pair = {'s_disc': disc / total, 's_sat': sat / total} if total > 0 else {'s_disc': .5, 's_sat': .5}
    end = date.fromisoformat(snapshot_date)
    start = (pd.Timestamp(end) - pd.DateOffset(months=6)).date()
    dates = release_dates()
    candidates = []
    for item in items:
        name = item['benchmark']
        family = family_key(name)
        by_source = coverage.get(family, {})
        if by_source.get('vendor_reports') or not by_source.get('independent_boards'):
            continue
        if item['s_imp'] != 0 or item['s_disc'] is None or item['s_sat'] is None:
            continue
        release = dates.get(family)
        if not release or not start <= date.fromisoformat(release['date']) <= end:
            continue
        sources = by_source.get('board_sources', ())
        candidates.append({'benchmark': name, 'label': (item.get('benchmark_group') or {}).get('label') or name,
                           's_disc': item['s_disc'], 's_sat': item['s_sat'], 's_imp': 0,
                           'potential': item['s_disc'] * pair['s_disc'] + item['s_sat'] * pair['s_sat'],
                           'models': by_source['independent_boards'], 'sources': list(sources), 'release': release})
    candidates.sort(key=lambda row: (-row['potential'], row['benchmark'].casefold()))
    for rank, row in enumerate(candidates, 1):
        row.update(rank=rank, potential=round(row['potential'], 4))
    return {'generation': generation, 'available': True, 'weights': pair, 'items': candidates,
            'window_start': start.isoformat(), 'window_end': end.isoformat()}
