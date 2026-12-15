"""Trial benchmark-family adoption with leave-one-family-out capabilities."""
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np

from src.bhi_indicators import lobo_win_totals
from src.preprocessor import MasterDataPreprocessor
from .benchmark_groups import archived_scoring_family, family_key

IMPACT_VERSION = 'family-union-v1'
REPORT_IMPACT_VERSION = 'vendor-report-family-v1'
FAMILY_SCOPES = {IMPACT_VERSION, REPORT_IMPACT_VERSION}


def report_cells(ledger):
    return frozenset((r['row'], r['model_column']) for r in ledger['cells']
                     if r.get('observed') and r.get('source_kind') == 'vendor_report'
                     and all(r.get(k) for k in ('source_id', 'source_url', 'locator', 'value_written')))


def coverage_for_master(master, min_count, *, report_only_cells=None, adoption_only_cells=None,
                        group_key=archived_scoring_family):
    families = [group_key(name) for name in master.benchmark_names]
    scores, available = master.sat_scores.to_numpy(), master.availability.to_numpy()
    def mask_for(cells):
        mask = np.zeros_like(available, dtype=bool)
        columns = {name: i for i, name in enumerate(master.model_columns)}
        rows = {name: i for i, name in enumerate(master.benchmark_names)}
        for name, model in cells:
            if name in rows and model in columns:
                mask[rows[name], columns[model]] = True
        return mask

    if report_only_cells is not None:
        mask = mask_for(report_only_cells)
        available = available & mask
        scores = np.where(mask, scores, np.nan)
    if adoption_only_cells is not None:
        available = available & mask_for(adoption_only_cells)
    coverage = compute_family_coverage(scores, available, families, min_count=min_count,
                                       include_empty=report_only_cells is not None)
    if report_only_cells is not None:
        report_models = int(available.any(axis=0).sum())
        for row in coverage.values():
            row['report_models'] = report_models
    return coverage


def apply_impact(master, impact, positions, min_count, *, report_only_cells=None):
    """Replace only impact weights, not per-strategy counts or eligibility."""
    families = [archived_scoring_family(name) for name in master.benchmark_names]
    coverage = coverage_for_master(master, min_count, report_only_cells=report_only_cells)
    impact = impact.copy()
    for field, key in [('Numerator_Cap', 'numerator'), ('Denominator_Cap', 'denominator'),
                       ('S_Imp_Raw', 'weighted_coverage'), ('S_Imp', 'impact')]:
        # The legacy scorer uses 0 when no capability denominator exists.
        impact[field] = [(coverage.get(families[i], {}).get(key) or 0.0) for i in positions]
    return impact


def compute_family_coverage(scores, availability, families, *, min_count, include_empty=False):
    """Estimate weights outside the entire target family, then weight its union.

    Any valid observed score can establish adoption, even for a row that did not
    reach the ranking threshold. The capability pool still uses the same score
    panel and eligibility threshold as the standard anti-saturation component.
    No comparisons use two scores from different scoring rows.
    """
    scores = np.asarray(scores, dtype=float)
    available = np.asarray(availability, dtype=bool)
    family_ids = list(families)
    if scores.ndim != 2 or scores.shape != available.shape or len(family_ids) != len(scores):
        raise ValueError('score rows, availability and family labels must align')
    eligible = np.count_nonzero(~np.isnan(scores), axis=1) >= min_count
    fit_families = np.asarray(family_ids, dtype=object)[eligible]
    fit_scores = scores[eligible]
    wins, opportunities, total_participation = lobo_win_totals(fit_scores, len(fit_scores))
    participation = ~np.isnan(fit_scores)
    total_wins = wins.sum(axis=0)
    total_opportunities = opportunities.sum(axis=0)
    grouped = {}
    for position, family in enumerate(family_ids):
        if available[position].any():
            grouped.setdefault(family, []).append(position)
        elif include_empty:
            grouped.setdefault(family, [])
    result = {}
    for family, positions in grouped.items():
        observed = available[positions]
        union = observed.any(axis=0)
        excluded = fit_families == family
        remaining = len(fit_scores) - int(excluded.sum())
        pair_counts = total_opportunities - opportunities[excluded].sum(axis=0)
        wins_other = total_wins - wins[excluded].sum(axis=0)
        n_participated = total_participation - participation[excluded].sum(axis=0)
        weights = np.divide(wins_other, pair_counts, out=np.zeros_like(wins_other), where=pair_counts > 0)
        if remaining:
            weights *= (np.log1p(n_participated) / math.log1p(remaining)) ** 0.25
        denominator = float(weights.sum())
        numerator = float(weights[union].sum())
        count_models = int(union.sum())
        records = int(observed.sum())
        coverage = numerator / denominator if denominator > 0 else None
        result[family] = {
            'strategy_count': len(positions),
            'score_records': records,
            'distinct_models': count_models,
            'deduplicated_records': records - count_models,
            'models_without_external_comparisons': int((union & (pair_counts == 0)).sum()),
            'snapshot_models': scores.shape[1],
            'models_with_weight': int((weights > 0).sum()),
            'excluded_calibration_rows': int(excluded.sum()),
            'calibration_rows': remaining,
            'numerator': numerator,
            'denominator': denominator,
            'weighted_coverage': coverage,
            'impact': math.sqrt(coverage) if coverage is not None else None,
        }
    return result


@lru_cache(maxsize=4)
def for_generation(directory: Path, *, report_only=False, display_groups=False):
    """Read only the immutable, evidence-gated scoring input of a release."""
    metadata = json.loads((directory / 'run_metadata.json').read_text(encoding='utf-8'))
    configuration = metadata['configuration']
    master = MasterDataPreprocessor(configuration).load_and_process_master(directory / 'ranking_input.csv')
    cells = load_report_cells(directory) if report_only else None
    return coverage_for_master(master, configuration['min_model_count'], report_only_cells=cells,
                               group_key=family_key if display_groups else archived_scoring_family)


@lru_cache(maxsize=4)
def coverage_by_source(directory):
    """Distinct observed models per family and provenance channel; sets may overlap."""
    data = json.loads((directory / 'score_provenance.json').read_text(encoding='utf-8'))
    return summarize_sources(data)


def summarize_sources(data):
    grouped = {}
    for row in data['cells']:
        if not row.get('observed'):
            continue
        key = row.get('source_kind')
        if key == 'vendor_report':
            if not all(row.get(k) for k in ('source_id', 'source_url', 'locator', 'value_written')):
                continue
            channel = 'vendor_reports'
        elif key in {'official_board', 'live_board'}:
            channel = 'independent_boards'
        else:
            continue
        family = grouped.setdefault(family_key(row['row']), {'vendor_reports': set(), 'independent_boards': set(), 'links': set()})
        family[channel].add(row['model_column'])
        if channel == 'independent_boards' and row.get('source_url'):
            family['links'].add((row.get('publisher') or row.get('source_id') or '原始榜单', row['source_url']))
    return {name: {'vendor_reports': len(v['vendor_reports']), 'independent_boards': len(v['independent_boards']),
                   'overlap': len(v['vendor_reports'] & v['independent_boards']),
                   'board_sources': [{'name': pub, 'url': url} for pub, url in sorted(v['links'])]} for name, v in grouped.items()}


@lru_cache(maxsize=4)
def load_report_cells(directory):
    data = json.loads((directory / 'score_provenance.json').read_text(encoding='utf-8'))
    cells = report_cells(data)
    if not cells:
        raise ValueError('No verified technical-report scores for impact calculation')
    return cells
