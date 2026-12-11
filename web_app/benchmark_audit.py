"""Describe the selected scoring row without inventing unpublished metadata."""
from collections import Counter
import math


def _distinct(items):
    return list(dict.fromkeys(x.strip() for x in items if isinstance(x, str) and x.strip()))


def _finite(row, key):
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def describe(name, row, evidence, board_cells, official, inclusion, *, observed_only, archived_input):
    direct = evidence.get('rows', {}).get(name, [])
    statuses = Counter(item.get('status') or 'unknown' for item in direct)
    source_rows = [cell for cell in direct if cell.get('status') == 'accepted'] + list(board_cells)
    descriptions = _distinct([official.get('metric') if official else None] + [
        text for item in source_rows for text in (item.get('protocol'), item.get('condition'))
    ])
    units = _distinct([item.get('score_unit') for item in source_rows])
    if not units and direct and '(no limited)' not in name.casefold():
        units = ['percent']
    publishers = _distinct([item.get('publisher') for item in source_rows])
    mods = Counter(item.get('source_status') or 'unknown' for item in source_rows)
    if '(no limited)' in name.casefold() and not units:
        units = ['unbounded']
    verified = [r for r in direct if r.get('verified_protocol_id')]
    verified_merge = None
    if verified:
        disclosed = {(r.get('publisher') or '', r.get('verification_url') or '', r.get('verification_note') or '')
                     for r in verified}
        accepted = [r for r in verified if r.get('status') == 'accepted']
        verified_merge = {
            'dataset': verified[0]['protocol_dataset'], 'metric': verified[0]['protocol_metric'],
            'models': len({r['matrix_model'] for r in accepted}),
            'sources': len({r['source_id'] for r in accepted}),
            'conflicting_models': len({r['matrix_model'] for r in verified if r.get('status') == 'conflict'}),
            'models_selected_by_max': len({r['matrix_model'] for r in verified if r.get('selection_rule') == 'highest_reported_same_protocol'}),
            'evidence': [{'publisher': p, 'url': url, 'note': note} for p, url, note in sorted(disclosed)],
        }
    return {
        'scoring': {'row': name, 'protocols': descriptions, 'units': units,
                    'publishers': publishers, 'publisher_scoped': ' [Vendor report:' in name and not verified_merge and not name.endswith('[Vendor report: shared]'),
                    'verified_merge': verified_merge},
        'processing': {'observed_only': observed_only, 'archived_input': archived_input,
                       'counts': dict(statuses), 'official_score_records': len(board_cells),
                       'source_statuses': dict(mods), 'inclusion': inclusion},
        'impact': {'weighted_coverage': _finite(row, 'S_Imp_Raw'), 'numerator': _finite(row, 'Numerator_Cap'),
                   'denominator': _finite(row, 'Denominator_Cap'), 'score': _finite(row, 'S_Imp')},
    }
