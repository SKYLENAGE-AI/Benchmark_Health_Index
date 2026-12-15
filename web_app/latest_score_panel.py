"""Build an auditable frontier score panel without changing the adoption ledger."""
from collections import defaultdict
from datetime import date
import math
import re


_SERIES = (
    (r'gpt[ -]?(\d+(?:\.\d+)*)(?:[ -]+(?:astra|sol|luna|terra|mini|nano|pro)(?: ultra)?)?', 'gpt'),
    (r'gemini[ -]?(\d+(?:\.\d+)*)(?:[ -]+(?:pro|flash(?:-lite)?|argon|carbon|hydrogen|neon))', 'gemini'),
    (r'glm[ -]?(\d+(?:\.\d+)*)(?:[ -]+(?:plus|flash|air))?', 'glm'),
    (r'qwen[ -]?(\d+(?:\.\d+)*)(?:[ -]+(?:max|plus|flash|turbo|flash-next))', 'qwen'),
    (r'minimax[ -]?m(\d+(?:\.\d+)*)(?:[ -]+flash)?', 'minimax-m'),
    (r'(?:deepseek|ds)[ -]?v(\d+(?:\.\d+)*)(?:[ -]+(?:pro|flash))?', 'deepseek-v'),
)


def model_generation(label):
    text = label.casefold().strip().replace('‑', '-').replace('–', '-')
    for pattern, family in _SERIES:
        if match := re.fullmatch(pattern, text):
            break
    else:
        match = re.fullmatch(r'claude[ -](opus|sonnet|haiku|fable|mythos)[ -](\d+(?:\.\d+)*)', text)
        if match:
            family = 'claude-' + match[1]
            version = match[2]
        else:
            match = re.fullmatch(r'claude[ -](\d+(?:\.\d+)*)[ -](opus|sonnet|haiku)', text)
            if not match:
                return None
            family = 'claude-' + match[2]
            version = match[1]
    if not family.startswith('claude-'):
        version = match[1]
    parts = tuple(int(v) for v in version.split('.'))
    return family, parts + (0,) * (4 - len(parts))


def select_score(records, date_by_source):
    """Records already share a benchmark protocol, effort, and fallback setting."""
    candidates = [(r, date_by_source.get((r.get('source_id'), r.get('source_url')))) for r in records]
    if not candidates:
        return None, None, 'no_candidate'
    if len({r['score'] for r, _ in candidates}) == 1:
        chosen, stamp = max(candidates, key=lambda x: (x[1] or date.min, str(x[0].get('source_id')), str(x[0].get('locator'))))
        return chosen, stamp, 'same_score'
    if any(stamp is None for _, stamp in candidates):
        return None, None, 'conflicting_score_date_unknown'
    newest = max(stamp for _, stamp in candidates)
    current = [r for r, stamp in candidates if stamp == newest]
    if len({r['score'] for r in current}) != 1:
        return None, newest, 'conflicting_latest_scores'
    return min(current, key=lambda r: (r['source_id'],r['locator'])), newest, 'latest_report'


GENERATIONS_PER_SERIES = 2


def _version_label(version):
    while len(version) > 1 and version[-1] == 0:
        version = version[:-1]
    return '.'.join(map(str, version))


def build_panel(frame, evidence, date_by_source, *, official_only_rows=()):
    """Select scores, then keep the newest observed generations per series and row."""
    official_only_rows = frozenset(official_only_rows)
    result = frame.copy().set_index('Benchmark', drop=False)
    cols = list(frame.columns[1:frame.columns.get_loc('GitHub')])
    identities = {m: model_generation(m) for m in cols}
    audit = []
    for name, records in evidence.get('rows', {}).items():
        if name not in result.index or name in official_only_rows:
            continue
        by_model = defaultdict(list)
        for r in records:
            if r.get('matrix_model') in identities and r.get('status') in {'accepted','lower_same_protocol_score','conflict'} and r.get('locator'):
                x = r.get('score')
                if isinstance(x, (float,int)) and math.isfinite(x):
                    by_model[r['matrix_model']].append(r)
        for model, group in by_model.items():
            # Higher/lower thinking or fallback settings cannot be substituted.
            configs = {(r.get('effort'),r.get('score_unit'),bool(re.search(r'fallback',r.get('raw_model') or '',re.I))) for r in group}
            if len(configs)!=1:
                continue
            chosen, stamp, status = select_score(group,date_by_source)
            if status == 'same_score':
                continue  # Respect the published score gate for unchanged data.
            old = result.at[name,model]
            result.at[name,model] = '' if chosen is None else format(chosen['score'] if chosen.get('score_unit') in {'elo','unbounded_index'} else chosen['score']/100,'.15g')
            audit.append(dict(benchmark=name,model=model,status=status,old_value=old,new_value=result.at[name,model],
                              report_date=stamp.isoformat() if stamp else '',source_url=chosen.get('source_url') if chosen else '',
                              locator=chosen.get('locator') if chosen else ''))
    for name in result.index:
        if name in {'Vendor', 'Release Date'}:
            continue
        found = [(m, identities[m]) for m in cols if identities[m] and str(result.at[name, m]).strip() not in {'', 'nan'}]
        observed = defaultdict(set)
        for _, (family, version) in found:
            observed[family].add(version)
        kept = {family: sorted(versions, reverse=True)[:GENERATIONS_PER_SERIES]
                for family, versions in observed.items()}
        for model, (family, version) in found:
            if version not in kept[family]:
                old = result.at[name, model]
                result.at[name, model] = ''
                audit.append(dict(benchmark=name, model=model, status='older_generation', old_value=old, new_value='',
                                  series=family, selected_generations=[_version_label(g) for g in kept[family]]))
    return result.reset_index(drop=True), audit
