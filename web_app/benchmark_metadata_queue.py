"""Read-only inventory of missing benchmark metadata in a published generation."""
import re
from urllib.parse import urlsplit

from . import benchmark_groups, catalog

_CHINESE = re.compile(r'[\u3400-\u9fff]')
_NO_FIXED_SIZE = {
    'lmarena(no limited)', 'vision arena(no limited)', 'search arena(no limited)',
    'code arena (webdev)(no limited)', 'vals index', 'vals index v2.2', 'rsi index',
}
_SIZE_ONLY = {'task types', 'task categories', 'charts', 'pages', 'locales', 'language pairs', 'subjects'}


def has_chinese_description(facts):
    return bool(_CHINESE.search((facts.get('benchmark') or {}).get('description') or ''))


def _safe_https(url):
    if not isinstance(url, str) or any(ch.isspace() for ch in url):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme == 'https' and parsed.hostname and not (parsed.username or parsed.password):
            return url
    except ValueError:
        pass
    return None


def _source_index(evidence):
    result = {}
    for name, records in evidence.get('rows', {}).items():
        accepted = [r for r in records if r.get('status') == 'accepted']
        result[name] = [(r.get('source_url'), r.get('publisher')) for r in (accepted or records)]
    for board in evidence.get('official_boards', []):
        if board.get('valid_models'):
            result.setdefault(board.get('benchmark'), []).append((board.get('url'), board.get('name')))
    for cell in evidence.get('live_board_cells', []):
        name = cell.get('benchmark')
        item = (cell.get('source_url'), cell.get('publisher'))
        bucket = result.setdefault(name, [])
        if item not in bucket:
            bucket.append(item)
    return result


def build_queue(names, previous_names, *, fact_lookup, project_lookup, evidence, ranked_names=()):
    """Report gaps, but never label missing data as private or fill it by guessing."""
    previous = None if previous_names is None else set(previous_names)
    previous_families = {benchmark_groups.family_key(n) for n in previous} if previous is not None else set()
    previous_labels = {benchmark_groups.display_name(n).casefold() for n in previous} if previous is not None else set()
    ranked = set(ranked_names)
    sources = _source_index(evidence)
    pending = []
    counts = {'new_families': 0, 'new_strategies': 0, 'missing_description': 0,
              'missing_task_count': 0, 'missing_category': 0, 'ranked_uncategorized': 0}
    all_names = list(dict.fromkeys(names))
    for name in all_names:
        family = benchmark_groups.family_label(name)
        label = benchmark_groups.display_name(name)
        metadata = fact_lookup(name, family)
        fact_count = metadata.get('task_count')
        missing = []
        if not has_chinese_description(metadata):
            missing.append('description')
            counts['missing_description'] += 1
        if label.casefold() not in _NO_FIXED_SIZE and (not fact_count or fact_count.get('unit') in _SIZE_ONLY):
            missing.append('task_count')
            counts['missing_task_count'] += 1
        category = catalog.infer_category(name)
        if category == catalog.UNCATEGORIZED_CATEGORY:
            missing.append('category')
            counts['missing_category'] += 1
            counts['ranked_uncategorized'] += int(name in ranked)
        if not missing:
            continue
        reason = ('family' if benchmark_groups.family_key(name) not in previous_families else 'strategy') \
            if previous is not None and label.casefold() not in previous_labels else None
        project = project_lookup(name) or {}
        project_url = _safe_https(project.get('url'))
        refs = []
        seen = set()
        for url, publisher in sources.get(name, []):
            url = _safe_https(url)
            if url and url not in seen:
                refs.append({'url': url, 'publisher': publisher or '原始成绩来源'})
                seen.add(url)
            if len(refs) == 3:
                break
        pending.append(dict(benchmark=name, display_name=label, family=family, is_ranked=name in ranked,
                            category=category, missing=missing, new=reason, project_url=project_url, report_sources=refs))
        if reason:
            counts['new_families' if reason == 'family' else 'new_strategies'] += 1
    pending.sort(key=lambda r: (not (r['is_ranked'] and 'category' in r['missing']),
                                {'family': 0, 'strategy': 1, None: 2}[r['new']],
                               'description' not in r['missing'], not r['is_ranked'],
                               not (r['project_url'] or r['report_sources']), r['display_name'].casefold(), r['benchmark']))
    counts['new_families'] = len({r['family'].casefold() for r in pending if r['new'] == 'family'})
    return pending, {'scanned': len(all_names), 'pending': len(pending), **counts}
