"""Exact-row verified descriptions and dataset-size references for the BHI UI."""
from functools import lru_cache
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

_FILES = ('benchmark_facts_core.json', 'benchmark_facts_agent_coding.json', 'benchmark_facts_vision_domain.json')
_REPORT_SUFFIX = re.compile(r'\s*\[Vendor report:[^\]\r\n]*\]\s*$', re.I)


def _key(label):
    # Never erase version, subset, tools, protocol, or punctuation. All alternate
    # spellings must be present explicitly in the verified catalog.
    return ' '.join(_REPORT_SUFFIX.sub('', label).casefold().split())


def _https(url):
    if not isinstance(url, str) or any(c.isspace() for c in url):
        return False
    parts = urlsplit(url)
    return parts.scheme == 'https' and bool(parts.hostname) and not parts.username and not parts.password


@lru_cache(maxsize=1)
def load_catalog():
    index = {}
    for filename in _FILES:
        path = Path(__file__).with_name(filename)
        if not path.is_file():
            continue
        for item in json.loads(path.read_text(encoding='utf-8')):
            desc, url = item.get('description'), item.get('source_url')
            if not isinstance(desc, str) or not desc.strip() or not _https(url):
                raise ValueError(f'invalid benchmark description or source in {filename}')
            count = item.get('task_count')
            if count is not None and (type(count.get('value')) is not int or count['value'] < 1
                                      or not count.get('unit') or not count.get('scope') or not _https(count.get('source_url'))):
                raise ValueError(f'invalid task count in {filename}: {item.get("names")}')
            for name in item['names']:
                key = _key(name)
                if not key:
                    raise ValueError(f'empty benchmark name in {filename}')
                if key in index and index[key] is not item:
                    raise ValueError(f'duplicate benchmark catalog key {key!r}')
                index[key] = item
    return index


def load_count_review():
    """Exact matrix-row overrides; unlike catalog aliases, source suffixes matter."""
    path = Path(__file__).with_name('benchmark_task_count_review.json')
    return _load_count_review(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _load_count_review(path, _mtime_ns):
    index = {}
    for item in json.loads(path.read_text(encoding='utf-8')):
        name = item['name']
        if not name or name in index or not _https(item['source_url']) or not item['scope']:
            raise ValueError(f'invalid or duplicate task-count review: {name!r}')
        value = item.get('value')
        if (value is not None and (type(value) is not int or value < 1 or not item.get('unit'))
                or item.get('count_kind') not in (None, 'dataset_reference')
                or ('source_id' in item and not item['source_id'])):
            raise ValueError(f'invalid reviewed count: {name!r}')
        index[name] = item
    return index


def apply_count_review(base, name, sources=()):
    review = load_count_review().get(name)
    if review is None or (review.get('source_id') and review['source_id'] not in sources):
        return base
    count = {k: v for k, v in review.items() if k != 'name'}
    base['task_count_review'] = count
    base['verified'] = [x for x in base['verified'] if x['field'] != 'task_count']
    base['unresolved'] = [x for x in base['unresolved'] if x['field'] != 'task_count']
    if count.get('value') is None:
        base['task_count'] = None
        base['task_count_reason'] = 'reviewed_count_not_confirmed'
        base['unresolved'].append({'field': 'task_count', 'reason': base['task_count_reason']})
    else:
        base['task_count'] = dict(count, evidence='reviewed_exact_row')
        base['task_count_reason'] = None
        base['verified'].append({'field': 'task_count', 'source_url': count['source_url']})
    return base


def apply_catalog(base, name):
    item = load_catalog().get(_key(name))
    if not item:
        return base
    # Extend only facts about this exact row. Do not change the grouping,
    # visibility, usage estimate, or calculation details.
    row = base['benchmark'] or {'name': base['name'], 'family': base['family'], 'subset': None, 'qualifiers': []}
    row = dict(row, description=item['description'], description_source_url=item['source_url'])
    if not row.get('source'):
        row['source'] = {'url': item['source_url']}
    base['benchmark'] = row
    supplied = {'benchmark': item['source_url']}
    if base['task_count'] is None and item.get('task_count'):
        fact = dict(item['task_count'], evidence='reviewed_exact_scope')
        base['task_count'], base['task_count_reason'] = fact, None
        supplied['task_count'] = fact['source_url']
    elif base['task_count'] is None and base['task_count_reason'] in (None, 'unresolved_benchmark'):
        base['task_count_reason'] = 'no_verified_task_count'
        if not any(x['field'] == 'task_count' for x in base['unresolved']):
            base['unresolved'].append({'field': 'task_count', 'reason': base['task_count_reason']})
    if base['average_tokens_reason'] == 'unresolved_benchmark':
        base['average_tokens_reason'] = 'no_verified_average_tokens'
    base['unresolved'] = [x for x in base['unresolved'] if x['field'] not in supplied]
    base['verified'] = [x for x in base['verified'] if x['field'] not in supplied]
    base['verified'].extend({'field': field, 'source_url': url} for field, url in supplied.items())
    return base
