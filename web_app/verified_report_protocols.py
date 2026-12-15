"""Explicitly evidenced cross-report score equivalences, never fuzzy matches."""
from functools import lru_cache
from pathlib import Path
import json
import re
from urllib.parse import urlsplit

_PATH = Path(__file__).with_name('verified_report_protocols.json')


def _text(value):
    return ' '.join(str(value or '').casefold().split())


def _url(url):
    if not isinstance(url, str) or any(c.isspace() for c in url):
        return None
    parts = urlsplit(url)
    if parts.scheme != 'https' or not parts.hostname or parts.username or parts.password:
        return None
    return parts.netloc.lower(), parts.path.rstrip('/'), parts.query


def protocol_index(protocols):
    index, ids = {}, set()
    for spec in protocols:
        protocol_id = spec['id']
        if protocol_id in ids or not re.fullmatch(r'[a-z0-9-]+', protocol_id):
            raise ValueError(f'invalid or duplicate verified protocol: {protocol_id}')
        ids.add(protocol_id)
        if not all(spec.get(k) for k in ('label', 'dataset', 'metric', 'settings', 'unit')):
            raise ValueError(f'verified protocol must document the dataset, metric, settings and unit: {protocol_id}')
        if spec['unit'] != 'percent' or len({m['source_id'] for m in spec['members']}) < 2:
            raise ValueError(f'verified protocol requires at least two distinct sources with a common scale: {protocol_id}')
        for member in spec['members']:
            url, proof_url = _url(member['source_url']), _url(member['evidence_url'])
            if not url or not proof_url or not member.get('evidence'):
                raise ValueError(f'missing source or method evidence in {protocol_id}')
            key = (member['source_id'], _text(member['raw_benchmark']), _text(member.get('condition')), url, spec['unit'])
            if key in index:
                raise ValueError(f'same report selector belongs to more than one protocol: {key}')
            index[key] = (spec, member)
    return index


@lru_cache(maxsize=1)
def configured_index():
    return protocol_index(json.loads(_PATH.read_text(encoding='utf-8')))


def verified_protocol(observation, index=None):
    """Match only the registered report, original row, conditions, and score unit."""
    if index is None:
        index = configured_index()
    try:
        url = _url(observation.get('source_url'))
    except ValueError:
        return None
    if not url:
        return None
    return index.get((observation.get('source_id'), _text(observation.get('raw_benchmark')),
                      _text(observation.get('condition')), url, observation.get('score_unit') or 'percent'))


def is_verified_row(name):
    return bool(re.search(r'\[Vendor report: verified-[a-z0-9-]+\]$', name))
