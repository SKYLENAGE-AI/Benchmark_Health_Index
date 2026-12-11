"""Track first ranked appearances independently of rank-delta comparisons."""
import csv
from datetime import date
from functools import lru_cache
from pathlib import Path
import re

from .benchmark_groups import family_key

NEW_BADGE_DAYS = 7


def rank_history_key(name):
    """Recognize verified old spellings for badges without changing grouping."""
    identity = family_key(name)
    fixed = {
        "humanity's last exam w/ tool": "humanity's last exam",
        'terminal bench 2.0 terminus': 'terminal bench 2.0',
        'terminal bench 2': 'terminal bench 2.0',
    }
    if identity in fixed:
        return fixed[identity]
    if m := re.fullmatch(r'aime\s?(2[0-9])', identity):
        return f'aime 20{m[1]}'
    if m := re.fullmatch(r'hmmt (feb|nov) (2[0-9])', identity):
        return f'hmmt {m[1]} 20{m[2]}'
    return identity


@lru_cache(maxsize=64)
def _read_families(path: Path, _mtime_ns: int):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return frozenset(rank_history_key(row['Benchmark']) for row in csv.DictReader(stream) if row.get('Benchmark'))


def ranked_families(path: Path):
    return _read_families(path, path.stat().st_mtime_ns)


def collect_first_ranked(known_history, ordered_daily):
    """The initial daily publication is a baseline, not proof every row is new.

    known_history holds older snapshots with a date; ordered_daily holds (date,
    families) in publication order. Existing and re-entering families keep their
    first date. only_verified_first holds firsts observed after a daily baseline.
    """
    first = {}
    confirmed = set()
    for day, names in sorted(known_history, key=lambda data: data[0]):
        for name in names:
            first.setdefault(name, day)
    for i, (day, names) in enumerate(ordered_daily):
        for name in names:
            if name not in first or day < first[name]:
                first[name] = day
                if i > 0:
                    confirmed.add(name)
    return first, confirmed


def is_recent_ranked(first: date | None, *, as_of: date) -> bool:
    return first is not None and 0 <= (as_of - first).days < NEW_BADGE_DAYS
