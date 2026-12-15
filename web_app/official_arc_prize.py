"""Official ARC Prize model-level aggregate percentages, by protocol."""
import html
import json
import re

from .vendor_reports import _fetch_text, _HTMLTables

URL = 'https://arcprize.org/leaderboard'
MODES = {'standard': 'Standard', 'adapter': 'Provider adapter'}


def parse_arc(text):
    matches = list(re.finditer(r'<div data-model-key="([^"]+)"', text))
    # Public model blocks have an explicit (provider, model, date) identifier;
    # unkeyed competition/system rows must not be treated as models.
    results = {key: [] for key in MODES}
    for i, match in enumerate(matches):
        try:
            vendor, model, _date = json.loads(html.unescape(match[1]))
        except (ValueError, TypeError):
            continue
        if not all(isinstance(v, str) and v for v in (vendor, model)) or vendor.startswith('ARC Prize'):
            continue
        parser = _HTMLTables()
        parser.feed(text[match.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)])
        for table in parser.tables:
            if len(table) < 2:
                continue
            for key, label in MODES.items():
                header = 'ARC-AGI-3 · ' + label
                if header not in table[0]:
                    continue
                col = table[0].index(header)
                # The official rendered configuration is the first row in each
                # block, not a maximum assembled from alternative runs.
                row = table[1]
                if col < len(row) and re.fullmatch(r'\d+(?:\.\d+)?%', row[col]):
                    score = float(row[col][:-1])
                    if 0 <= score <= 100:
                        results[key].append(dict(model=model, vendor=vendor, score=score))
            break
    return results


def fetch_arc_prize(timeout=7):
    error = None
    try:
        scores = parse_arc(_fetch_text(URL, timeout))
    except (OSError, EOFError, ValueError) as exc:
        scores, error = {}, str(exc)
    return [dict(id=f'official_arc_agi_3_{key}', name=f'ARC-AGI-3 · {label}', benchmark=f'ARC-AGI-3 ({label})',
                 url=URL, status='online' if scores.get(key) else 'offline',
                 error=None if scores.get(key) else error or 'no model-level results',
                 metric=f'Task score (%) · {label}', scores=scores.get(key, [])) for key, label in MODES.items()]
