"""The Berkeley leaderboard's published aggregate CSV, split by call mode."""
import csv
import io
import re

from .vendor_reports import _fetch_text

URL = 'https://gorilla.cs.berkeley.edu/data_overall.csv'
PAGE = 'https://gorilla.cs.berkeley.edu/leaderboard.html'


def parse_bfcl(text):
    table = csv.DictReader(io.StringIO(text))
    if not {'Model', 'Overall Acc', 'Organization'} <= set(table.fieldnames or []):
        raise ValueError('BFCL aggregate CSV schema changed')
    out = {'FC': [], 'Prompt': []}
    for row in table:
        match = re.fullmatch(r'(.+?)\s+\((FC|Prompt)(?:\s+thinking)?\)', row['Model'].strip(), re.I)
        raw = row['Overall Acc'].strip()
        if not match or not re.fullmatch(r'\d+(?:\.\d+)?%', raw) or not 0 <= float(raw[:-1]) <= 100:
            continue
        mode = 'FC' if match[2].casefold() == 'fc' else 'Prompt'
        out[mode].append(dict(model=match[1], vendor=row['Organization'], score=float(raw[:-1]),
                              effort='thinking' if 'thinking)' in row['Model'].casefold() else ''))
    return out


def fetch_bfcl(timeout=7):
    error = None
    try:
        scores = parse_bfcl(_fetch_text(URL, timeout))
    except (OSError, EOFError, ValueError) as exc:
        error, scores = str(exc), {}
    return [dict(id=f'official_bfcl_v4_{mode.lower()}', name=f'BFCL V4 · {mode}', benchmark=f'BFCL v4 (Overall; {mode})',
                 url=PAGE, data_url=URL, status='online' if scores.get(mode) else 'offline',
                 error=None if scores.get(mode) else error or 'no valid aggregate rows',
                 metric='Overall Accuracy (%) · ' + ('native function calling' if mode == 'FC' else 'prompt-based calling'),
                 scores=scores.get(mode, [])) for mode in ('FC', 'Prompt')]
