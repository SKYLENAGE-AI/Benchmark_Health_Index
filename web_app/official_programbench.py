"""Public ProgramBench aggregate results (no benchmark tasks or artifacts)."""
import re

from .vendor_reports import _fetch_text, _HTMLTables

URL = "https://programbench.com/"


def parse_programbench(html):
    parser = _HTMLTables()
    parser.feed(html)
    for table in parser.tables:
        if not table:
            continue
        headers = table[0]
        columns = {key: next((i for i, label in enumerate(headers) if label.casefold().split(' ')[0] == key), None)
                   for key in ('model', 'agent', 'resolved', 'almost')}
        if None in columns.values():
            continue
        rows = {'resolved': [], 'almost': []}
        for row in table[1:]:
            if len(row) != len(headers) or row[columns['agent']].casefold() != 'mini-swe-agent':
                continue
            model = row[columns['model']].strip()
            if not model:
                continue
            for key in rows:
                value = row[columns[key]]
                if re.fullmatch(r'\d+(?:\.\d+)?%', value) and 0 <= float(value[:-1]) <= 100:
                    rows[key].append({'model': model, 'vendor': '', 'score': float(value[:-1])})
        return rows
    return {}


def fetch_programbench(timeout=8):
    error = None
    try:
        result = parse_programbench(_fetch_text(URL, timeout))
    except (OSError, EOFError, ValueError) as exc:
        result, error = {}, str(exc)
    return [dict(id=f'official_programbench_{key}', name=f'ProgramBench {label} · mini-SWE-agent',
                 url=URL, status='online' if result.get(key) else 'offline',
                 error=None if result.get(key) else error or 'no structured scores', metric=f'{label} rate (%)',
                 benchmark=f'ProgramBench ({label}; mini-SWE-agent)', scores=result.get(key, []))
            for key, label in (('resolved', 'Resolved'), ('almost', 'Almost'))]
