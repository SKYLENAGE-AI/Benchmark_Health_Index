"""Daily coordination, cache, and matrix application for independent boards."""
from __future__ import annotations

import json
import math
import re
from datetime import date, datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import pandas as pd

from . import catalog, vendor_reports
from .live_boards import ModelResolver
from .official_vals import BOARD_ID as VALS_BOARD_ID

SOURCE_ID = 'official_benchmark_boards'
SOURCES = (
    ('official_programbench', 'fetch_programbench'),
    ('official_bfcl', 'fetch_bfcl'),
    ('official_arc_prize', 'fetch_arc_prize'),
    ('official_arena', 'fetch_arena'),
    ('official_priority_boards', 'fetch_priority_boards'),
    ('official_secondary_boards', 'fetch_secondary_boards'),
    ('official_independent_orgs', 'fetch_independent_orgs'),
    ('official_china_eval', 'fetch_china_eval'),
    ('official_vals', 'fetch_vals'),
)


def _read(path):
    if path:
        try:
            value = json.loads(Path(path).read_text(encoding='utf-8'))
            if isinstance(value, dict):
                return value
        except (OSError, ValueError):
            pass
    return {}


def collect(cache_path, timeout=7, *, online=True):
    old = _read(cache_path)

    def fetch(spec):
        module, func = spec
        try:
            loader = getattr(import_module(f'.{module}', __package__), func)
            return loader(timeout=timeout, budget=18) if module == 'official_arena' else loader(timeout=timeout)
        except Exception as exc:  # one adapter cannot abort daily refresh
            return [{'id': module, 'name': module, 'status': 'offline', 'error': f'{type(exc).__name__}: {exc}', 'scores': []}]

    if not online:
        return [dict(row, status='cached') for row in old.values()]
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        batches = list(pool.map(fetch, SOURCES))
    updated = dict(old)
    output = []
    for board in (board for batch in batches for board in batch):
        key = board['id']
        if key == 'bfcl_v4':  # replaced by the leaderboard's first-party aggregate CSV
            continue
        if key == 'webdev':
            board = dict(board, benchmark='Code Arena (WebDev)(no limited)', name='Code Arena (WebDev)')
        if board.get('status') in {'online', 'live', 'ok', 'partial'} and board.get('scores'):
            board = dict(board, status='partial' if board['status'] == 'partial' else 'online',
                         observed_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
            if board['status'] == 'online' or key not in old or old[key]['status'] == 'partial':
                updated[key] = board
            else:
                board = dict(old[key], status='cached', error=board.get('error'))
        elif key in old and old[key].get('scores'):
            board = dict(old[key], status='cached', error=board.get('error'))
        output.append(board)
    seen = {row['id'] for row in output}
    output.extend(dict(row, status='cached') for key, row in old.items() if key not in seen)
    if cache_path and updated != old:
        vendor_reports.write_json(Path(cache_path), updated)
    return output


def protected_names(cache_path):
    return {b['benchmark'] for b in _expand_protocols(_read(cache_path).values()) if b.get('benchmark')}


def _expand_protocols(boards):
    for board in boards:
        key = board['id']
        if key not in {'livecodebench', 'livebench', 'helm_capabilities'} or not board.get('scores'):
            yield board
            continue
        groups = {}
        for obs in board['scores']:
            version, metric, protocol = obs['version'], obs['metric'], obs['protocol']
            if key == 'livecodebench':
                name = 'LiveCodeBench (official; ' + version.removeprefix('lc-').replace('_', ' to ') + ')'
            elif key == 'livebench':
                suite = obs.get('suite') or obs.get('category') or 'unspecified'
                name = f'LiveBench ({version}; {suite}; {metric})'
            else:
                name = f'HELM Capabilities ({version}; {metric})'
                # HELM incorporates the model id in its per-run protocol;
                # keep all other settings before grouping a comparable suite.
                rest = protocol.partition('|run=')[2]
                settings = re.sub(r'(^|[:,])model=[^,]*', '', rest).strip(',')
                if settings:
                    name = name[:-1] + f'; {settings})'
            groups.setdefault((name, metric), []).append(obs)
        for i, ((name, metric), observations) in enumerate(sorted(groups.items()), 1):
            yield dict(board, id=f'{key}:{i}', benchmark=name, name=name, metric=metric, scores=observations)


def _release_date(value):
    try:
        return date.fromisoformat(str(value)).isoformat()
    except ValueError:
        return ''


def apply(frame, boards, *, evidence_cells=None):
    """Install observed scores, replacing any synthetic cells in the target row."""
    frame = frame.copy()
    split = frame.columns.get_loc('GitHub')
    columns = list(frame.columns[1:split])
    metadata = set(frame.columns) - set(columns)
    resolver = ModelResolver(columns)
    # For Vals, only equate spelling (case, spaces and hyphens). Generic
    # aliases can collapse distinct published entries (e.g. Inkling Small).
    exact_columns = {}
    for column in columns:
        exact_columns.setdefault(vendor_reports._model_identity(column), []).append(column)
    installed, origins_by_row, model_specs, summaries = {}, {}, {}, []
    for board in _expand_protocols(boards):
        name = board.get('benchmark')
        scores, conflicts, priorities, origins = {}, set(), {}, {}
        ambiguous_models = set()
        for obs in board.get('scores', []) if name else []:
            raw = str(obs.get('model') or '').strip()
            if not raw or len(raw) > 150:
                continue
            base_model, labelled_effort, _ = vendor_reports._model_effort(raw)
            canonical = resolver.canonical(base_model)
            if board['id'] == VALS_BOARD_ID:
                matches = exact_columns.get(vendor_reports._model_identity(base_model), ())
                if len(matches) > 1:
                    ambiguous_models.add(base_model)
                    continue  # ambiguous matrix identity; keep out of the score panel
                model = matches[0] if matches else base_model
            else:
                model = resolver.resolve(base_model) or base_model
            if obs.get('entry_type'):
                # Official agent submissions are not interchangeable with
                # base model scores in a model-level BHI matrix.
                continue
            if model in metadata:
                continue
            try:
                score = float(obs['score'])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(score) or score < 0 or (score > 100 and '(no limited)' not in name):
                continue
            effort = vendor_reports._effort_key(str(obs.get('effort') or labelled_effort))
            priority = vendor_reports._EFFORT_ORDER.get(effort, -1)
            if model in priorities and priority < priorities[model]:
                continue
            if priority > priorities.get(model, -2):
                conflicts.discard(model)
            elif model in scores and scores[model] != score:
                conflicts.add(model)
            priorities[model] = priority
            scores[model] = score
            origins[model] = obs
            model_specs.setdefault(model, (obs.get('vendor') or (canonical.vendor if canonical else ''),
                                           _release_date(canonical.release_date if canonical else obs.get('release_date'))))
        for model in conflicts:
            scores.pop(model, None)
        status = board.get('status', 'offline')
        if scores:
            installed[name] = scores
            origins_by_row[name] = (board, origins)
        summary = {k: board[k] for k in ('id', 'name', 'url', 'data_url', 'error', 'metric', 'benchmark', 'release', 'details', 'benchmark_metadata', 'display_label') if k in board}
        summary.update(status=status, records=len(board.get('scores', [])), valid_models=len(scores),
                       conflicting_models=len(conflicts))
        if ambiguous_models:
            summary['details'] = '模型列身份存在歧义，暂不参与计分：' + '、'.join(sorted(ambiguous_models))
        entries = [obs for obs in board.get('scores', []) if obs.get('entry_type')]
        if entries:
            summary['coverage_note'] = '官方公布的是代理或运行配置，未混入基础模型榜单。'
            summary['system_entries'] = len(entries)
            summary['system_results'] = [{k: obs[k] for k in ('model', 'vendor', 'score', 'version', 'protocol', 'locator') if k in obs}
                                         for obs in entries]
        summaries.append(summary)
    added = sorted({m for scores in installed.values() for m in scores} - set(columns))
    if added:
        block = pd.DataFrame('', index=frame.index, columns=added)
        for model in added:
            vendor, released = model_specs[model]
            block.loc[frame['Benchmark'] == 'Vendor', model] = vendor
            block.loc[frame['Benchmark'] == 'Release Date', model] = released
        frame = pd.concat([frame.iloc[:, :split], block, frame.iloc[:, split:]], axis=1)
    model_columns = columns + added
    created = []
    for name, scores in installed.items():
        match = frame.index[frame['Benchmark'] == name]
        if not len(match):
            row = dict.fromkeys(frame.columns, '')
            row.update(Benchmark=name, Category=catalog.infer_category(name))
            frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
            match = frame.index[-1:]
            created.append(name)
        frame.loc[match, model_columns] = ''
        for model, score in scores.items():
            value = score if '(no limited)' in name else score / 100
            written = f'{value:.15f}'.rstrip('0').rstrip('.')
            frame.loc[match, model] = written
            if evidence_cells is not None:
                board, origins = origins_by_row[name]
                origin = origins[model]
                evidence_cells.append(dict(benchmark=name, model_column=model, value_written=written,
                    score=score, raw_score=origin.get('published_value', score), raw_model=origin.get('raw_model') or origin.get('model'),
                    source_id=board['id'], publisher=board.get('name'), source_url=board.get('data_url') or board.get('url'),
                    locator=origin.get('locator'), observed_at=origin.get('observed_at') or board.get('observed_at'),
                    source_status=board.get('status'), protocol=origin.get('protocol') or name, status='accepted',
                    source_metadata=origin.get('source_metadata')))
    return frame, summaries, created, added