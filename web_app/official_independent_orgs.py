"""Public aggregate scores from independent benchmark maintainers."""
from collections import defaultdict
import csv
import io
import math
import re

from .vendor_reports import _fetch_text, _model_effort

EPOCH_INTROS = {
    'FrontierMath': 'Epoch AI 的高难度原创数学评测；不同题集、难度和任务版本分别记分。',
    'GPQA Diamond': '研究生水平的高难度科学问答；本行是 Epoch AI 运行的明确版本。',
    'SimpleQA Verified': '简短事实问答，测试模型能否给出可核验答案；本行是 Epoch AI 的固定任务版本。',
}

EVALPLUS_PAGE = 'https://evalplus.github.io/leaderboard.html'
EVALPLUS_DATA = 'https://raw.githubusercontent.com/evalplus/evalplus.github.io/main/results.json'
EPOCH_DATA = 'https://epoch.ai/data/benchmarks.csv'
EPOCH_TASKS = {
    ('FrontierMath-Tiers-1-3-v2-Private', '2.0.0'): ('FrontierMath Tier 1-3 (v2)', 'https://epoch.ai/benchmarks/frontiermath-tiers-1-3-v2'),
    ('FrontierMath-Tier-4-v2-Private', '2.0.0'): ('FrontierMath Tier 4 (v2)', 'https://epoch.ai/frontiermath/tiers-1-4'),
    ('FrontierMath-Tier-4-v2-Private', '2.1.0'): ('FrontierMath Tier 4 (v2.1)', 'https://epoch.ai/frontiermath/tiers-1-4'),
    ('GPQA diamond', '1.0.11'): ('GPQA Diamond', 'https://epoch.ai/benchmarks/gpqa-diamond'),
    ('SimpleQA Verified', '1.2.0'): ('SimpleQA Verified', 'https://epoch.ai/benchmarks/simpleqa-verified'),
}


def score(value, maximum):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) and 0 <= value <= maximum else None


def board(key, org, label, page, data_url, metric, observations):
    return {'id': key, 'name': org, 'benchmark': label, 'url': page, 'data_url': data_url,
            'metric': metric, 'status': 'online' if observations else 'offline', 'scores': observations,
            'error': None if observations else 'No verified aggregate score rows'}


def parse_epoch(text):
    rows = csv.DictReader(io.StringIO(text))
    required = {'task', 'task version', 'Status', 'mean_score', 'Model', 'id_runs', 'Unique display name'}
    if not required.issubset(rows.fieldnames or ()):
        raise ValueError('unexpected Epoch CSV columns')
    data = defaultdict(list)
    for row in rows:
        key = (row['task'], row['task version'])
        if key not in EPOCH_TASKS or row['Status'] != 'Success' or row.get('Manual evaluation'):
            continue
        value = score(row['mean_score'], 1)
        base = row['Model'].strip()
        profile = row['Unique display name'].strip() or base
        if value is None or not base or not row['id_runs']:
            continue
        id_label, effort, fallback = _model_effort(profile)
        # Use a recognized reasoning profile, but never turn provider routes,
        # quantization, or fallback configurations into extra base models.
        if fallback or re.search(r'(?i)\([^)]*(?:fallback|gguf|together|\d+k thinking|no thinking|preview|,)[^)]*\)', profile):
            continue
        if id_label.casefold().replace(' ', '').replace('-', '') != base.casefold().replace(' ', '').replace('-', ''):
            continue
        data[key].append(dict(model=base, raw_model=profile, effort=effort, score=value * 100, published_value=value,
                         vendor=row.get('Organization'), release_date=row.get('Version release date'),
                         locator=f'CSV id_runs={row["id_runs"]}; mean_score; model={row.get("model", "")}',
                         protocol=f'Epoch automated run; {key[0]}; task version {key[1]}; published mean_score'))
    return [dict(board('epoch_' + re.sub(r'[^a-z0-9]+', '_', f'{task}-{version}'.lower()), 'Epoch AI',
                       f'{label} (Epoch AI; task v{version}; mean score)', page, EPOCH_DATA,
                       'Published mean score (% of maximum)', data[(task, version)]),
                 release=version,
                 benchmark_metadata={'description': EPOCH_INTROS['FrontierMath' if label.startswith('FrontierMath') else label],
                                     'source_url': page})
            for (task, version), (label, page) in EPOCH_TASKS.items()]


def fetch_independent_orgs(timeout=7):
    try:
        epoch = parse_epoch(_fetch_text(EPOCH_DATA, timeout))
    except (OSError, ValueError, TypeError) as exc:
        # Keep per-strategy keys so the central cache can distinguish outages.
        empty = parse_epoch('task,task version,Status,mean_score,Model,id_runs,Unique display name\n')
        epoch = [dict(row, error=f'{type(exc).__name__}: {exc}') for row in empty]
    return epoch + [
        {'id': 'evalplus_catalog', 'name': 'EvalPlus · 已归档榜单', 'url': EVALPLUS_PAGE, 'data_url': EVALPLUS_DATA,
         'status': 'metadata_only', 'scores': [], 'details': '公开成绩表长期未更新，保留资料入口，不计入每日实测排名。'},
    ]
