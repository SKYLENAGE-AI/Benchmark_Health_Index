"""Version-pinned aggregate scores published by Vals AI."""
from collections import Counter
import re

from bs4 import BeautifulSoup

from .vendor_reports import _fetch_text

PAGE = 'https://www.vals.ai/benchmarks/vals_index'
BENCHMARK = 'Vals Index v2.3'
BOARD_ID = 'vals_index_v2_3'
PROTOCOL = 'Vals AI published Vals Index v2.3 GDP-weighted aggregate accuracy'
_HEADERS = ['Rank', 'Model', 'Accuracy', 'Cost / Test', 'Tokens / Test', 'Duration / Test']
_VENDORS = {
    'openai': 'OpenAI', 'anthropic': 'Anthropic', 'google': 'Google', 'meta': 'Meta',
    'minimax': 'MiniMax', 'kimi': 'Moonshot', 'deepseek': 'DeepSeek', 'amazon': 'Amazon',
    'zai': 'Zhipu', 'mistralai': 'Mistral', 'thinkingmachines': 'Thinking Machines',
    'stepfun': 'StepFun', 'reflection': 'Reflection', 'inception': 'Inception',
    'baseten': 'NVIDIA',
}


def parse_vals_index(text):
    """Read the headline accuracy table only, never a component or cost table."""
    page = BeautifulSoup(text, 'html.parser')
    heading = page.find('h1')
    versions = {button.get_text(' ', strip=True) for button in page.select('button[aria-haspopup="listbox"]')
                if re.fullmatch(r'Version \d+(?:\.\d+)+', button.get_text(' ', strip=True))}
    if not heading or heading.get_text(' ', strip=True) != 'Vals Index' or versions != {'Version 2.3'}:
        raise ValueError('Vals AI page does not identify an active Vals Index v2.3')
    tables = []
    for table in page.find_all('table'):
        title = table.find_previous('h2')
        if (title and title.get_text(' ', strip=True) == 'Vals Index leaderboard'
                and [cell.get_text(' ', strip=True) for cell in table.select('thead th')] == _HEADERS):
            tables.append(table)
    if len(tables) != 1:
        raise ValueError('Expected exactly one Vals Index v2.3 aggregate Accuracy table')
    scores = []
    model_ids = []
    skipped = 0
    rows = tables[0].select('tbody > tr')
    for position, row in enumerate(rows, 1):
        cells = row.find_all(['td', 'th'], recursive=False)
        link = cells[1].find('a', href=True) if len(cells) == len(_HEADERS) else None
        model = link.get_text(' ', strip=True) if link else ''
        href = link['href'] if link else ''
        identity = re.fullmatch(r'/models/([a-z0-9-]+)_[A-Za-z0-9_.-]+', href)
        if not identity or not model or len(model) > 150:
            skipped += 1
            continue
        model_ids.append(href)
        raw = cells[2].get_text(' ', strip=True)
        if not re.fullmatch(r'\d{1,3}(?:\.\d+)?%', raw) or float(raw[:-1]) > 100:
            skipped += 1
            continue
        scores.append((href, dict(model=model, raw_model=model, score=float(raw[:-1]), published_value=raw,
                                  vendor=_VENDORS.get(identity[1], ''), protocol=PROTOCOL,
                                  locator=f'Vals Index leaderboard; body row={position}; model={href}; Accuracy')))
    duplicates = {key for key, count in Counter(model_ids).items() if count > 1}
    accepted = [score for key, score in scores if key not in duplicates]
    if len({item['model'].casefold() for item in accepted}) < 3:
        raise ValueError('Fewer than three verifiable Vals Index v2.3 model scores')
    return accepted, skipped + sum(key in duplicates for key, _ in scores)


def fetch_vals(timeout=7):
    spec = dict(id=BOARD_ID, name='Vals AI', benchmark=BENCHMARK, release='2.3', url=PAGE,
                metric='GDP-weighted aggregate accuracy (%)')
    try:
        scores, skipped = parse_vals_index(_fetch_text(PAGE, timeout))
    except (OSError, ValueError) as exc:
        return [dict(spec, status='offline', scores=[], error=f'{type(exc).__name__}: {exc}')]
    return [dict(spec, status='partial' if skipped else 'online', scores=scores,
                 error=f'{skipped} ambiguous or invalid leaderboard rows skipped' if skipped else None)]
