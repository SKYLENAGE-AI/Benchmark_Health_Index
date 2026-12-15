"""Export the main leaderboard's metadata review for a pinned generation."""
import argparse
import csv
from pathlib import Path

from . import benchmark_groups, bhi_service
from .benchmark_facts_catalog import load_count_review

NON_QUESTION_UNITS = {'task types', 'task categories', 'charts', 'pages', 'locales',
                      'language pairs', 'subjects', 'papers', 'questions per language', 'problems per language'}


def export(path, snapshot='latest_daily'):
    data = bhi_service.load_snapshot(snapshot)
    generation = data.directory.name
    items = bhi_service.get_rankings(generation)['items']
    evidence = bhi_service._benchmark_evidence(data.snapshot_id, directory=data.directory)
    boards = {row['benchmark']: row for row in evidence.get('official_boards', ()) if row.get('benchmark')}
    sources = {}
    for key in ('official_board_cells', 'live_board_cells'):
        for cell in evidence.get(key, ()):
            sources.setdefault(cell['benchmark'], set()).add(cell.get('source_id'))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['快照', '名次', '评测名称', '实际评分行', '题量状态', '数量', '单位', '适用范围', '出处'])
        for row in items:
            name = row['benchmark']
            facts = bhi_service._facts_with_board(name, benchmark_groups.family_key(name),
                                                 boards.get(name, {}).get('benchmark_metadata'), sources=sources.get(name, ()))
            review = facts.get('task_count_review') or {}
            count = facts['task_count'] or {}
            unit = count.get('unit')
            if not count:
                status = '已查来源，未确认题量' if review else '尚无对应题量'
            elif count.get('count_kind') == 'dataset_reference':
                status = '已复核：公开题库参考'
            elif unit in NON_QUESTION_UNITS:
                status = '其他规模（不能当总题数）'
            else:
                status = '已复核：对应评分行' if review else '已有题量记录（见适用范围）'
            writer.writerow([generation, row['rank'], row.get('display_benchmark') or benchmark_groups.display_name(name),
                             name, status, count.get('value'), unit,
                             count.get('scope') or review.get('scope', ''), count.get('source_url') or review.get('source_url', '')])
    return len(items)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--snapshot', default='latest_daily')
    args = parser.parse_args()
    print(f'{export(args.output, args.snapshot)} rows')
