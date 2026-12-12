"""Audit the current snapshot's display grouping: python -m web_app.audit_benchmark_groups."""
import argparse
import json
import re
from collections import defaultdict

from . import benchmark_groups, bhi_service


def audit(snapshot='latest_daily', *, table=None):
    data = bhi_service.load_snapshot(snapshot)
    if table is None:
        table = bhi_service.build_rankings_table(snapshot)
    visible, groups, _ = bhi_service._group_rankings(table, data.inclusion['Benchmark'])
    grouped = {key: list(items) for key, items in groups.items() if len(items) > 1}
    possible = defaultdict(dict)
    for name in visible['Benchmark']:
        spec = benchmark_groups.descriptor(name)
        if not spec:
            continue
        # Aggressive spelling check only for review, never for grouping. Keep
        # digits and all meaningful words so unrelated versions are not hidden.
        key = re.sub(r'[^\w+<>≤≥]|_', '', spec['label'].casefold())
        possible[key][spec['id']] = name
    return {'snapshot': data.snapshot_id, 'ranked_scoring_strategies': len(table),
            'visible_benchmarks': len(visible), 'groups': grouped,
            'possible_aliases_for_review': [list(items.values()) for items in possible.values() if len(items) > 1]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--snapshot', default='latest_daily')
    args = cli.parse_args()
    print(json.dumps(audit(args.snapshot), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()