"""Explicit coverage checks for the daily measured ranking, not fetch health."""
CORE = {
    'Code Arena': ('Code Arena (WebDev)(no limited)',),
    'Terminal-Bench 4.1': ('Terminal-Bench 4.1',),
    'ProgramBench': ('ProgramBench (Resolved; mini-SWE-agent)',),
    'SWE-bench Verified': ('SWE-bench Verified official harness submission (percent resolved, report-best run per model)',),
}


def assess(inclusion, ledger, *, core=None, source_results=()):
    core = CORE if core is None else core
    rows = {i['Benchmark']: i for i in inclusion.to_dict('records')}
    observed = {}
    for cell in ledger['cells']:
        if cell.get('observed'):
            observed.setdefault(cell['row'], set()).add(cell['model_column'])
    coverage = []
    for label, protocols in core.items():
        candidates = [name for name in protocols if name in rows]
        ranked = [name for name in candidates if rows[name]['Included_In_Final']]
        state = 'ranked' if ranked else 'not_ranked' if candidates else 'missing'
        coverage.append(dict(benchmark=label, status=state, rows=candidates,
                             models=max((len(observed.get(name, ())) for name in candidates), default=0)))
    invalid = [name for name, row in rows.items() if row['Included_In_Final'] and
               len(observed.get(name, ())) < int(row['Impact_Evaluated_Count'])]
    if invalid:
        raise ValueError(f'Ranked rows without complete observed cell coverage: {invalid[:10]}')
    sources = [{key: item.get(key) for key in ('id', 'name', 'benchmark', 'status', 'ranked', 'valid_models', 'coverage_reason')}
               for item in source_results]
    return {'complete': all(row['status'] == 'ranked' for row in coverage), 'core_benchmarks': coverage,
            'source_results': sources}
