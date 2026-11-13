"""B6fl independent structural selection verification; no proof outcomes used."""
from itertools import product


def need(value, message):
    if not value:
        raise AssertionError('B6fl selection checker: '+message)


def verify_selection(summary, sources, records, selection, guard=lambda: None):
    rows = [row for row in summary['cases'] if row['kind'] == 'sweep']
    by_name = {row['case']: row for row in rows}
    grid = list(product((4, 5, 6), (0, 1), (8, 16, 32, 64), (1, 2, 4)))
    names = {f'n{n:02d}_o{mode}_i{inner:02d}_v{overlap:02d}'
             for n, mode, inner, overlap in grid}
    need(len(rows) == len(by_name) == 72 and set(by_name) == set(records) == names,
         'complete unique sweep grid')
    eligibility, candidates = [], {}
    for n, mode, inner, overlap in grid:
        guard()
        name = f'n{n:02d}_o{mode}_i{inner:02d}_v{overlap:02d}'
        row, record = by_name[name], records[name]
        geometry = dict(outer=64 if mode else len(sources[n])+1,
                        inner=inner, overlap=overlap)
        need(row['n'] == n and row['geometry'] == record['geometry'] == geometry,
             'sweep geometry and depth')
        # Explicit stack avoids sharing the producer balance routine.
        stack, underflow = [], False
        for char in record['actual']:
            need(char in '01()', 'word alphabet')
            if char == '(':
                stack.append(char)
            elif char == ')':
                if stack:
                    stack.pop()
                else:
                    underflow = True
        balanced = not stack and not underflow
        need(type(row['output_balanced']) is bool and row['output_balanced'] == balanced,
             'saved balance flag')
        item = dict(case=name, n=n, mode=mode, geometry=geometry, balanced=balanced)
        eligibility.append(item)
        if balanced:
            candidates.setdefault((n, mode), []).append((inner, overlap, item))
    strata, selected, missing = [], [], []
    for n, mode in product((4, 5, 6), (0, 1)):
        ranked = sorted(candidates.get((n, mode), []), key=lambda item: item[:2])
        chosen = ranked[0][2] if ranked else None
        strata.append(dict(n=n, mode=mode, eligible=[item[2]['case'] for item in ranked],
                           selected=chosen['case'] if chosen else None))
        if chosen:
            selected.append(chosen)
        else:
            missing.append(dict(n=n, mode=mode))
    expected = dict(rule='min_inner_then_overlap_per_depth_outer', eligibility=eligibility,
                    strata=strata, selected=selected, missing=missing,
                    coverage=dict(sweeps=72, balanced=sum(row['balanced'] for row in eligibility),
                                  selected=len(selected)))
    need(selection == expected, 'full selection artifact')
    return expected
