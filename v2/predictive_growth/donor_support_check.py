"""Independent forward-balance/manual-run checks for B6fh donor support."""
from collections import defaultdict
from .historical_bridge_certificate import require


def expected(source, guard=lambda: None):
    require(set(source) <= set('01()'), 'Source alphabet')
    balance = 0
    for c in source:
        balance += (c == '(') - (c == ')')
        require(balance >= 0, 'Nonnegative source balance')
    require(balance == 0, 'Balanced source')
    spans = []
    for start, char in enumerate(source):
        guard()
        if char != '(':
            continue
        depth = 1
        stop = start + 1
        while depth:
            require(stop < len(source), 'Group closes')
            depth += (source[stop] == '(') - (source[stop] == ')')
            stop += 1
        spans.append(('group', start, stop))
    start = 0
    while start < len(source):
        guard()
        if source[start] not in '01':
            start += 1
            continue
        stop = start + 1
        while stop < len(source) and source[stop] in '01':
            stop += 1
        spans.append(('run', start, stop))
        start = stop
    units = []
    for kind, start, stop in spans:
        word = source[start:stop]
        units.append(dict(kind=kind, start=start, stop=stop, word=word,
                          mask=''.join('*' if c in '01' else c for c in word),
                          length=len(word), ones=word.count('1')))
    require(sum(u['kind'] == 'group' for u in units) == source.count('('),
            'All matching groups covered')
    require(sum(u['length'] for u in units if u['kind'] == 'run') ==
            sum(c in '01' for c in source), 'All bits in maximal runs')
    grouped = defaultdict(list)
    for i, unit in enumerate(units):
        grouped[tuple(unit[k] for k in ('kind', 'mask', 'length'))].append(i)
    classes = []
    pairs = []
    for key, members in sorted(grouped.items()):
        word_members = defaultdict(list)
        for i in members:
            word_members[units[i]['word']].append(i)
        classes.append(dict(zip(('kind', 'mask', 'length'), key),
                            ones=None, members=members,
                            words=[dict(word=w, members=ids) for w, ids in sorted(word_members.items())]))
        for a, i in enumerate(members):
            for j in members[a+1:]:
                guard()
                left, right = units[i], units[j]
                if left['word'] != right['word'] and (left['stop'] <= right['start'] or right['stop'] <= left['start']):
                    pairs.append([i, j])
    pairs.sort()
    summary = dict(groups=sum(u['kind'] == 'group' for u in units),
                   runs=sum(u['kind'] == 'run' for u in units), classes=len(classes),
                   nontrivial_classes=sum(len(c['words']) > 1 for c in classes),
                   distinct_disjoint_pairs=len(pairs))
    return dict(units=units, classes=classes, pairs=pairs, summary=summary)


def verify(source, result, guard=lambda: None):
    reference = expected(source, guard)
    for key in ('units', 'classes', 'pairs'):
        require(result[key] == reference[key], 'Independent complete ' + key)
    for key, value in reference['summary'].items():
        require(result['summary'][key] == value, 'Independent summary ' + key)
    status = 'distinct_donors_found' if reference['summary']['nontrivial_classes'] else 'semantic_identity_only'
    require(result['summary']['status'] == status, 'Independent mobility gate status')
    return dict(status='passed', independent_parsers='forward-balance/manual-run',
                source_chars=len(source), **reference['summary'])


def fixtures():
    positive = expected('(01)(10)')
    require(positive['summary']['nontrivial_classes'] == 2 and len(positive['pairs']) == 2,
            'Distinct compatible group/run donors')
    repeated = expected('(01)(01)')
    require(repeated['summary']['nontrivial_classes'] == 0 and not repeated['pairs'],
            'Equal donors do not count as mobility')
    nested = expected('(0(01)1)')
    require([(u['start'], u['stop']) for u in nested['units'] if u['kind'] == 'group'] == [(0, 8), (2, 6)],
            'Nested complete groups')
    edges = expected('01(0)10')
    require([(u['start'], u['stop']) for u in edges['units'] if u['kind'] == 'run'] == [(0, 2), (3, 4), (5, 7)],
            'Both edge runs included')
    unequal = expected('(0)(1)')
    require(unequal['summary']['nontrivial_classes'] == 2 and len(unequal['pairs']) == 2,
            'Unequal site ones allowed with global literal inventory fixed')
    return dict(status='passed', checks=5)
