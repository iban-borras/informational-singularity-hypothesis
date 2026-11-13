"""B6h independent literal P/H and assignment replay. Standard library only.

No imports of the B6h executor, compressed producer, or graph implementation.
The old independent interval reader and literal ancestry formats are reused.
"""
from collections import Counter
from copy import deepcopy
from itertools import permutations

from . import interval_provenance_oracle as codec
from . import ordered_provenance_oracle as literal


NAMES = ('source', 'copy1', 'copy2', 'P1', 'P2', 'H', 'PH', 'HP', 'recipe')


def require(ok, why):
    if not ok:
        raise ValueError('B6h literal oracle: '+why)


def mask(text):
    return ''.join('*' if c in '01' else c for c in text)


def expected_assignments(case):
    masks = list(map(mask, case['modules']))
    return [list(p) for p in permutations(range(len(masks))) if all(masks[i] == masks[p[i]] for i in range(len(p)))]


def assigned_source(case, assignment):
    require(all(type(i) is int for i in assignment) and assignment in expected_assignments(case), 'incompatible assignment')
    mods, separators = case['modules'], case['separators']
    original = ''.join(a+b for a, b in zip(separators, mods))+separators[-1]
    positions, pos = [], len(separators[0])
    for i, module in enumerate(mods):
        positions.append(pos)
        pos += len(module)+len(separators[i+1])
    target, ledger = separators[0], []
    for slot, module_id in enumerate(assignment):
        word, a, b = mods[module_id], positions[module_id], len(target)
        ledger.append(dict(slot=slot, original_module=module_id,
            original_chars=[a, a+len(word)], assigned_chars=[b, b+len(word)],
            original_bits=[sum(c in '01' for c in original[:a]), sum(c in '01' for c in original[:a+len(word)])],
            assigned_bits=[sum(c in '01' for c in target), sum(c in '01' for c in target+word)]))
        target += word+separators[slot+1]
    return target, ledger


def observation(text):
    bits = ''.join(filter(lambda c: c in '01', text))
    words = {}
    for k in range(1, 6):
        counts = Counter()
        for stop in range(k, len(bits)+1):
            counts[bits[stop-k:stop]] += 1
        words[str(k)] = dict(counts)
    return dict(chars=len(text), bits=len(bits), ones=sum(c == '1' for c in bits),
        adjacent_changes=sum(bits[i-1] != bits[i] for i in range(1, len(bits))), bit_words=words,
        width2_tiles=[bits[i:min(i+2, len(bits))] for i in range(0, len(bits), 2)])


def expected(case, assignment):
    text, ledger = assigned_source(case, assignment)
    origin = 'synthetic/B6h/'+case['name']+'/'+'-'.join(str(i) for i in assignment)
    source = literal.source(text, origin)
    first = literal.prune(source, 'P1')
    second = literal.prune(first, 'P2')
    h, hd = literal.hybrid(source, case['geometry'], 'H')
    ph = literal.prune(h, 'PH')
    hp, hpd = literal.hybrid(first, case['geometry'], 'HP')
    words = dict(source=source, copy1=source, copy2=source, P1=first, P2=second,
                 H=h, PH=ph, HP=hp,
                 recipe=source+[dict(kind='literal', symbol='0', role='fixed/zero')]+source+first+h)
    return words, dict(H=hd, HP=hpd), ledger, origin


def verify_record(case, r, guard=lambda: None):
    require(set(r) == {'assignment', 'origin', 'module_ledger', 'views', 'texts', 'masks', 'dispatch',
                       'observations', 'certificates', 'codec', 'provenance_boundary'}, 'record schema')
    require(set(r['views']) == set(NAMES), 'complete recipe views')
    require(r['views']['copy1'] == r['views']['copy2'] == r['views']['source'], 'independent copy image')
    words, dispatch, ledger, origin = expected(case, r['assignment'])
    require(r['origin'] == origin and r['module_ledger'] == ledger, 'original/assigned module provenance')
    require(r['dispatch'] == dispatch, 'H structural-character dispatch')
    require(r['provenance_boundary'] == 'intervened-synthetic-root; module assignment ledger maps original positions',
            'provenance boundary')
    reader = codec.Reader(r['codec'].encode('ascii'))
    require(reader.value['roots'] == [r['views'][n] for n in NAMES], 'recipe roots')
    require(sum(v['kind'] == 'source' for v in reader.value['views']) == 1, 'shared single intervened root')
    for name in NAMES:
        guard()
        text = ''.join(t['symbol'] for t in words[name])
        require(len(text) <= 32768, 'literal output ceiling')
        require(r['texts'][name] == text and r['masks'][name] == mask(text), 'complete output/mask '+name)
        require(r['observations'][name] == observation(text), 'reobserved activity '+name)
        view, cert = r['views'][name], r['certificates'][name]
        require(cert['query_chars'] == [0, len(text)] and
                cert['query_bits'] == [0, sum(c in '01' for c in text)], 'complete certificate domain')
        require(literal.expand_atoms(cert['atoms']) == words[name] == reader.word(view),
                'complete ordered ancestry '+name)
        def count(rows):
            return sum(1+count(row.get('parents', [])) for row in rows)
        require(cert['emitted_rows'] == count(cert['atoms']), 'certificate accounting')
    return dict(status='verified', views=len(NAMES))


def verify_case(case, records, summary, guard=lambda: None):
    assignments = expected_assignments(case)
    actual = [r['assignment'] for r in records]
    require(sorted(actual) == sorted(assignments) and actual[0] == list(range(len(case['modules']))),
            'complete labelled assignment domain; no duplicate removal')
    for r in records:
        verify_record(case, r, guard)
    first = records[0]
    require(all(r['masks'] == first['masks'] and r['dispatch'] == first['dispatch'] for r in records),
            'same-mask dispatch invariance')
    diversity = {name: len({r['texts'][name] for r in records}) for name in NAMES}
    status = 'immobile' if len(records) == 1 else 'flat' if max(diversity.values()) == 1 else 'active'
    require(case['expected'] == 'capability-only' or status == case['expected'], 'activity/flat/immobile requirement')
    if case['expected'] == 'active':
        for name in ('P1', 'H'):
            require(diversity[name] > 1 and min(r['observations'][name]['adjacent_changes'] for r in records)
                    < max(r['observations'][name]['adjacent_changes'] for r in records),
                    'nontrivial P/H output and observable activity')
    result = dict(name=case['name'], declared_assignments=len(records), status=status, distinct_texts=diversity,
        ones_ranges={name: [min(r['observations'][name]['ones'] for r in records),
                           max(r['observations'][name]['ones'] for r in records)] for name in NAMES},
        bit_length_ranges={name: [min(r['observations'][name]['bits'] for r in records),
                                 max(r['observations'][name]['bits'] for r in records)] for name in NAMES},
        adjacent_change_ranges={name: [min(r['observations'][name]['adjacent_changes'] for r in records),
                                      max(r['observations'][name]['adjacent_changes'] for r in records)] for name in NAMES},
        source_chars=len(first['texts']['source']))
    require(result == summary, 'capability summary')
    lookup = {tuple(r['assignment']): r['texts']['source'] for r in records}
    for a in assignments:
        inverse = [a.index(i) for i in range(len(a))]
        require([a[i] for i in inverse] == list(range(len(a))), 'source-assignment inverse')
        for b in assignments:
            composed = [a[i] for i in b]
            require(tuple(composed) in lookup and assigned_source(case, composed)[0] == lookup[tuple(composed)],
                    'source-assignment composition')
    return dict(name=case['name'], assignments=len(records), views=len(records)*len(NAMES),
                group_compositions=len(assignments)**2, status=status)


def shifted_grid_witness():
    n, width = 8, 2
    spans = [(a, a+width) for a in range(0, n, width)]
    for offset in (0, n+1):
        a = ((offset+width-1)//width)*width
        while a+width <= offset+n:
            spans.append((a-offset, a+width-offset))
            a += width
    graph = {i: {j for j, (x, y) in enumerate(spans) if max(a, x) < min(b, y)}
             for i, (a, b) in enumerate(spans)}
    unseen, sizes = set(graph), []
    while unseen:
        todo, reached = [min(unseen)], set()
        while todo:
            i = todo.pop()
            if i not in reached:
                reached.add(i)
                todo.extend(graph[i]-reached)
        unseen.difference_update(reached)
        sizes.append(len(reached))
    return dict(width_bits=width, source_bits=n, copy_offsets=[0, n+1],
        copied_interval_occurrences=[list(p) for p in spans], ancestor_components=len(sizes),
        component_sizes=sorted(sizes), old_rigid_action_distinct_maps=1)


def tamper_checks(cases, rows, guard=lambda: None):
    witness, split = next(c for c in cases if c['name'] == 'witness'), next(c for c in cases if c['name'] == 'split-classes')
    baseline = rows['witness'][0]
    changed = next(r for r in rows['witness'] if r['texts']['P1'] == '0101')
    attacks = []
    r = deepcopy(changed)
    r['views']['copy2'] = r['views']['P1']
    attacks.append(('independent-copy-image', witness, r))
    r = deepcopy(changed)
    r['texts']['P1'] = baseline['texts']['P1']
    attacks.append(('stale-P-output', witness, r))
    r = deepcopy(baseline)
    r['dispatch']['H'][0][4] = sum(c in '01' for c in r['texts']['source'][:r['dispatch']['H'][0][4]])
    attacks.append(('H-bits-instead-of-characters', witness, r))
    r = deepcopy(rows['split-classes'][0])
    r['assignment'] = [2, 1, 0, 3]
    attacks.append(('unequal-syntax-mask', split, r))
    r = deepcopy(baseline)
    r['module_ledger'][1]['original_chars'] = r['module_ledger'][0]['original_chars']
    attacks.append(('duplicate-content-origin-confusion', witness, r))
    r = deepcopy(baseline)
    r['certificates']['P1']['atoms'][0]['parents'].reverse()
    attacks.append(('reversed-collapse-parents', witness, r))
    results = []
    for name, case, damaged in attacks:
        try:
            verify_record(case, damaged, guard)
        except ValueError:
            results.append(dict(name=name, rejected=True))
        else:
            raise ValueError('B6h tamper was accepted: '+name)
    return results
