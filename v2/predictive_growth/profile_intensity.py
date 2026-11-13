"""B6bc: bounded subtree permutations and exact protected-inventory accounting."""
from bisect import bisect_right
from collections import Counter
import hashlib
import json
import random

from .matched_global_passes import counts, digest, LEAF, literal_prune
from .historical_bridge_certificate import require
from .profile_policy_robustness import rational

WIDTH = 1 << 20
SEEDS = (611080, 611081, 611082)
DOSES = ((1, 1000), (1, 100), (1, 20))


def forest(text, guard=lambda: None):
    require(len(text) <= WIDTH and not set(text)-set('01()'), 'Bounded literal alphabet')
    groups, stack = {}, []
    for pos, char in enumerate(text):
        if pos % 8192 == 0: guard()
        if char == '(':
            require(len(groups) < 400000, 'Parsed open ceiling')
            groups[pos] = dict(start=pos, stop=None, parent=stack[-1] if stack else None,
                               children=[], bits=0, ones=0, rank=None, W=None, Z=None, value=None)
            stack.append(pos)
        elif char == ')' and stack:
            item = groups[stack.pop()]; item['stop'] = pos+1
            children = [groups[i] for i in item['children']]
            w = item['bits']+len(children)
            if w and all(c['rank'] is not None for c in children):
                q = item['ones']+sum(c['value'] for c in children)
                item.update(rank=1+max((c['rank'] for c in children), default=0),
                            W=w, Z=q-int(q == w), value=int(q == w))
            if stack: groups[stack[-1]]['children'].append(item['start'])
        elif char in '01' and stack:
            groups[stack[-1]]['bits'] += 1
            groups[stack[-1]]['ones'] += int(char)
    return groups


def ancestors(groups, selected):
    result = set()
    for key in selected:
        parent = groups[key]['parent']
        while parent is not None:
            if groups[parent]['rank'] is not None: result.add(parent)
            parent = groups[parent]['parent']
    return sorted(result)


def plan(text, groups, doses=DOSES):
    pool = {1: [], 2: []}; cursor = 0
    for key, g in groups.items():
        if key >= cursor and g['rank'] in pool and g['stop']-key <= 512:
            pool[g['rank']].append(key); cursor = g['stop']
    for rank, keys in pool.items():
        keys.sort(key=lambda key: (hashlib.sha256(f'B6bc-v1:{rank}:{key}'.encode('ascii')).digest(), key))
    units = list(zip(pool[1], pool[2])); selected = []; mass = 0; cohorts = []; used = 0
    for index, (numerator, denominator) in enumerate(doses):
        while mass*denominator < len(text)*numerator and used < len(units):
            unit = units[used]; used += 1; selected.extend(unit)
            mass += sum(groups[k]['stop']-k for k in unit)
        require(mass*denominator >= len(text)*numerator and len(selected) >= 2,
                'Infeasible paired candidate supply; no replacement window')
        cohorts.append(dict(id=index, nominal=rational(numerator, denominator), selected=sorted(selected),
                            moved_chars=mass, moved_fraction=rational(mass, len(text)),
                            ancestors=ancestors(groups, selected)))
    cases = []
    for seed in SEEDS:
        cycle = list(cohorts[-1]['selected']); random.Random(seed).shuffle(cycle)
        for cohort in cohorts:
            keys = set(cohort['selected']); restricted = [k for k in cycle if k in keys]
            assignment = dict(zip(restricted, restricted[1:]+restricted[:1]))
            cases.append(dict(label=f'd{cohort["id"]}_s{seed}', cohort=cohort['id'], seed=seed,
                              assignments=[[k, assignment[k]] for k in sorted(keys)]))
    cases.sort(key=lambda case: (case['cohort'], case['seed']))
    return dict(source_sha256=digest(text), candidate_counts={str(k):len(v) for k,v in pool.items()},
                cohorts=cohorts, cases=cases, treated_profiles_queried=False)


def permute(text, groups, assignments):
    keys = [a for a, _ in assignments]
    require(keys == sorted(set(keys)) and set(keys) == {b for _, b in assignments}, 'Slot permutation')
    require(all(a != b for a, b in assignments), 'No fixed selected occurrence')
    chunks, segments = [], []; cursor = output = 0
    def add(a, z):
        nonlocal output
        if z == a: return
        chunks.append(text[a:z]); segments.append([a, z, output, output+z-a]); output += z-a
    for destination, source in assignments:
        dst, src = groups[destination], groups[source]
        require(cursor <= destination and dst['rank'] is not None and src['rank'] is not None,
                'Disjoint finite slots')
        add(cursor, destination); add(source, src['stop']); cursor = dst['stop']
    add(cursor, len(text)); result = ''.join(chunks)
    require(len(result) == len(text), 'Permutation length')
    mapper(segments, len(text))
    return result, segments


def mapper(segments, size):
    cursor = 0
    for a, z, p, q in segments:
        require(0 <= a < z <= size and p == cursor and q-p == z-a, 'Output segment partition')
        cursor = q
    require(cursor == size, 'Output coverage')
    ordered = sorted(segments); cursor = 0
    for a, z, p, q in ordered:
        require(a == cursor, 'Source segment partition'); cursor = z
    require(cursor == size, 'Source coverage')
    starts = [r[0] for r in ordered]
    def position(pos):
        require(0 <= pos < size, 'Position domain')
        a, z, p, q = ordered[bisect_right(starts, pos)-1]
        return p+pos-a
    return position


def admission(text):
    inventory = Counter(m[0] for m in LEAF.finditer(text))
    raw = json.dumps(sorted(inventory.items()), separators=(',', ':')).encode('ascii')
    return dict(initial=counts(text), leaf_inventory_sha256=hashlib.sha256(raw).hexdigest().upper(),
                leaves=sum(inventory.values()), P1=counts(literal_prune(text)))


def certificate(before, after, segments, size, affected, guard=lambda: None):
    move = mapper(segments, size); affected = set(affected); changed = 0
    protected = hashlib.sha256(); rows = []; lc = Counter(); rc = Counter()
    finite = matched = 0
    for index, (key, a) in enumerate(before.items()):
        if index % 2048 == 0: guard()
        if a['stop'] is None: continue
        matched += 1; newkey = move(key); b = after.get(newkey)
        require(b is not None and b['stop'] == move(a['stop']-1)+1, 'Transported pair identity')
        require((a['rank'] is None) == (b['rank'] is None), 'Finite status preserved')
        if a['rank'] is None: continue
        finite += 1; lc[a['rank']] += 1; rc[b['rank']] += 1
        values = [a[k] for k in ('rank','W','Z','value')]
        other = [b[k] for k in ('rank','W','Z','value')]
        if key in affected:
            rows.append(dict(source=[key,a['stop']], output=[newkey,b['stop']], before=values, after=other))
            changed += int(a['rank'] != b['rank'])
        else:
            require(values == other, 'Protected full local inventory')
            protected.update(json.dumps([key,newkey,values],separators=(',', ':')).encode('ascii'))
    require(finite == sum(g['rank'] is not None for g in after.values()) and
            matched == sum(g['stop'] is not None for g in after.values()), 'Group bijections')
    require(len(rows) == len(affected), 'All affected ancestors covered')
    distance = sum(abs(lc[k]-rc[k]) for k in lc.keys() | rc.keys())
    require(distance <= 2*changed <= 2*len(affected) <= 2*finite, 'Protected inventory bound')
    return dict(T=finite,A=len(affected),M=changed,D=distance,TV=rational(distance,2*finite),
                ancestor_bound=rational(len(affected),finite),response=rational(distance,2*len(affected)),
                changed_fraction=rational(changed,len(affected)),retained_change=rational(distance,2*changed),
                protected_sha256=protected.hexdigest().upper(),affected=rows)
