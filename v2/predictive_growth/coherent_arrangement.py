"""B6ef synthetic fixed-tree assignments with explicit copy-origin coupling."""
from collections import Counter, defaultdict
from itertools import combinations
from fractions import Fraction
import hashlib
import json

MODULES = ('(0011(01)10)', '(0101(01)10)')
FIXTURES = {'balanced': (1, 1, 1, 1), 'weighted': (1, 1, 2, 2), 'locked': (1, 2, 4, 8)}
EXPECTED = {'balanced': 36, 'weighted': 16, 'locked': 1}
COPIES = (1, 2, 4)
LAGS = (1, 2)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def mask(word):
    return ''.join('b' if c in '01' else c for c in word)


def layout(weights):
    require(weights and all(type(w) is int and w > 0 for w in weights), 'Positive origin multiplicities')
    return [i for j in range(max(weights)) for i, w in enumerate(weights) if j < w]


def original(width):
    require(width % 2 == 0, 'Even number of origins per context')
    return tuple(i % 2 for i in range(width))*2


def construct(weights, copies, assignment):
    width = len(weights)
    require(len(assignment) == 2*width and set(assignment) <= {0, 1}, 'Origin assignment domain')
    require(copies in COPIES and 2*sum(weights)*copies <= 10000, 'Copy/slot cap')
    order = layout(weights)
    parts, sites, cursor = [], [], 0
    def add(text):
        nonlocal cursor
        parts.append(text); cursor += len(text)
    for copy in range(copies):
        add('(')
        for context in range(2):
            add('('*(context+1))
            for ordinal, local_origin in enumerate(order):
                origin = context*width+local_origin
                add('(0'); start = cursor
                add(MODULES[assignment[origin]])
                sites.append(dict(copy=copy, context=context, slot=ordinal, origin=origin,
                                  start=start, stop=cursor))
                add('1)')
            add(')'*(context+1))
        add(')')
    word = ''.join(parts)
    require(len(word) <= 1 << 20, 'Literal ceiling')
    return word, sites


def parse(word):
    nodes, stack, by_start = [], [], {}
    for pos, ch in enumerate(word):
        if ch == '(':
            i = len(nodes)
            nodes.append(dict(start=pos, stop=None, parent=stack[-1] if stack else None,
                              children=[], bits=0, rank=0))
            if stack:
                nodes[stack[-1]]['children'].append(i)
            stack.append(i); by_start[pos] = i
        elif ch == ')':
            require(stack, 'Balanced closing')
            node = nodes[stack.pop()]
            require(node['bits'] or node['children'], 'No empty groups')
            node['stop'] = pos+1
            node['rank'] = 1+max((nodes[c]['rank'] for c in node['children']), default=0)
        else:
            require(ch in '01', 'Alphabet')
            if stack:
                nodes[stack[-1]]['bits'] += 1
    require(not stack, 'Balanced openings')
    return nodes, by_start


def context_path(nodes, child):
    path = []
    while nodes[child]['parent'] is not None:
        parent = nodes[child]['parent']
        rival = max((nodes[c]['rank'] for c in nodes[parent]['children'] if c != child), default=0)
        r = nodes[child]['rank']
        path.append((r, nodes[parent]['rank'], rival, r > rival))
        if rival > r:
            break
        child = parent
    return json.dumps(path, separators=(',', ':'))


def certify(word, sites):
    nodes, starts = parse(word)
    physical, origins, labels, paths = Counter(), {}, {}, {}
    parent_spans = []
    for site in sites:
        a, z, origin = site['start'], site['stop'], site['origin']
        require(a in starts and nodes[starts[a]]['stop'] == z, 'Exact selected group interval')
        text = word[a:z]
        require(text in MODULES, 'Selected module inventory')
        value = MODULES.index(text); path = context_path(nodes, starts[a])
        require(origin not in labels or labels[origin] == value, 'Incoherent copy content')
        require(origin not in origins or origins[origin] == (path, value), 'Incoherent origin context')
        labels[origin] = value; origins[origin] = (path, value)
        physical[(path, value)] += 1
        paths.setdefault(site['context'], set()).add(path)
        parent = nodes[nodes[starts[a]]['parent']]
        parent_spans.append((parent['start'], parent['stop']))
    require(all(len(x) == 1 for x in paths.values()) and len({next(iter(x)) for x in paths.values()}) == 2,
            'Two actual distinct structural contexts')
    ordered = sorted(parent_spans)
    require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), 'Selected parents disjoint')
    serial = lambda counts: [[p, v, count] for (p, v), count in sorted(counts.items())]
    return dict(mask_sha256=hashlib.sha256(mask(word).encode()).hexdigest().upper(),
                chars=len(word), bits=sum(word.count(c) for c in '01'), ones=word.count('1'),
                ranks=dict(sorted(Counter(n['rank'] for n in nodes).items())),
                physical_inventory=serial(physical), origin_inventory=serial(Counter(origins.values())),
                paths={str(g):next(iter(x)) for g, x in sorted(paths.items())},
                labels=labels, selected=len(sites))


def edge_support(sites):
    containers = defaultdict(list)
    for site in sites:
        containers[(site['copy'], site['context'])].append(site)
    counts, omitted = Counter(), Counter()
    for (_, context), members in sorted(containers.items()):
        members.sort(key=lambda s:s['start'])
        for lag in LAGS:
            for a, b in zip(members, members[lag:]):
                if a['origin'] == b['origin']:
                    omitted[(context, lag)] += 1
                else:
                    counts[(context, lag, a['origin'], b['origin'])] += 1
    return counts, omitted


def observe(support, assignment):
    tables = {(g, lag):[0]*4 for g in range(2) for lag in LAGS}
    raw = {(g, lag):[0]*4 for g in range(2) for lag in LAGS}
    for (g, lag, a, b), copies in support.items():
        cell = 2*assignment[a]+assignment[b]
        tables[(g, lag)][cell] += 1
        raw[(g, lag)][cell] += copies
    rows = []
    for lag in LAGS:
        total = [sum(tables[g, lag][i] for g in range(2)) for i in range(4)]
        physical = [sum(raw[g, lag][i] for g in range(2)) for i in range(4)]
        den, num = sum(total), total[0]+total[3]
        rows.append(dict(lag=lag, by_context={str(g):tables[g,lag] for g in range(2)},
                         cells=total, physical_cells=physical,
                         same=dict(numerator=num, denominator=den) if den else None))
    return rows


def candidates(weights):
    width = len(weights)
    require(2 <= width <= 4 and width % 2 == 0, 'Bounded enumeration domain')
    for aa in combinations(range(2*width), width):
        selected = set(aa)
        yield tuple(0 if i in selected else 1 for i in range(2*width))


def admissible(assignment, weights):
    width = len(weights); seed = original(width)
    for g in range(2):
        old = seed[g*width:(g+1)*width]; new = assignment[g*width:(g+1)*width]
        if new.count(0) != old.count(0):
            return False
        if sum(w for w, bit in zip(weights, new) if bit == 0) != sum(w for w, bit in zip(weights, old) if bit == 0):
            return False
    return True


def fraction(row):
    if row['same'] is None:
        return None
    return Fraction(row['same']['numerator'], row['same']['denominator'])


def run_case(weights, copies, guard=lambda: None, reverse=False):
    seed = original(len(weights)); word, sites = construct(weights, copies, seed)
    baseline = certify(word, sites); support, omitted = edge_support(sites)
    records, rejected = [], 0
    options = list(candidates(weights))
    for assignment in reversed(options) if reverse else options:
        guard()
        if not admissible(assignment, weights):
            rejected += 1; continue
        actual, current_sites = construct(weights, copies, assignment)
        require(current_sites == sites and mask(actual) == mask(word), 'Fixed geometry/tree')
        cert = certify(actual, current_sites)
        require({k:v for k,v in cert.items() if k != 'labels'} == {k:v for k,v in baseline.items() if k != 'labels'}, 'Fixed full structural and selected inventories')
        records.append(dict(assignment=list(assignment), word=actual, observations=observe(support, assignment)))
    require(len(records) <= 256, 'Catalog cap')
    rates = Counter(fraction(r['observations'][0]) for r in records)
    require(None not in rates, 'Nonempty primary edge domain')
    return dict(weights=list(weights), copies=copies, sites=sites, baseline=baseline,
                support=[dict(context=g, lag=d, left=a, right=b, physical_count=n) for (g,d,a,b),n in sorted(support.items())],
                omitted_same_origin=[dict(context=g, lag=d, count=n) for (g,d),n in sorted(omitted.items())],
                candidates=len(records)+rejected, feasible=len(records), rejected=rejected, records=records,
                spectrum=[dict(numerator=x.numerator, denominator=x.denominator, assignments=n) for x,n in sorted(rates.items())],
                mean=dict(numerator=(mean:=sum((x*n for x,n in rates.items()), Fraction())/len(records)).numerator, denominator=mean.denominator),
                status='nontrivial' if len(records)>1 else 'locked-singleton')
