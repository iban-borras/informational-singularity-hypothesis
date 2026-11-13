"""Ancestral same-mask assignments and compressed P/H recipes. No I/O."""
from collections import Counter, defaultdict
from itertools import permutations, product
import re

from . import interval_provenance as interval
from . import operation_state_graph as graph


LIMIT = 32_768


def mask(word):
    return word.replace('0', '*').replace('1', '*')


def validate(case):
    modules, separators, geometry = case['modules'], case['separators'], case['geometry']
    if (not 1 <= len(modules) <= 4 or len(separators) != len(modules)+1
            or any(not isinstance(s, str) or set(s)-set('01()') for s in modules+separators)
            or any(not s for s in modules) or sum(map(len, modules+separators)) > LIMIT
            or len(geometry) != 3 or any(type(x) is not int for x in geometry)
            or geometry[0] < 1 or not 0 < geometry[2] < geometry[1]):
        raise ValueError('B6h synthetic input domain differs')


def assignments(case):
    validate(case)
    classes = defaultdict(list)
    for i, text in enumerate(case['modules']):
        classes[mask(text)].append(i)
    result = []
    for choices in product(*(permutations(ids) for ids in classes.values())):
        p = list(range(len(case['modules'])))
        for ids, order in zip(classes.values(), choices):
            for slot, origin in zip(ids, order):
                p[slot] = origin
        result.append(p)
    return result


def act(assignment, permutation):
    if any(type(i) is not int for i in permutation) or sorted(permutation) != list(range(len(assignment))):
        raise ValueError('B6h action must be a complete bijection')
    return [assignment[i] for i in permutation]


def assemble(case, assignment):
    validate(case)
    modules, separators = case['modules'], case['separators']
    if (any(type(i) is not int for i in assignment) or sorted(assignment) != list(range(len(modules)))
            or any(mask(modules[i]) != mask(modules[j]) for i, j in enumerate(assignment))):
        raise ValueError('B6h incompatible module assignment')
    starts, bits, cursor, bit_cursor = [], [], 0, 0
    for text, before in zip(modules, separators):
        cursor += len(before)
        bit_cursor += sum(c in '01' for c in before)
        starts.append(cursor)
        bits.append(bit_cursor)
        cursor += len(text)
        bit_cursor += sum(c in '01' for c in text)
    parts, ledger = [separators[0]], []
    for slot, origin in enumerate(assignment):
        text = modules[origin]
        ledger.append(dict(slot=slot, original_module=origin,
            original_chars=[starts[origin], starts[origin]+len(text)],
            assigned_chars=[starts[slot], starts[slot]+len(text)],
            original_bits=[bits[origin], bits[origin]+sum(c in '01' for c in text)],
            assigned_bits=[bits[slot], bits[slot]+sum(c in '01' for c in text)]))
        parts.extend((text, separators[slot+1]))
    return ''.join(parts), ledger


def observe(text):
    bits = ''.join(c for c in text if c in '01')
    return dict(chars=len(text), bits=len(bits), ones=bits.count('1'),
        adjacent_changes=sum(a != b for a, b in zip(bits, bits[1:])),
        bit_words={str(k): dict(sorted(Counter(bits[i:i+k] for i in range(len(bits)-k+1)).items()))
                   for k in range(1, 6)},
        width2_tiles=[bits[i:i+2] for i in range(0, len(bits), 2)])


def literal_graph(g, text):
    parts = []
    for m in re.finditer(r'0+|1+|[()]', text):
        word = m[0]
        parts.append(g.add(graph.RUN, (len(word), len(word)*int(word[0] == '1'))) if word[0] in '01'
                     else g.add(graph.OPEN if word == '(' else graph.CLOSE))
    return g.join(parts)


def text_of(g, node, guard):
    if g.summaries[node].chars > LIMIT:
        raise ValueError('B6h literal output ceiling')
    stack, parts, work = [node], [], 0
    while stack:
        work += 1
        if work % 128 == 0:
            guard()
        tag, data = g.nodes[stack.pop()]
        if tag == graph.CONCAT:
            stack.extend(reversed(data))
        elif tag == graph.RUN:
            parts.append(('1' if data[1] else '0')*data[0])
        elif tag in (graph.OPEN, graph.CLOSE):
            parts.append('(' if tag == graph.OPEN else ')')
        elif tag != graph.EMPTY:
            raise ValueError('B6h rejects opaque content')
    return ''.join(parts)


def record(case, assignment, guard=lambda: None):
    text, ledger = assemble(case, assignment)
    origin = 'synthetic/B6h/'+case['name']+'/'+'-'.join(map(str, assignment))
    p = interval.Demand(guard=guard)
    p.g.root = literal_graph(p.g, text)
    s = p.source(p.g.root, origin)
    first = p.prune(s, 'P1')
    second = p.prune(first, 'P2')
    h = p.hybrid(s, case['geometry'], 'H')
    ph = p.prune(h, 'PH')
    hp = p.hybrid(first, case['geometry'], 'HP')
    zero = p.literal('0', 'fixed/zero')
    target = p.join([s, zero, s, first, h])
    views = dict(source=s, copy1=s, copy2=s, P1=first, P2=second, H=h, PH=ph, HP=hp, recipe=target)
    texts, certificates = {}, {}
    for name, view in views.items():
        texts[name] = text_of(p.g, p.views[view].content, guard)
        certificates[name] = p.certificate(view, max_rows=LIMIT)
    dispatch = {name: [[*row[:6], *row[7:]] for row in p.views[view].data[4]]
                for name, view in (('H', h), ('HP', hp))}
    return dict(assignment=assignment, origin=origin, module_ledger=ledger, views=views, texts=texts,
        masks={name: mask(t) for name, t in texts.items()}, dispatch=dispatch,
        observations={name: observe(t) for name, t in texts.items()}, certificates=certificates,
        codec=p.encode(list(views.values())).decode('ascii'),
        provenance_boundary='intervened-synthetic-root; module assignment ledger maps original positions')


def summarize(case, records):
    first = records[0]
    if any(r['masks'] != first['masks'] or r['dispatch'] != first['dispatch'] for r in records):
        raise ValueError('B6h same-mask structural dispatch changed')
    diversity = {name: len({r['texts'][name] for r in records}) for name in first['texts']}
    status = 'immobile' if len(records) == 1 else 'flat' if max(diversity.values()) == 1 else 'active'
    if case['expected'] != 'capability-only' and status != case['expected']:
        raise ValueError('B6h declared capability requirement failed: '+case['name'])
    if case['expected'] == 'active' and any(diversity[name] < 2 or len({
            r['observations'][name]['adjacent_changes'] for r in records}) < 2 for name in ('P1', 'H')):
        raise ValueError('B6h activity requires changed P/H outputs and observables')
    return dict(name=case['name'], declared_assignments=len(records), status=status, distinct_texts=diversity,
        ones_ranges={name: [min(r['observations'][name]['ones'] for r in records),
                           max(r['observations'][name]['ones'] for r in records)] for name in first['texts']},
        bit_length_ranges={name: [min(r['observations'][name]['bits'] for r in records),
                                 max(r['observations'][name]['bits'] for r in records)] for name in first['texts']},
        adjacent_change_ranges={name: [min(r['observations'][name]['adjacent_changes'] for r in records),
                                      max(r['observations'][name]['adjacent_changes'] for r in records)]
                                for name in first['texts']}, source_chars=len(first['texts']['source']))


def shifted_grid_witness():
    # The two copied images start at observable offsets 0 and N+1.
    n, width = 8, 2
    spans = [(i, min(n, i+width)) for i in range(0, n, width)]
    for offset in (0, n+1):
        spans.extend((a-offset, a+width-offset) for a in range(0, 2*n+1, width)
                     if offset <= a and a+width <= offset+n)
    groups = [{i} for i in range(len(spans))]
    for i, (a, b) in enumerate(spans):
        for j, (x, y) in enumerate(spans[:i]):
            if max(a, x) < min(b, y):
                left = next(g for g in groups if i in g)
                right = next(g for g in groups if j in g)
                if left is not right:
                    left.update(right)
                    groups.remove(right)
    return dict(width_bits=width, source_bits=n, copy_offsets=[0, n+1],
                copied_interval_occurrences=[list(p) for p in spans], ancestor_components=len(groups),
                component_sizes=sorted(map(len, groups)), old_rigid_action_distinct_maps=1)
