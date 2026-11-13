"""B6fj separate reconstruction and finite post-H domain checker."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product
from math import factorial, prod

from . import copy_inventory_check as parent_check
from .hybrid_closure_check import _replay


def _need(condition, message):
    if not condition:
        raise AssertionError('B6fj checker: '+message)


def _slots(word):
    slots, start = [], None
    for pos, char in enumerate(word+'('):
        if char in '01':
            if start is None:
                start = pos
        elif start is not None:
            slots.append((start, pos))
            start = None
    return slots


def _inventory(word):
    counts = Counter((stop-start, word[start:stop]) for start, stop in _slots(word))
    return [dict(length=n, word=text, count=count)
            for (n, text), count in sorted(counts.items())]


def _certificate(parent, trace, trim, guard):
    blocks, chunks, kept, untrimmed = _replay(parent['source'], trace['geometry'], guard)
    _need(blocks == trace['blocks'] and chunks == trace['chunks'], 'saved H topology')
    _need(''.join(t['value'] for t in kept) == trace['actual'], 'saved post-H word')
    _need(''.join(t['value'] for t in untrimmed) == trace['no_trim'], 'saved raw word')
    nodes, raw, retained = deepcopy(parent['nodes']), [], []
    for chunk in chunks:
        for local, token in enumerate(chunk['tokens']):
            guard()
            position = len(raw)
            lo, hi = token['source']
            origin = None
            if token['kind'] == 'and':
                inputs = parent['root'][lo+1:hi-1]
                _need(inputs and all(type(x) is int for x in inputs), 'primitive AND inputs')
                value = int(all(nodes[x]['value'] for x in inputs))
                _need(str(value) == token['value'], 'observed H AND value')
                origin = len(nodes)
                nodes.append(dict(op='and', inputs=inputs, value=value,
                                  event=dict(chunk=chunk['id'], local=local, raw_position=position)))
            else:
                _need(token['kind'] == 'copy' and hi == lo+1, 'literal copy token')
                if token['value'] in '01':
                    origin = parent['root'][lo]
                    _need(type(origin) is int, 'copied bit origin')
                    _need(str(nodes[origin]['value']) == token['value'], 'copied bit value')
                else:
                    _need(parent['root'][lo] == token['value'], 'copied parenthesis')
            raw.append(dict(raw_position=position, chunk=chunk['id'], local=local,
                            kind=token['kind'], source=token['source'], value=token['value'], origin=origin))
            if local >= chunk['drop']:
                retained.append(position)
    _need([{k: v for k, v in t.items() if k != 'origin'} for t in raw] == trim['raw_tokens'],
          'saved raw-token embedding')
    _need(retained == trim['retained_raw_positions'], 'saved retained-token embedding')
    _need([p for p in range(len(raw)) if p not in retained] == trim['deleted_raw_positions'],
          'saved deleted-token embedding')
    root = [raw[p]['origin'] if raw[p]['origin'] is not None else raw[p]['value'] for p in retained]
    classes = defaultdict(list)
    for pos, token in enumerate(root):
        if type(token) is int:
            classes[token].append(pos)
    reachable = set()

    def visit(index):
        if index in reachable:
            return
        reachable.add(index)
        if nodes[index]['op'] == 'and':
            for child in nodes[index]['inputs']:
                _need(child < index, 'acyclic event graph')
                visit(child)

    for index in classes:
        visit(index)
    return dict(nodes=nodes, parent_nodes=len(parent['nodes']), roots=parent['roots'],
                root=root, source=trace['actual'], raw=raw, retained_raw_positions=retained,
                copy_classes=[dict(origin=x, positions=classes[x]) for x in sorted(classes)],
                active_births=sorted(x for x in reachable if nodes[x]['op'] == 'birth'))


def _relaxed(certificate, guard):
    source, root = certificate['source'], certificate['root']
    slots = _slots(source)
    donors = defaultdict(Counter)
    for start, stop in slots:
        donors[stop-start][source[start:stop]] += 1
    total = 1
    for counts in donors.values():
        total *= factorial(sum(counts.values())) // prod(factorial(n) for n in counts.values())
    words, buffer = [], list(source)

    def assign(slot, values):
        guard()
        if slot == len(slots):
            words.append(''.join(buffer))
            return
        start, stop = slots[slot]
        counts = donors[stop-start]
        for word in sorted(counts):
            if counts[word] == 0:
                continue
            updated = dict(values)
            for pos, bit in zip(range(start, stop), word):
                origin = root[pos]
                _need(type(origin) is int, 'run position without origin')
                if origin in updated and updated[origin] != bit:
                    break
                updated[origin] = bit
            else:
                counts[word] -= 1
                buffer[start:stop] = word
                assign(slot+1, updated)
                counts[word] += 1

    assign(0, {})
    _need(len(words) == len(set(words)), 'duplicate relaxed enumeration')
    return total, sorted(words)


def verify(parent_result, trace, trim_certificate, result, guard=lambda: None):
    parent = parent_check._reconstruct(guard)
    _need(parent_result['certificate'] == parent, 'parent construction certificate')
    expected = _certificate(parent, trace, trim_certificate, guard)
    _need(result['certificate'] == expected, 'post-H event/copy certificate')
    total, relaxed = _relaxed(expected, guard)
    inventory, coherent = _inventory(expected['source']), []
    _need(len(expected['roots']) <= 16, 'birth-cube ceiling')
    examined = 0
    for bits in product((0, 1), repeat=len(expected['roots'])):
        guard()
        word = parent_check._render(expected, bits, guard)
        examined += 1
        if _inventory(word) == inventory:
            coherent.append(dict(assignment_bits=''.join(map(str, bits)), word=word))
    distinct = sorted({row['word'] for row in coherent})
    observed = ''.join(str(expected['nodes'][x]['value']) for x in expected['roots'])
    _need(expected['source'] in relaxed and expected['source'] in distinct, 'observed domain membership')
    _need(set(distinct) <= set(relaxed), 'nested domains')
    _need(any(row == dict(assignment_bits=observed, word=expected['source']) for row in coherent),
          'observed assignment membership')
    search = dict(inventory=inventory, relaxed_total=total, relaxed_words=relaxed,
                  coherent_examined=examined, coherent_assignments=coherent,
                  coherent_words=distinct, observed_assignment=observed)
    _need(result['search'] == search, 'complete two-domain census mismatch')
    return dict(status='passed', relaxed_total=total, relaxed_sources=len(relaxed),
                coherent_examined=examined, coherent_assignments=len(coherent),
                coherent_sources=len(distinct), active_births=len(expected['active_births']),
                inherited_origins=sum(row['origin'] < expected['parent_nodes'] for row in expected['copy_classes']),
                retained_H_origins=sum(row['origin'] >= expected['parent_nodes'] for row in expected['copy_classes']))


def fixture_checks():
    mobile = dict(source='(0)(1)', root=['(', 0, ')', '(', 1, ')'])
    _need(_relaxed(mobile, lambda: None) == (2, ['(0)(1)', '(1)(0)']), 'unequal-ones swap')
    locked = dict(source='(0)(0)(1)', root=['(', 0, ')', '(', 0, ')', '(', 1, ')'])
    _need(_relaxed(locked, lambda: None) == (3, ['(0)(0)(1)']), 'shared-origin coupling')
    repeated = dict(source='(0)(0)(1)', root=['(', 0, ')', '(', 1, ')', '(', 2, ')'])
    _need(_relaxed(repeated, lambda: None)[1] == ['(0)(0)(1)', '(0)(1)(0)', '(1)(0)(0)'],
          'literal multiplicity and equal-valued distinct origins')
    for cert in (mobile, locked, repeated):
        ids = sorted({x for x in cert['root'] if type(x) is int})
        brute = []
        for bits in product('01', repeat=len(ids)):
            values = dict(zip(ids, bits))
            word = ''.join(values[x] if type(x) is int else x for x in cert['root'])
            if _inventory(word) == _inventory(cert['source']):
                brute.append(word)
        _need(sorted(brute) == _relaxed(cert, lambda: None)[1], 'tiny brute-force agreement')
    parent = dict(source='1(0)1', root=[1, '(', 0, ')', 1], roots=[0, 1],
                  nodes=[dict(op='birth', value=0), dict(op='birth', value=1)])
    geometry = dict(outer=6, inner=4, overlap=3)
    blocks, chunks, kept, untrimmed = _replay(parent['source'], geometry, lambda: None)
    trace = dict(geometry=geometry, blocks=blocks, chunks=chunks,
                 actual=''.join(t['value'] for t in kept), no_trim=''.join(t['value'] for t in untrimmed))
    raw = [dict(raw_position=i, local=j, **token)
           for i, (j, token) in enumerate((j, token) for chunk in chunks
                                          for j, token in enumerate(chunk['tokens']))]
    trim = dict(raw_tokens=raw, retained_raw_positions=list(range(len(raw))), deleted_raw_positions=[])
    cert = _certificate(parent, trace, trim, lambda: None)
    fresh = cert['nodes'][2:]
    _need(len(fresh) == 2 and fresh[0]['inputs'] == fresh[1]['inputs'] == [0]
          and fresh[0]['event'] != fresh[1]['event'], 'same-preimage physical AND events stay distinct')
    broken = deepcopy(trace)
    broken['chunks'][0]['tokens'][1]['source'] = [0, 3]
    try:
        _certificate(parent, broken, trim, lambda: None)
    except AssertionError:
        pass
    else:
        raise AssertionError('B6fj checker accepted corrupted synthetic H provenance')
    return dict(status='passed', fixtures=8)
