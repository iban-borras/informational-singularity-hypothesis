"""Synthetic case definitions only; no estimator, HSI paths, or source loading."""
import copy
import hashlib


PARTITIONS = [[0, 8], [0, 3, 8], [0, 2, 4, 6, 8], list(range(9))]


def recipe(n, index=0):
    if index == 0:
        nodes = {'x': dict(op='copy', start=0, stop=n), 'u': dict(op='literal', bits='101'),
                 'root': dict(op='concat', children=['x', 'u', 'x'])}
        size = 2*n+3
    elif index == 1:
        nodes = {'a': dict(op='copy', start=n//2, stop=n),
                 'b': dict(op='copy', start=0, stop=n//2),
                 'root': dict(op='concat', children=['a', 'b', 'a'])}
        size = 2*n-n//2
    elif index == 2:
        nodes = {'a': dict(op='copy', start=0, stop=n-2),
                 'b': dict(op='copy', start=2, stop=n),
                 'root': dict(op='concat', children=['a', 'b'])}
        size = 2*(n-2)
    else:
        nodes = {'x': dict(op='copy', start=0, stop=n),
                 'root': dict(op='repeat', child='x', count=3)}
        size = 3*n
    return {'root': 'root', 'nodes': nodes}, size


def double(n, form='concat'):
    nodes = {'x': dict(op='copy', start=0, stop=n)}
    if form == 'repeat':
        nodes['root'] = dict(op='repeat', child='x', count=2)
    elif form == 'nested':
        nodes['inner'] = dict(op='concat', children=['x'])
        nodes['root'] = dict(op='concat', children=['inner', 'x'])
    else:
        nodes['root'] = dict(op='concat', children=['x', 'x'])
    return {'root': 'root', 'nodes': nodes}


def cells(n):
    return list(range(0, n, 64))+[n]


def cases():
    result = []
    for pi, bounds in enumerate(PARTITIONS):
        for ri in range(4):
            graph, size = recipe(8, ri)
            result.append(dict(case_id=f'E-p{pi}-r{ri}', kind='exhaustive',
                               boundaries=bounds, recipe=graph, output_length=size,
                               source_length=8, source_words=256, mode='all-intervals'))

    def add(name, bits, graph=None, size=None, boundaries=None, mode='profile', **extra):
        result.append(dict(case_id=name, kind='fixture', bits=bits,
                           source_length=len(bits), recipe=graph or double(len(bits)),
                           output_length=size if size is not None else 2*len(bits),
                           boundaries=boundaries if boundaries is not None else cells(len(bits)),
                           mode=mode, **extra))

    add('F1-zero', '0'*1024)
    add('F1-one', '1'*1024)
    add('F2-periodic', ('0'*64+'1'*64)*8)
    ramp = ['1'*(4*i)+'0'*(64-4*i) for i in range(16)]
    source = ''.join(ramp)
    add('F3-ramp', source)
    single = {'root': 'x', 'nodes': {'x': dict(op='copy', start=0, stop=8)}}
    for name, bits in [('F4-left', '00001111'), ('F4-right', '11110000')]:
        add(name, bits, single, 8, [0, 8], mode='query', query=[0, 4])
    for ri in (1, 2):
        graph, size = recipe(8, ri)
        add(f'F5-overlap-{ri}', '00110101', graph, size, [0, 3, 8], mode='all-intervals')
    add('F6-phase', ''.join(ramp[(i*5) % 16] for i in range(16)), profile_start=1)
    word = '001011'
    for t in range(5):
        graph = {'root': 'root', 'nodes': {
            'x': dict(op='copy', start=0, stop=len(word)), 'z': dict(op='literal', bits='0'),
            'zeros': dict(op='repeat', child='z', count=len(word)),
            'root': dict(op='concat', children=['x', 'zeros', 'x'])}}
        add(f'F7-hierarchy-{t}', word, graph, 3*len(word))
        word = word+'0'*len(word)+word
    for form in ('concat', 'repeat', 'nested'):
        add(f'F8-{form}', source, double(len(source), form))

    invalid = []
    graph = double(8)
    invalid.append(('partition', graph, [0, 7]))
    bad = copy.deepcopy(graph)
    bad['nodes']['x']['stop'] = 9
    invalid.append(('range', bad, [0, 8]))
    invalid.append(('cycle', {'root': 'root', 'nodes': {
        'root': dict(op='concat', children=['root'])}}, [0, 8]))
    invalid.append(('literal', {'root': 'root', 'nodes': {
        'root': dict(op='literal', bits='1'*65)}}, [0, 8]))
    invalid.append(('collapse', {'root': 'root', 'nodes': {
        'root': dict(op='collapse')}}, [0, 8]))
    for name, graph, bounds in invalid:
        add(f'F9-{name}', '00110101', graph, 16, bounds, mode='reject')
    add('F10-short', '00110101')
    add('F10-duplicate', source, duplicate_of='F3-ramp', evaluation_role='declared-duplicate')

    for n in (2**10, 2**14, 2**16):
        raw = hashlib.shake_256(f'HSI-R0-P2-v01-N={n}'.encode('ascii')).digest(n//8)
        bits = ''.join(f'{v:08b}' for v in raw)
        graph, size = recipe(n)
        add(f'R-N{n}', bits, graph, size, kind_override='resources')
    return result


def queries(case):
    size = case['output_length']
    if case['mode'] == 'all-intervals':
        return [(a, b) for a in range(size) for b in range(a+1, size+1)]
    if case['mode'] == 'query':
        return [tuple(case['query'])]
    if case['mode'] == 'reject':
        return [(0, 1)]
    start = case.get('profile_start', 0)
    if size-start < 256:
        return []
    ends = [start+j*(size-start)//16 for j in range(17)]
    return list(zip(ends, ends[1:]))


def materialize_truth(bits, graph):
    """Direct string construction of valid synthetic fixtures, not a predictor."""
    memo = {}

    def value(name):
        if name in memo:
            return memo[name]
        n = graph['nodes'][name]
        if n['op'] == 'copy':
            out = bits[n['start']:n['stop']]
        elif n['op'] == 'literal':
            out = n['bits']
        elif n['op'] == 'concat':
            out = ''.join(value(k) for k in n['children'])
        else:
            out = value(n['child'])*n['count']
        memo[name] = out
        return out

    return value(graph['root'])
