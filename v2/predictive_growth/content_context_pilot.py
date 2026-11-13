"""B6fp exact small copy-coherent A/B domains; no historical data loader."""
import itertools
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction


def render(root, bits):
    return ''.join(str(bits[t]) if type(t) is int else t for t in root)


def prepare(case, guard=lambda: None):
    root, original = case['root'], case['original']
    n = len(original)
    assert 0 < n <= 8 and len(root) <= 256
    assert all(type(b) is int and b in (0, 1) for b in original)
    assert all(type(t) is int and 0 <= t < n or type(t) is str and t in ('(', ')') for t in root)
    assert {t for t in root if type(t) is int} == set(range(n))
    source = render(root, original)
    weights = [root.count(o) for o in range(n)]
    runs = [root[m.start():m.end()] for m in re.finditer('[01]+', source)]
    if case['kind'] == 'literal_h':
        from .hybrid_closure import trace
        record = trace(source, case['geometry'], guard)
        outputs, skeleton = [], []
        for chunk in record['chunks']:
            for token in chunk['tokens'][chunk['drop']:]:
                if token['value'] in '01':
                    a, z = token['source']
                    ids = root[a+1:z-1] if token['kind'] == 'and' else root[a:z]
                    assert ids and all(type(o) is int for o in ids)
                    skeleton.append(len(outputs))
                    outputs.append(dict(constant=1, origins=sorted(set(ids)), kind=token['kind']))
                else:
                    skeleton.append(token['value'])
        mapping = dict(outputs=outputs, skeleton=skeleton,
                       chunks=[{k:c[k] for k in ('start', 'stop', 'drop')} for c in record['chunks']],
                       blocks=[{k:b[k] for k in ('start', 'stop')} for b in record['blocks']])
    else:
        assert case['kind'] == 'algebraic'
        outputs = []
        for q in case['outputs']:
            assert type(q['constant']) is int and q['constant'] in (0, 1)
            assert all(type(o) is int and 0 <= o < n for o in q['origins'])
            assert q['kind'] in ('constant', 'copy', 'and')
            outputs.append(dict(constant=q['constant'], origins=sorted(set(q['origins'])), kind=q['kind']))
        mapping = dict(outputs=outputs, skeleton=list(range(len(outputs))), chunks=[], blocks=[])
    assert len(mapping['outputs']) <= 64
    supports = sorted({tuple(q['origins']) for q in mapping['outputs'] if q['constant'] == 1 and len(q['origins']) >= 2})
    return dict(source=source, weights=weights, runs=runs, mapping=mapping, supports=[list(s) for s in supports])


def fraction(value):
    return None if value is None else str(value)


def evaluate(prepared, bits):
    supports, mapping = prepared['supports'], prepared['mapping']
    c = None if not supports else sum((Fraction(math.comb(sum(bits[o] == 0 for o in s), 2), math.comb(len(s), 2)) for s in supports), Fraction()) / len(supports)
    values = [int(q['constant'] and all(bits[o] for o in q['origins'])) for q in mapping['outputs']]
    y = Fraction(sum(values), len(values)) if values else None
    word = render(mapping['skeleton'], values)
    return fraction(c), fraction(y), values, word


def summary(rows, observed):
    assert rows
    result = dict(size=len(rows))
    for field in ('C', 'Y'):
        values = [Fraction(r[field]) for r in rows if r[field] is not None]
        assert not values or len(values) == len(rows)
        distinct = sorted(set(values))
        mean = sum(values, Fraction()) / len(values) if values else None
        result[field] = dict(values=list(map(str, distinct)), mean=fraction(mean),
                             delta=fraction(Fraction(observed[field])-mean) if values else None,
                             status='no-support' if not values else 'constant' if len(distinct) == 1 else 'mobile')
    counts = Counter((r['C'], r['Y']) for r in rows)
    result['joint_counts'] = [dict(C=c, Y=y, count=count) for (c, y), count in sorted(counts.items(), key=lambda t:str(t[0]))]
    result['mobile_output_positions'] = [i for i in range(len(rows[0]['output_bits'])) if len({r['output_bits'][i] for r in rows}) > 1]
    return result


def analyse(case, guard=lambda: None):
    prepared = prepare(case, guard)
    groups = defaultdict(list)
    original = case['original']
    for o, weight in enumerate(prepared['weights']):
        groups[weight].append(o)
    classes = [dict(weight=w, origins=ids, zeros=sum(original[o] == 0 for o in ids)) for w, ids in sorted(groups.items())]
    cardinality = math.prod(math.comb(len(s['origins']), s['zeros']) for s in classes)
    assert cardinality <= 256
    choices = [list(itertools.combinations(s['origins'], s['zeros'])) for s in classes]
    target_runs = [sum(original[o] == 0 for o in r) for r in prepared['runs']]
    rows = []
    for selected in itertools.product(*choices):
        guard()
        bits = [1] * len(original)
        for ids in selected:
            for o in ids:
                bits[o] = 0
        c, y, values, output_word = evaluate(prepared, bits)
        rows.append(dict(bits=bits, input_word=render(case['root'], bits), output_word=output_word,
                         output_bits=values, in_B=[sum(bits[o] == 0 for o in r) for r in prepared['runs']] == target_runs, C=c, Y=y))
    rows.sort(key=lambda r:r['bits'])
    assert len(rows) == cardinality
    observed = next(r for r in rows if r['bits'] == original)
    assert observed['in_B']
    strata = {o:s for s in classes for o in s['origins']}
    moments = []
    for support in prepared['supports']:
        total = Fraction()
        for a, b in itertools.combinations(support, 2):
            sa, sb = strata[a], strata[b]
            ka, na = sa['zeros'], len(sa['origins'])
            kb, nb = sb['zeros'], len(sb['origins'])
            total += Fraction(ka*(ka-1), na*(na-1)) if sa is sb else Fraction(ka*kb, na*nb)
        moments.append(total / math.comb(len(support), 2))
    mean = sum(moments, Fraction()) / len(moments) if moments else None
    result = dict(case=case['id'], kind=case['kind'], prepared=prepared, strata=classes,
                  analytic_A_size=cardinality, analytic_A_C_mean=fraction(mean), rows=rows,
                  original=observed, A=summary(rows, observed), B=summary([r for r in rows if r['in_B']], observed))
    assert result['A']['C']['mean'] == fraction(mean)
    return result
