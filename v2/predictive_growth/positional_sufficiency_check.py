"""B6fn internal checker: independent positional scan and polynomial convolution."""
from collections import Counter, defaultdict


def need(condition, message):
    if not condition:
        raise AssertionError('B6fn checker: '+message)


def polynomial(weights, guard=lambda: None):
    coefficients = Counter({0: 1})
    for weight in weights:
        guard()
        need(type(weight) is int and weight > 0, 'positive occurrence weight')
        shifted = Counter({degree+weight: count for degree, count in coefficients.items()})
        coefficients.update(shifted)
    return coefficients


def structure(cert):
    source, root = cert['source'], cert['root']
    need(len(source) == len(root), 'source/root lengths')
    rows, start = [], None
    for position, char in enumerate(source+'('):
        if char in '01':
            need(type(root[position]) is int and root[position] >= 0, 'integer bit origin')
            if start is None:
                start = position
        else:
            if position < len(source):
                need(char in '()' and root[position] == char, 'fixed mask')
            if start is not None:
                rows.append((start, position))
                start = None
    envelope = defaultdict(set)
    for begin, end in rows:
        for offset, bit in enumerate(source[begin:end]):
            envelope[end-begin, offset].add(int(bit))
    occurrence_supports = defaultdict(list)
    observed_values = {}
    for begin, end in rows:
        for position in range(begin, end):
            origin, bit = root[position], int(source[position])
            need(origin not in observed_values or observed_values[origin] == bit, 'original copy coherence')
            observed_values[origin] = bit
            occurrence_supports[origin].append(envelope[end-begin, position-begin])
    domains = {origin: set.intersection(*sets) for origin, sets in occurrence_supports.items()}
    need(all(domains.values()), 'nonempty intersected supports')
    need(all(observed_values[origin] in bits for origin, bits in domains.items()), 'original supports')
    weights = {origin: len(sets) for origin, sets in occurrence_supports.items()}
    return rows, envelope, domains, weights


def verify(cert, result, guard=lambda: None):
    rows, envelope, domains, weights = structure(cert)
    need(result['envelopes'] == [dict(length=length, offset=offset, bits=sorted(bits))
                               for (length, offset), bits in sorted(envelope.items())], 'positional envelope')
    need(result['origins'] == [dict(origin=origin, weight=weights[origin], bits=sorted(bits))
                             for origin, bits in sorted(domains.items())], 'weighted origin domains')
    free = [origin for origin in sorted(domains) if len(domains[origin]) == 2]
    fixed_ones = sum(weights[origin]*next(iter(bits)) for origin, bits in domains.items() if len(bits) == 1)
    target = cert['source'].count('1')
    residual = target-fixed_ones
    coefficients = polynomial([weights[origin] for origin in free], guard)
    sk, skt = 2**len(free), coefficients[residual]
    need(skt > 0 and sum(coefficients.values()) == sk, 'known member and polynomial mass')
    expected = dict(free_origins=len(free), fixed_ones=fixed_ones, target_ones=target,
                    residual_ones=residual, SK_words=sk, SKT_words=skt,
                    coefficient_cells=(len(free)+1)*(residual+1))
    for key, value in expected.items():
        need(type(result[key]) is int and result[key] == value, key)
    vocabulary = defaultdict(set)
    for begin, end in rows:
        vocabulary[end-begin].add(cert['source'][begin:end])
    novel = {}
    for model, count in (('SK', sk), ('SKT', skt)):
        witnesses = result[model+'_witnesses']
        need(len(witnesses) == min(2, count) and len(set(witnesses)) == len(witnesses), model+' witness count/distinctness')
        novel[model] = []
        for word in witnesses:
            guard()
            need(type(word) is str and len(word) == len(cert['source']), 'witness length')
            seen = {}
            for position, original in enumerate(cert['source']):
                if original in '()':
                    need(word[position] == original, 'witness mask')
                else:
                    need(word[position] in '01', 'witness binary value')
                    origin, bit = cert['root'][position], int(word[position])
                    need(origin not in seen or seen[origin] == bit, 'witness copy equality')
                    seen[origin] = bit
            for begin, end in rows:
                need(all(int(word[position]) in envelope[end-begin, position-begin]
                         for position in range(begin, end)), 'witness S membership')
            if model == 'SKT':
                need(word.count('1') == target, 'witness total')
            if count == 1:
                need(word == cert['source'], 'unique original')
            novel[model].append(sorted({word[begin:end] for begin, end in rows
                                        if word[begin:end] not in vocabulary[end-begin]}))
    return dict(status='passed', SK_words=sk, SKT_words=skt, free_origins=len(free),
                full_polynomial_terms=len(coefficients), witness_novel_words=novel)


def fixture_checks(producer, guard=lambda: None):
    from copy import deepcopy
    from itertools import product
    from random import Random

    def certificate(source, roots):
        stream = iter(roots)
        return dict(source=source, root=[next(stream) if char in '01' else char for char in source])

    cases = [certificate('(0)', [0]), certificate('(1)', [0]),
             certificate('(0)(1)', [0, 1]), certificate('(0)(0)(1)', [0, 0, 1]),
             certificate('(00)(11)', [0, 0, 1, 1]),
             certificate('(01)(10)', [0, 1, 2, 3]),
             certificate('(0)(01)(11)', [0, 0, 1, 2, 3]),
             certificate('(00)(01)', [0, 0, 1, 2])]
    results = []
    for cert in cases:
        guard()
        result = producer.analyse(cert, guard)
        verify(cert, result, guard)
        results.append(result)
    need(results[0]['SK_words'] == results[1]['SK_words'] == 1, 'fixed zero/one')
    need((results[2]['SK_words'], results[2]['SKT_words']) == (4, 2), 'separate free origins')
    need(results[3]['SKT_words'] == 1, 'unequal occurrence weights')
    need(results[4]['SKT_words'] == 2, 'equal weights retain distinct origins')
    need((results[5]['SK_words'], results[5]['SKT_words']) == (16, 6), 'within-word correlations removed')
    need(results[6]['origins'][0]['bits'] == [0], 'supports intersect across positions')
    need(polynomial([2, 2])[1] == 0 and polynomial([2, 2])[2] == 2, 'exact gaps and multiplicity')

    corruptions = []
    for field in ('SK_words', 'SKT_words', 'fixed_ones', 'residual_ones'):
        bad = deepcopy(results[5]); bad[field] += 1
        corruptions.append((cases[5], bad))
    bad = deepcopy(results[5]); bad['envelopes'][0]['bits'] = [0]
    corruptions.append((cases[5], bad))
    bad = deepcopy(results[4]); bad['origins'][0]['weight'] = 1
    corruptions.append((cases[4], bad))
    bad = deepcopy(results[5]); bad['SKT_witnesses'][1] = bad['SKT_witnesses'][0]
    corruptions.append((cases[5], bad))
    bad = deepcopy(results[4]); bad['SK_witnesses'][0] = '(01)(00)'
    corruptions.append((cases[4], bad))
    bad = deepcopy(results[5]); bad['SKT_witnesses'][0] = '(00)(00)'
    corruptions.append((cases[5], bad))
    for cert, bad in corruptions:
        try:
            verify(cert, bad, guard)
        except AssertionError:
            continue
        raise AssertionError('B6fn checker accepted corrupted output')

    rng = Random(20261113)
    for _ in range(48):
        guard()
        values = [rng.randrange(2) for _ in range(rng.randrange(1, 8))]
        root, pieces = [], []
        for _ in range(rng.randrange(1, 6)):
            roots = [rng.randrange(len(values)) for _ in range(rng.randrange(1, 5))]
            root.extend(['(', *roots, ')'])
            pieces.append('('+''.join(str(values[origin]) for origin in roots)+')')
        cert = dict(source=''.join(pieces), root=root)
        result = producer.analyse(cert, guard)
        verify(cert, result, guard)
        rows, envelope, domains, _ = structure(cert)
        origins = sorted(domains)
        counts = [0, 0]
        for bits in product((0, 1), repeat=len(origins)):
            assignment = dict(zip(origins, bits))
            word = ''.join(str(assignment[item]) if type(item) is int else item for item in root)
            if all(int(word[position]) in envelope[end-begin, position-begin]
                   for begin, end in rows for position in range(begin, end)):
                counts[0] += 1
                counts[1] += word.count('1') == cert['source'].count('1')
        need(counts == [result['SK_words'], result['SKT_words']], 'tiny full-cube counts')
    return dict(status='passed', synthetic_cases=len(cases), corruptions_rejected=len(corruptions),
                tiny_full_cube_cases=48, weighted_gap_check=True)
