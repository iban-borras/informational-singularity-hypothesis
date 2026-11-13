"""Separate full-cube and character-scanner checker for B6fp."""
import copy
import itertools
from collections import Counter
from fractions import Fraction


def text(root, bits):
    return ''.join(str(bits[t]) if type(t) is int else t for t in root)


def run_positions(word):
    runs, current = [], []
    for i, c in enumerate(word):
        if c in '01':
            current.append(i)
        elif current:
            runs.append(current); current = []
    if current:
        runs.append(current)
    return runs


def literal_h(case, bits, guard):
    source, root = text(case['root'], bits), case['root']
    outer, width, overlap = [case['geometry'][k] for k in ('outer', 'inner', 'overlap')]
    assert 0 < overlap < width and outer > 0
    blocks, chunks, kept = [], [], []
    left = 0
    while left < len(root):
        guard()
        right = min(left+outer, len(root))
        if right-left == outer:
            depth, candidate = 0, None
            for pos in range(left, right):
                depth += int(source[pos] == '(') - int(source[pos] == ')')
                if depth == 0:
                    candidate = pos+1
            if candidate is not None:
                right = candidate
        blocks.append(dict(start=left, stop=right))
        start, ordinal = left, 0
        while start < right:
            guard()
            stop = min(start+width, right)
            transformed, p = [], start
            while p < stop:
                if source[p] == '(':
                    end = p+1
                    while end < stop and source[end] in '01':
                        end += 1
                    if end > p+1 and end < stop and source[end] == ')':
                        ids = sorted(set(root[p+1:end]))
                        transformed.append((str(int(all(source[j] == '1' for j in range(p+1, end)))), dict(constant=1, origins=ids, kind='and')))
                        p = end+1
                        continue
                c = source[p]
                transformed.append((c, dict(constant=1, origins=[root[p]], kind='copy') if c in '01' else None))
                p += 1
            drop = overlap if ordinal > 0 and len(transformed) > overlap else 0
            chunks.append(dict(start=start, stop=stop, drop=drop))
            kept.extend(transformed[drop:])
            start = stop-overlap if stop < right else stop
            ordinal += 1
        left = right
    outputs, skeleton = [], []
    for c, expression in kept:
        if expression is None:
            skeleton.append(c)
        else:
            skeleton.append(len(outputs)); outputs.append(expression)
    return ''.join(c for c, _ in kept), dict(outputs=outputs, skeleton=skeleton, chunks=chunks, blocks=blocks)


def oracle(case, guard=lambda: None):
    root, original = case['root'], case['original']
    n = len(original); assert 0 < n <= 8
    original_word = text(root, original)
    physical_runs = run_positions(original_word)
    weights = [sum(t == o for t in root if type(t) is int) for o in range(n)]
    target = Counter(weights[o] for o in range(n) if original[o] == 0)
    run_targets = [sum(original_word[p] == '0' for p in run) for run in physical_runs]
    if case['kind'] == 'literal_h':
        _, mapping = literal_h(case, original, guard)
    else:
        expressions = [dict(constant=q['constant'], origins=sorted(set(q['origins'])), kind=q['kind']) for q in case['outputs']]
        mapping = dict(outputs=expressions, skeleton=list(range(len(expressions))), chunks=[], blocks=[])
    supports = sorted({tuple(q['origins']) for q in mapping['outputs'] if q['constant'] and len(q['origins']) > 1})
    rows = []
    for bits in itertools.product((0, 1), repeat=n):
        guard()
        if Counter(weights[o] for o in range(n) if bits[o] == 0) != target:
            continue
        word = text(root, bits)
        values = [int(q['constant'] == 1 and not any(bits[o] == 0 for o in q['origins'])) for q in mapping['outputs']]
        if case['kind'] == 'literal_h':
            out, actual_map = literal_h(case, bits, guard)
            assert actual_map == mapping, 'Content-dependent geometry/map'
            assert out == text(mapping['skeleton'], values), 'Literal versus symbolic H'
        else:
            out = ''.join(map(str, values))
        fractions = []
        for s in supports:
            pairs = [(a, b) for i, a in enumerate(s) for b in s[i+1:]]
            fractions.append(Fraction(sum(bits[a] == bits[b] == 0 for a, b in pairs), len(pairs)))
        c = sum(fractions, Fraction()) / len(fractions) if fractions else None
        y = Fraction(out.count('1'), sum(c in '01' for c in out)) if values else None
        rows.append(dict(bits=list(bits), input_word=word, output_word=out, output_bits=values,
                         in_B=[sum(word[p] == '0' for p in run) for run in physical_runs] == run_targets,
                         C=None if c is None else str(c), Y=None if y is None else str(y)))
    return rows, mapping, weights, physical_runs, [list(s) for s in supports]


def check_summary(rows, observed, actual):
    assert rows and actual['size'] == len(rows)
    for key in ('C', 'Y'):
        values = [Fraction(r[key]) for r in rows if r[key] is not None]
        distinct = sorted(set(values))
        mean = sum(values, Fraction())/len(values) if values else None
        assert actual[key] == dict(values=list(map(str, distinct)), mean=None if mean is None else str(mean),
                                   delta=None if mean is None else str(Fraction(observed[key])-mean),
                                   status='no-support' if not values else 'constant' if len(distinct) == 1 else 'mobile')
    counts = Counter((r['C'], r['Y']) for r in rows)
    assert actual['joint_counts'] == [dict(C=c, Y=y, count=count) for (c, y), count in sorted(counts.items(), key=lambda t:str(t[0]))]
    assert actual['mobile_output_positions'] == [i for i in range(len(rows[0]['output_bits'])) if len({r['output_bits'][i] for r in rows}) > 1]


def verify(case, result, guard=lambda: None):
    rows, mapping, weights, runs, supports = oracle(case, guard)
    assert rows == result['rows'], 'Complete physical catalogue'
    expected_prepared = dict(source=text(case['root'], case['original']), weights=weights,
                             runs=[[case['root'][p] for p in run] for run in runs], mapping=mapping, supports=supports)
    assert result['prepared'] == expected_prepared, 'Map or incidence'
    assert result['case'] == case['id'] and result['kind'] == case['kind']
    classes = [dict(weight=w, origins=[o for o in range(len(weights)) if weights[o] == w],
                    zeros=sum(case['original'][o] == 0 for o in range(len(weights)) if weights[o] == w)) for w in sorted(set(weights))]
    assert result['strata'] == classes
    observed = next(r for r in rows if r['bits'] == case['original'])
    assert result['original'] == observed and observed['in_B']
    b = [r for r in rows if r['in_B']]
    check_summary(rows, observed, result['A']); check_summary(b, observed, result['B'])
    assert result['analytic_A_size'] == len(rows)
    assert result['analytic_A_C_mean'] == result['A']['C']['mean']
    fixed_ands = []
    if case['kind'] == 'literal_h':
        for i, q in enumerate(mapping['outputs']):
            if q['kind'] == 'and':
                assert len({r['output_bits'][i] for r in b}) == 1, 'B must fix each primitive AND'
                fixed_ands.append(i)
    for family, fields in case.get('expected', {}).items():
        for field, expected in fields.items():
            value = result[family]
            for component in field.split('.'):
                value = value[component]
            assert value == expected, (case['id'], family, field, value, expected)
    return dict(status='passed', assignments_A=len(rows), assignments_B=len(b),
                output_bits=len(mapping['outputs']), distinct_supports=len(supports),
                fixed_AND_positions_in_B=fixed_ands,
                output_kinds=dict(Counter(q['kind'] for q in mapping['outputs'])))


def replication_checks(cases, results):
    checked = []
    for group in sorted({c['replication_group'] for c in cases if 'replication_group' in c}):
        members = sorted([c for c in cases if c.get('replication_group') == group], key=lambda c:c['copies'])
        baseline = results[members[0]['id']]
        for case in members:
            result = results[case['id']]
            for key in ('A', 'B'):
                assert {k:v for k,v in result[key].items() if k != 'mobile_output_positions'} == {k:v for k,v in baseline[key].items() if k != 'mobile_output_positions'}
            assert result['prepared']['supports'] == baseline['prepared']['supports']
            assert len(result['prepared']['mapping']['outputs']) == case['copies']*len(baseline['prepared']['mapping']['outputs'])
            assert result['prepared']['weights'] == [case['copies']*w for w in baseline['prepared']['weights']]
            assert [(r['bits'],r['in_B'],r['C'],r['Y']) for r in result['rows']] == [(r['bits'],r['in_B'],r['C'],r['Y']) for r in baseline['rows']]
        checked.append(dict(group=group, copies=[c['copies'] for c in members], status='passed'))
    return checked


def fixtures(study, guard):
    case = dict(id='fixture', kind='algebraic', root=[0,1,2,3], original=[0,0,1,1],
                outputs=[dict(constant=1, origins=[0,1], kind='and'), dict(constant=1, origins=[2,3], kind='and')])
    result = study.analyse(case, guard); verify(case, result, guard)
    corruptions = []
    for name in ('row_count', 'C', 'B_membership', 'input_word', 'weight', 'map', 'expectation'):
        bad = copy.deepcopy(result)
        if name == 'row_count': bad['rows'].pop()
        elif name == 'C': bad['rows'][0]['C'] = '99'
        elif name == 'B_membership': bad['rows'][0]['in_B'] = False
        elif name == 'input_word': bad['rows'][0]['input_word'] = '1111'
        elif name == 'weight': bad['prepared']['weights'][0] += 1
        elif name == 'map': bad['prepared']['mapping']['outputs'][0]['origins'] = [0]
        else: bad['analytic_A_C_mean'] = '99'
        try: verify(case, bad, guard)
        except AssertionError: corruptions.append(name)
        else: raise AssertionError('Corruption accepted: '+name)
    bad_case = copy.deepcopy(case); bad_case['root'][0] = 8
    try: study.analyse(bad_case, guard)
    except AssertionError: corruptions.append('invalid_origin')
    else: raise AssertionError('Invalid origin accepted')
    copied = dict(id='copy_fixture', kind='algebraic', root=[0,1,0,1], original=[0,1],
                  outputs=[dict(constant=1, origins=[0,0,1], kind='and')])
    copy_result = study.analyse(copied, guard); verify(copied, copy_result, guard)
    copy_result['rows'][0]['input_word'] = '0111'
    try: verify(copied, copy_result, guard)
    except AssertionError: corruptions.append('one_copy_changed_alone')
    else: raise AssertionError('Incoherent single-copy mutation accepted')
    compensation = dict(id='compensation_fixture', kind='algebraic', root=[0,1,2,3], original=[0,0,1,1],
                        outputs=[dict(constant=1, origins=[a,b], kind='and') for a in range(4) for b in range(a+1,4)],
                        expected={'A':{'C.values':['1/6'], 'Y.values':['1/6'], 'mobile_output_positions':list(range(6))},
                                  'B':{'C.values':['1/6'], 'Y.values':['1/6'], 'mobile_output_positions':list(range(6))}})
    compensation_result = study.analyse(compensation, guard)
    verify(compensation, compensation_result, guard)
    return dict(status='passed', reference_A=6, reference_B=6, corruption_rejections=corruptions,
                compensation=dict(C='1/6', Y='1/6', mobile_output_positions=list(range(6))))
