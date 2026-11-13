"""Separate B6ef saved-result reconstruction; does not import the producer."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
TEXTS = ('(0011(01)10)', '(0101(01)10)')
WEIGHTS = {'balanced': (1, 1, 1, 1), 'weighted': (1, 1, 2, 2), 'locked': (1, 2, 4, 8)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def tree(text):
    nodes, stack = {}, []
    for i, char in enumerate(text):
        if char == '(':
            nodes[i] = dict(parent=stack[-1] if stack else None, children=[], rank=1)
            if stack:
                nodes[stack[-1]]['children'].append(i)
            stack.append(i)
        elif char == ')':
            assert stack
            at = stack.pop()
            nodes[at]['stop'] = i + 1
            if stack:
                nodes[stack[-1]]['rank'] = max(nodes[stack[-1]]['rank'], nodes[at]['rank'] + 1)
        else:
            assert char in '01'
    assert not stack
    return nodes


def path_for(nodes, at):
    rows = []
    while (parent := nodes[at]['parent']) is not None:
        r = nodes[at]['rank']
        other = max([nodes[x]['rank'] for x in nodes[parent]['children'] if x != at] or [0])
        rows.append([r, nodes[parent]['rank'], other, r > other])
        if other > r:
            break
        at = parent
    return json.dumps(rows, separators=(',', ':'))


def reconstruct(weights, copies, labels):
    order = [i for row in range(max(weights)) for i in range(4) if weights[i] > row]
    word, sites = '', []
    for copy in range(copies):
        word += '('
        for context in (0, 1):
            word += '(' * (context + 1)
            for slot, origin in enumerate(order):
                origin += 4 * context
                word += '(0'
                start = len(word)
                word += TEXTS[labels[origin]]
                sites.append(dict(copy=copy, context=context, slot=slot, origin=origin, start=start, stop=len(word)))
                word += '1)'
            word += ')' * (context + 1)
        word += ')'
    return word, sites


def inspect(word, sites):
    nodes = tree(word)
    physical, origin_values, contexts, spans = Counter(), {}, {}, []
    for s in sites:
        at = s['start']
        assert nodes[at]['stop'] == s['stop']
        value = TEXTS.index(word[at:s['stop']])
        path = path_for(nodes, at)
        physical[path, value] += 1
        origin_values.setdefault(s['origin'], set()).add((path, value))
        contexts.setdefault(str(s['context']), set()).add(path)
        parent = nodes[at]['parent']
        spans.append((parent, nodes[parent]['stop']))
    spans.sort()
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert len(contexts) == 2 and all(len(x) == 1 for x in contexts.values())
    assert len(set.union(*contexts.values())) == 2
    masked = ''.join('b' if c.isdigit() else c for c in word)
    common = dict(mask_sha256=hashlib.sha256(masked.encode()).hexdigest().upper(),
                  chars=len(word), bits=word.count('0') + word.count('1'), ones=word.count('1'),
                  ranks={str(k): v for k, v in sorted(Counter(n['rank'] for n in nodes.values()).items())},
                  physical_inventory=[[p, v, n] for (p, v), n in sorted(physical.items())],
                  paths={k: next(iter(v)) for k, v in contexts.items()}, selected=len(sites))
    coherent = all(len(x) == 1 for x in origin_values.values())
    if coherent:
        values = {k: next(iter(v)) for k, v in origin_values.items()}
        counts = Counter(values.values())
        common['origin_inventory'] = [[p, v, n] for (p, v), n in sorted(counts.items())]
        common['labels'] = {str(k): v[1] for k, v in values.items()}
    return common, coherent


def edges(sites):
    physical, omitted = Counter(), Counter()
    for copy in sorted({s['copy'] for s in sites}):
        for context in (0, 1):
            members = sorted((s for s in sites if s['copy'] == copy and s['context'] == context), key=lambda s: s['start'])
            for lag in (1, 2):
                for i in range(len(members) - lag):
                    a, b = members[i]['origin'], members[i + lag]['origin']
                    if a == b:
                        omitted[context, lag] += 1
                    else:
                        physical[context, lag, a, b] += 1
    return physical, omitted


def tables(physical, assignment):
    rows = []
    for lag in (1, 2):
        groups, raw = {'0': [0]*4, '1': [0]*4}, [0]*4
        for (context, distance, a, b), count in physical.items():
            if distance == lag:
                cell = 2*assignment[a] + assignment[b]
                groups[str(context)][cell] += 1
                raw[cell] += count
        cells = [groups['0'][j]+groups['1'][j] for j in range(4)]
        rows.append(dict(lag=lag, by_context=groups, cells=cells, physical_cells=raw,
                         same=dict(numerator=cells[0]+cells[3], denominator=sum(cells)) if sum(cells) else None))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    load = lambda name: json.loads((args.run/name).read_text(encoding='utf8'))
    manifest = load('manifest.json')
    assert manifest['status'] == 'completed'
    for row in manifest['inputs']:
        assert digest(ROOT/row['path']) == row['sha256'], row['path']
    for name, row in manifest['artifacts'].items():
        assert digest(args.run/name) == row['sha256'], name
        assert (args.run/name).stat().st_size == row['bytes']
    cases, observations = {}, 0
    for name, weights in WEIGHTS.items():
        feasible = {a for a in product((0, 1), repeat=8) if a.count(0) == 4 and all(
            a[g:g+4].count(0) == 2 and sum(w for w, v in zip(weights, a[g:g+4]) if v == 0) == weights[0]+weights[2]
            for g in (0, 4))}
        assert len(feasible) == {'balanced': 36, 'weighted': 16, 'locked': 1}[name]
        for copies in (1, 2, 4):
            assert time.monotonic() - start < 120
            saved = load(f'{name}_copies{copies}.json')
            assert saved['weights'] == list(weights) and saved['copies'] == copies
            assert saved['candidates'] == 70 and saved['rejected'] == 70-len(feasible)
            assert saved['feasible'] == len(feasible)
            assert saved['status'] == ('locked-singleton' if len(feasible) == 1 else 'nontrivial')
            word, sites = reconstruct(weights, copies, (0, 1)*4)
            cert, coherent = inspect(word, sites)
            assert coherent and cert == saved['baseline'] and sites == saved['sites']
            physical, omitted = edges(sites)
            assert saved['support'] == [dict(context=g, lag=d, left=a, right=b, physical_count=n)
                                        for (g, d, a, b), n in sorted(physical.items())]
            assert saved['omitted_same_origin'] == [dict(context=g, lag=d, count=n) for (g, d), n in sorted(omitted.items())]
            assert len(saved['records']) == len(feasible)
            assert {tuple(r['assignment']) for r in saved['records']} == feasible
            rates = Counter()
            for row in saved['records']:
                a = tuple(row['assignment'])
                text, expected_sites = reconstruct(weights, copies, a)
                assert text == row['word'] and expected_sites == sites
                actual, coherent = inspect(text, sites)
                assert coherent and {k: v for k, v in actual.items() if k != 'labels'} == {k: v for k, v in cert.items() if k != 'labels'}
                rebuilt = tables(physical, a)
                assert rebuilt == row['observations']
                same = rebuilt[0]['same']
                assert same is not None
                rates[Fraction(same['numerator'], same['denominator'])] += 1
                observations += len(rebuilt)
            assert saved['spectrum'] == [dict(numerator=q.numerator, denominator=q.denominator, assignments=n) for q, n in sorted(rates.items())]
            mean = sum((q*n for q, n in rates.items()), Fraction())/len(feasible)
            assert saved['mean'] == dict(numerator=mean.numerator, denominator=mean.denominator)
            cases[name, copies] = saved
    for name in WEIGHTS:
        for copies in (2, 4):
            one = {tuple(r['assignment']): r['observations'] for r in cases[name, 1]['records']}
            for row in cases[name, copies]['records']:
                for base, repeated in zip(one[tuple(row['assignment'])], row['observations']):
                    assert repeated['physical_cells'] == [copies*n for n in base['physical_cells']]
                    assert {k:v for k,v in base.items() if k != 'physical_cells'} == {k:v for k,v in repeated.items() if k != 'physical_cells'}
    witness = load('sensitivity_witness.json')
    assert witness['shared_invariants'] == cases['balanced', 1]['baseline']
    for row, labels, expected in zip(witness['arrangements'], ([0, 0, 1, 1]*2, [0, 1, 0, 1]*2), ((Fraction(2, 3), Fraction()), (Fraction(), Fraction(1)))):
        assert row == next(r for r in cases['balanced', 1]['records'] if r['assignment'] == labels)
        assert tuple(Fraction(x['same']['numerator'], x['same']['denominator']) for x in row['observations']) == expected
    bad = load('incoherent_control.json')
    base, coherent = inspect(bad['word'], bad['sites'])
    changed, other = inspect(bad['changed_word'], bad['sites'])
    assert coherent and not other
    assert changed == {k:v for k,v in base.items() if k not in ('labels', 'origin_inventory')}
    summary = load('summary.json')
    assert summary['spectra'] == {name: cases[name, 1]['spectrum'] for name in WEIGHTS}
    assert summary['unique_orbits'] == {name: cases[name, 1]['feasible'] for name in WEIGHTS}
    receipt = dict(status='verified', source_sha256=digest(Path(__file__)), manifest_sha256=digest(args.run/'manifest.json'),
                   checked_inputs=len(manifest['inputs']), checked_artifacts=len(manifest['artifacts']),
                   cases=len(cases), reconstructed_assignments=observations//2, reconstructed_pair_tables=observations,
                   coherent_copy_invariance=True, neutral_incoherence_control=True, independent_producer_imports=False,
                   elapsed_seconds=time.monotonic()-start)
    with args.receipt.open('x', encoding='utf8') as handle:
        json.dump(receipt, handle, indent=2)
        handle.write('\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
