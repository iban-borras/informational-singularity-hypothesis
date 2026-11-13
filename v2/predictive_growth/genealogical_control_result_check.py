"""B6eg separate finite reconstruction; imports no production study code."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import time
from v2.predictive_growth.coherent_arrangement_result_check import (
    ROOT, digest, reconstruct, inspect, edges, tables,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--prior', required=True, type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    load = lambda name: json.loads((args.run/name).read_text(encoding='utf8'))
    manifest = load('manifest.json')
    assert manifest['status'] == 'completed'
    for row in manifest['inputs']:
        assert digest(ROOT/row['path']) == row['sha256'], row['path']
    for name, row in manifest['artifacts'].items():
        path = args.run/name
        assert digest(path) == row['sha256'] and path.stat().st_size == row['bytes'], name
    observed = (0, 1)*4
    base = {a for a in product((0, 1), repeat=8) if a[:4].count(0) == a[4:].count(0) == 2}
    families = [base]
    for a, b in ((0, 4), (2, 6), (0, 2)):
        families.append({x for x in families[-1] if x[a] == x[b]})
    families.append({x for x in families[-1] if x[0] == 0})
    assert [len(x) for x in families] == [36, 18, 10, 2, 1]
    assert all(b < a for a, b in zip(families, families[1:]))
    assert all(observed in x for x in families)
    assert families[3] == {observed, (1, 0)*4}
    reference = None
    reference_tables = {}
    spectra = []
    for copies in (1, 2, 4):
        assert time.monotonic()-start < 120
        old = json.loads((args.prior/f'balanced_copies{copies}.json').read_text(encoding='utf8'))
        records = {tuple(row['assignment']): row for row in old['records']}
        assert len(records) == len(old['records']) == 36 and set(records) == base
        word, sites = reconstruct((1, 1, 1, 1), copies, observed)
        baseline, coherent = inspect(word, sites)
        assert coherent and baseline == old['baseline'] and sites == old['sites']
        physical, omitted = edges(sites)
        expected_support = [dict(context=g, lag=d, left=a, right=b, physical_count=n)
                            for (g, d, a, b), n in sorted(physical.items())]
        assert old['support'] == expected_support and not omitted
        support = [{k:v for k,v in row.items() if k != 'physical_count'} for row in expected_support]
        if reference is None:
            reference = support
        assert support == reference
        values = {}
        for a, row in records.items():
            literal, placed = reconstruct((1, 1, 1, 1), copies, a)
            certificate, coherent = inspect(literal, placed)
            assert literal == row['word'] and placed == sites and coherent
            assert {k:v for k,v in certificate.items() if k != 'labels'} == {k:v for k,v in baseline.items() if k != 'labels'}
            rebuilt = tables(physical, a)
            assert rebuilt == row['observations']
            values[a] = Fraction(rebuilt[0]['same']['numerator'], rebuilt[0]['same']['denominator'])
            if copies == 1:
                reference_tables[a] = rebuilt
            for actual, one in zip(rebuilt, reference_tables[a]):
                assert actual['physical_cells'] == [copies*n for n in one['physical_cells']]
                assert {k:v for k,v in actual.items() if k != 'physical_cells'} == {k:v for k,v in one.items() if k != 'physical_cells'}
        for j, family in enumerate(families):
            saved = load(f'copies{copies}_C{j}.json')
            assert len(saved['assignments']) == len(family)
            assert {tuple(a) for a in saved['assignments']} == family
            assert saved['feasible'] == len(family)
            counts = Counter(values[a] for a in family)
            spectrum = [dict(numerator=q.numerator, denominator=q.denominator, assignments=n) for q,n in sorted(counts.items())]
            assert saved['spectrum'] == spectrum
            assert saved['gate'] == ('viable' if j < 3 else 'score-constant' if j == 3 else 'locked')
            assert len(counts) > 1 if j < 3 else counts == {Fraction(0): len(family)}
            if copies == 1:
                spectra.append(spectrum)
            assert spectrum == spectra[j]
    replication = load('replication_and_nesting.json')
    assert replication['fixed_base_origin_support'] == reference
    assert replication['verified'] and not replication['observable_relabelled']
    assert load('gate_controls.json') == dict(unknown='unresolved', empty='invalid-empty', observed_outside='invalid-observed-outside')
    summary = load('summary.json')
    assert summary['cardinalities'] == [36, 18, 10, 2, 1]
    assert summary['historical_queries'] == summary['H_P_passes'] == 0
    assert not summary['historical_cohort_certified'] and not summary['historical_null_law_validated']
    receipt = dict(status='verified', source_sha256=digest(Path(__file__)), manifest_sha256=digest(args.run/'manifest.json'),
                   checked_inputs=len(manifest['inputs']), checked_artifacts=len(manifest['artifacts']),
                   complete_binary_candidates=256, reconstructed_base_assignments=108,
                   reconstructed_pair_tables=216, checked_level_cases=15,
                   nested_cardinalities=[36, 18, 10, 2, 1], spectra=spectra,
                   shared_helpers='Separate B6ef checker literal constructor, parser, paths and pair reconstruction; no producer imports',
                   elapsed_seconds=time.monotonic()-start)
    with args.receipt.open('x', encoding='utf8') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    print(f'B6eg separate checker VERIFIED: 15 cases, 108 words, 216 pair tables; {time.monotonic()-start:.3f}s')


if __name__ == '__main__':
    main()
