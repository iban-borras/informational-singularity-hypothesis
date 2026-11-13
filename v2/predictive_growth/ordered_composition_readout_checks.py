"""Read-only B5 result checks; no imports from the experiment implementation."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import median

import numpy as np


def union_size(intervals):
    end, total = -1, 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def expected_pairs(labels, strata):
    m = len(labels)
    if m < 2:
        return {}
    if strata is None:
        counts = Counter(labels)
        return {(a, b): n * (k - (a == b)) / (m * (m - 1))
                for a, n in counts.items() for b, k in counts.items()}
    groups = defaultdict(Counter)
    for label, group in zip(labels, strata):
        groups[group][label] += 1
    signatures = {g: tuple(sorted(c.items())) for g, c in groups.items()}
    # Strata are monotone; each group's internal edges number m_g - 1.
    assert all(a <= b for a, b in zip(strata, strata[1:]))
    signatures_count = Counter(signatures.values())
    boundaries = Counter((signatures[a], signatures[b])
                         for a, b in zip(strata, strata[1:]) if a != b)
    expected = defaultdict(float)
    for sig, frequency in signatures_count.items():
        size = sum(n for _, n in sig)
        for a, n in sig:
            for b, k in sig:
                expected[a, b] += frequency * n * (k - (a == b)) / size
    for (left, right), frequency in boundaries.items():
        ml, mr = sum(n for _, n in left), sum(n for _, n in right)
        for a, n in left:
            for b, k in right:
                expected[a, b] += frequency * n * k / (ml * mr)
    result = {pair: value / (m - 1) for pair, value in expected.items()}
    assert abs(fsum(result.values()) - 1) < 1e-10
    return result


def regular(row, name):
    ref = row['references'][name]
    return row['packages'] >= 64 and row['retained_types'] >= 2 and not any(
        f in ref['flags'] for f in ('reference-immobile', 'reference-empirically-flat'))


def aggregate(rows, name):
    good = [r for r in rows if regular(r, name)]
    refs = [r['references'][name] for r in good]
    deltas = [r['observed_minus_median'] for r in refs]
    above = sum(r['score'] > r['reference_max'] + 1e-12 for r in refs)
    below = sum(r['score'] < r['reference_min'] - 1e-12 for r in refs)
    return dict(total=len(rows), regular=len(good), above=above, below=below,
                within=len(good)-above-below,
                delta_median=median(deltas) if deltas else None,
                delta_min=min(deltas) if deltas else None,
                delta_max=max(deltas) if deltas else None,
                rare_min=min((r['rare_fraction'] for r in good), default=None),
                rare_max=max((r['rare_fraction'] for r in good), default=None))


def check(run):
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    summary = read(run / 'summary.json')
    rows = summary['ordered_rows']
    indexed = {(r['key'], r['q']): r for r in rows}
    primary = {}
    max_error, checked = 0., 0
    env_slots = defaultdict(Counter)
    for number, key in enumerate(sorted({r['key'] for r in rows}), 1):
        root = run / 'rows' / key
        payload = read(root / 'receipt.json')['payload']
        events = np.load(root / 'events.npy', allow_pickle=False)
        cuts = np.load(root / 'cuts.npy', allow_pickle=False)
        tables = read(root / 'word_tables.json')
        assert len(events) == payload['events']
        assert len(cuts) == payload['cuts']
        assert np.all(events[1:, 0] >= events[:-1, 1])
        assert int(np.sum(events[:, 1]-events[:, 0])) == payload['footprint_chars']
        assert int(np.sum(events[:, 3]-events[:, 2])) == payload['footprint_bits']
        ell = payload['ell']
        codes = []
        for e in events:
            span, rank, value = int(e[3]-e[2]), int(e[4]), int(e[5])
            rb = (rank-1).bit_length()
            sb = next((j for j, flag in enumerate((4*span < ell, 2*span < ell,
                      span < ell, span < 2*ell, span < 4*ell)) if flag), 5)
            codes.append((rb*6+sb)*2+value)
        codes = bytes(codes)
        primary[key] = {k: payload[k] for k in ('depth', 'ell', 'horizon',
            'phase_quarters', 'ownership', 'events', 'footprint_bits',
            'certified_genealogy_events', 'unknown_genealogy_events')}
        with np.load(root / 'instances.npz', allow_pickle=False) as packed:
            for q in (1, 4, 16, 64):
                row, table = indexed[key, q], tables[f'q{q:02d}']
                instances = packed[f'q{q:02d}']
                words = [codes[i:i+q] for i in range(0, len(codes)-q+1, q)]
                counts = Counter(words)
                retained = {w: i for i, w in enumerate(sorted(w for w, n in counts.items() if n >= 4))}
                labels = [retained.get(w, len(retained)) for w in words]
                assert labels == instances[:, 5].tolist()
                assert {d['word_hex']: d['count'] for d in table['dictionary']} == {
                    w.hex(): n for w, n in counts.items()}
                assert len(retained) == row['retained_types']
                assert len(labels) == row['packages']
                assert sum(n for w, n in counts.items() if w not in retained) == row['rare_words']
                assert instances[:, 4].tolist() == (instances[:, 2]//(16*ell)).tolist()
                pairs = Counter(zip(labels, labels[1:]))
                assert {(p['left'], p['right']): p['count'] for p in table['pairs']} == pairs
                strata = instances[:, 4].tolist()
                sizes = Counter(strata)
                env_slots[q]['rows'] += 1
                env_slots[q]['multiple_slot_rows'] += any(n > 1 for n in sizes.values())
                env_slots[q]['max_slots'] = max(env_slots[q]['max_slots'], max(sizes.values(), default=0))
                for name, groups in (('Rq', None), ('Rq-env', strata)):
                    ref = row['references'][name]
                    expected = expected_pairs(labels, groups)
                    score = 1-fsum(min(n/(len(labels)-1), expected.get(p, 0.))
                                   for p, n in pairs.items()) if len(labels) > 1 else None
                    assert (score is None) == (ref['score'] is None)
                    if score is not None:
                        error = abs(score-ref['score'])
                        max_error = max(error, max_error)
                        assert error < 1e-10, (key, q, name, score, ref['score'])
                    checked += 1
        if number % 144 == 0:
            print(f'Checked {number}/864 primary rows', flush=True)
    hybrid = []
    for item in summary['hybrid_rows']:
        root = run / 'hybrid' / item['key']
        payload = read(root / 'receipt.json')['payload']
        chunks = read(root / 'ledger.json')['chunks']
        pre, common = [], []
        for c in chunks:
            assert c['trim_support_symmetric_difference_chars'] == abs(
                c['hc_dropped_original_chars']-c['hb_dropped_original_chars'])
            for e in c['pretrim_events']:
                pre.append((e['start'], e['stop']))
                a = max(c['common_support_start'], e['start'])
                if a < e['stop']:
                    common.append((a, e['stop']))
        for label, intervals in (('pretrim_footprint', pre), ('common_partition', common)):
            assert union_size(intervals) == payload[f'{label}_union_chars']
            assert sum(b-a for a, b in intervals) == payload[f'{label}_multiplicity_chars']
        assert sum(c['common_support_partition_disagreement_bits'] for c in chunks) == payload['common_partition_multiplicity_bits']
        p = dict(payload)
        p['content_unequal_chunks'] = sum(not c['common_complete_units_content_equal'] for c in chunks)
        p['trim_different_chunks'] = sum(c['trim_support_symmetric_difference_chars'] > 0 for c in chunks)
        p['trim_difference_multiplicity_chars'] = sum(c['trim_support_symmetric_difference_chars'] for c in chunks)
        p['trim_difference_multiplicity_bits'] = sum(c['trim_support_symmetric_difference_bits'] for c in chunks)
        p['straddling_chunks'] = sum(c['common_start_straddling_hc_unit'] or c['common_start_straddling_hb_unit'] for c in chunks)
        hybrid.append(p)
    return dict(run=str(run), summary_sha256=hashlib.sha256((run/'summary.json').read_bytes()).hexdigest().upper(),
        checks=dict(primary_rows=len(primary), observed_scores=checked,
                    maximum_absolute_score_error=max_error, hybrid_ledgers=len(hybrid),
                    production_imports=0, reference_arrangements_recomputed=False),
        env_slots=dict(env_slots),
        by_depth_q={f'B{d}/q{q}/{n}': aggregate([r for r in rows if r['depth']==d and r['q']==q], n)
                    for d in (23, 24) for q in (1, 4, 16, 64) for n in ('Rq', 'Rq-env')},
        by_horizon={f'h{h}/{n}': aggregate([r for r in rows if r['horizon']==h], n)
                    for h in (1, 2, 4, 8, 16, 32) for n in ('Rq', 'Rq-env')},
        primary_rows=primary, hybrid_rows=hybrid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.run.resolve() in args.output.resolve().parents:
        parser.error('Output must be new and outside the immutable run')
    result = check(args.run)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result['checks'], sort_keys=True))
