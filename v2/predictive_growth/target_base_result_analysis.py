"""Read-only B6e accounting from verified ledgers; no model or token-array reads."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


CHANNELS = ('unchanged', 'anchor_f1', 'transport_f1', 'transport', 'transport_qa',
            'local_f1', 'local_family', 'local_mg', 'shared', 'qstar', 'pstar', 'qastar')
GAINS = dict(base_drift_gain=(1, 2), first_order_transport_gain=(0, 2), transport_gain=(0, 3),
    context_gain=(2, 3), qa_gain=(4, 3), A_T1=(5, 2), A_T2=(5, 3), E_U=(0, 6),
    E_T1=(2, 6), E_T2=(3, 6), Cstar=(9, 10), Kstar=(11, 10), Delta_base=(3, 10),
    Estar=(10, 6), Dstar=(9, 5), Astar=(5, 10))
AXES = ('instrument', 'horizon', 'model', 'budget_bytes', 'target_scale', 'q')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest().upper()


def csvrows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def near(a, b):
    if a is None:
        if b not in (None, ''):
            raise ValueError('Empty mean differs')
    elif b in (None, '') or not math.isclose(a, float(b), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f'Accounting differs: {a} versus {b}')


def summarize(members, adequate=False):
    rows = [r for r in members if r['n'] and (not adequate or r['adequate_support'])]
    n = sum(r['n'] for r in rows)
    result = dict(population='adequate' if adequate else 'all', panels=len(members),
        scored_panels=len(rows), answer_visits=n,
        min_answers=min((r['n'] for r in rows), default=None), max_answers=max((r['n'] for r in rows), default=None))
    for j, name in enumerate(CHANNELS):
        result[name+'_weighted'] = math.fsum(r['sums'][j] for r in rows)/n if n else None
        result[name+'_equal'] = math.fsum(r['sums'][j]/r['n'] for r in rows)/len(rows) if rows else None
    for name, (a, b) in GAINS.items():
        values = [r['contrasts'][name] for r in rows]
        result[name+'_weighted'] = math.fsum(r['sums'][a]-r['sums'][b] for r in rows)/n if n else None
        result[name+'_equal'] = math.fsum(values)/len(values) if values else None
        result[name+'_positive'] = sum(v > 0 for v in values)
        if name.startswith('E'):
            result[name+'_band'] = sum(v <= .05 for v in values)
    for name in ('context_answers', 'fallback_answers', 'qstar_known_symbols', 'qstar_known_transitions'):
        result[name] = sum(r[name] for r in rows)
        result[name+'_fraction'] = result[name]/n if n else None
    result.update(joint_positive=sum(r['contrasts']['Cstar'] > 0 and r['contrasts']['Kstar'] > 0 for r in rows),
        zero_context_band=sum(r['contrasts']['Estar'] <= .05 and r['context_answers'] == 0 for r in rows),
        active_context_band=sum(r['contrasts']['Estar'] <= .05 and r['context_answers'] > 0 for r in rows),
        non_f1_band=sum(r['contrasts']['Estar'] <= .05 and r['model'] != 'F1' for r in rows))
    return result


def accounting(root, rows):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in AXES)].append(r)
    grouped = [dict(zip(AXES, key), **summarize(members, adequate))
               for key, members in sorted(groups.items()) for adequate in (False, True)]
    index = {tuple(str(g[k]) for k in AXES)+(g['population'],): g for g in grouped}
    aggregate = csvrows(root/'aggregates.csv')
    if len(aggregate) != len(grouped)*len(GAINS):
        raise ValueError('Aggregate domain differs')
    seen = set()
    for r in aggregate:
        key = tuple(r[k] for k in AXES)+('adequate' if r['adequate_only'] == 'True' else 'all',)
        metric, g = r['metric'], index[key]
        if (key, metric) in seen or metric not in GAINS:
            raise ValueError('Aggregate duplicate/metric differs')
        seen.add((key, metric))
        near(g[metric+'_weighted'], r['answer_weighted'])
        near(g[metric+'_equal'], r['equal_panel'])
        if (g['scored_panels'], g['answer_visits'], g[metric+'_positive']) != (
                int(r['evaluable_panels']), int(r['answer_visits']), int(r['positive_rows'])):
            raise ValueError('Aggregate counts differ')
        if metric.startswith('E') and g[metric+'_band'] != int(r['within_band_rows']):
            raise ValueError('Band counts differ')
    flat = csvrows(root/'contrasts.csv')
    if len(flat) != len(rows):
        raise ValueError('Flat row count differs')
    for c, r in zip(flat, rows):
        for k in AXES+('phase_quarters', 'ownership', 'n'):
            if c[k] != str(r[k]):
                raise ValueError('Flat row identity differs')
        for name in GAINS:
            near(r['contrasts'][name], c[name])
    return grouped


def copy_groups(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['q'] == 1:
            for book in ('common_anchor_copy', 'actual_first_order_copy'):
                for d in r['diagnostics'][book]:
                    groups[tuple(r[k] for k in AXES)+(book, d['region'], d['category'])].append(d)
    result = []
    for key, members in sorted(groups.items()):
        n = sum(r['n'] for r in members)
        sums = [math.fsum(r['sums'][j] for r in members) for j in range(12)]
        result.append(dict(zip((*AXES, 'book', 'region', 'category'), key), answer_visits=n,
            contrasts={m: (sums[a]-sums[b])/n if n else None for m, (a, b) in GAINS.items()}))
    return result


def portfolios(root, rows):
    axes = ('instrument', 'horizon', 'phase_quarters', 'ownership', 'model', 'budget_bytes', 'q')
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in axes)].append(r)
    result = []
    original = {tuple(str(c[k]) for k in axes): c for c in csvrows(root/'portfolios.csv')}
    if len(original) != len(groups):
        raise ValueError('Portfolio domain differs')
    for key, members in sorted(groups.items()):
        selected = [r for r in members if r['n']]
        n = sum(r['n'] for r in selected)
        bundles = {r['bundle_sha256']: r['serving_bytes'] for r in members}
        result.append(dict(zip(axes, key), declared_targets=len(members), evaluable_targets=len(selected), answer_visits=n,
            diagnostic_serving_bytes=sum(bundles.values()), local_serving_bytes=sum(r['local_bytes'] for r in members),
            supplied_base_bytes=sum(r['supplied_base_bytes'] for r in members),
            weighted_excess=math.fsum(r['sums'][10]-r['sums'][6] for r in selected)/n if n else None,
            equal_target_excess=math.fsum(r['contrasts']['Estar'] for r in selected)/len(selected) if selected else None))
        c = original[tuple(map(str, key))]
        for k in ('declared_targets', 'evaluable_targets', 'answer_visits', 'diagnostic_serving_bytes', 'local_serving_bytes'):
            if result[-1][k] != int(c[k]):
                raise ValueError('Portfolio cost/count differs')
        for k in ('weighted_excess', 'equal_target_excess'):
            near(result[-1][k], c[k])
    return result


def analyze(root, expected, review_path):
    root = Path(root).resolve()
    if sha(root/'manifest.json') != expected.upper():
        raise ValueError('Evaluation manifest differs')
    manifest, review = read(root/'manifest.json'), read(review_path)
    if (review.get('status') != 'verified' or review.get('rows') != 6144
            or review.get('manifest_sha256') != expected.upper()
            or not all(review.get(k) for k in ('full_probability_replay', 'full_copy_replay',
                                               'full_source_count_replay', 'full_paired_reductions'))):
        raise ValueError('Independent evaluation verification missing')
    files = ('identity.json', 'summary.json', 'rows.jsonl', 'contrasts.csv', 'aggregates.csv', 'portfolios.csv', 'budget.json')
    hashes = {f: sha(root/f) for f in files}
    if any(hashes[f] != manifest['artifacts'][f] for f in files):
        raise ValueError('Readout input identity differs')
    with (root/'rows.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    keys = [tuple(r[k] for k in (*AXES, 'phase_quarters', 'ownership')) for r in rows]
    if len(rows) != 6144 or len(set(keys)) != 6144:
        raise ValueError('Unique row domain differs')
    for r in rows:
        if r['channels'] != list(CHANNELS) or r['adequate_support'] != (r['n'] >= 1024):
            raise ValueError('Channel/support schema differs')
        for name, (a, b) in GAINS.items():
            near((r['sums'][a]-r['sums'][b])/r['n'] if r['n'] else None, r['contrasts'][name])
        if r['n']:
            local_gap = (r['sums'][5]-r['sums'][6])/r['n']
            near(r['contrasts']['Estar'], r['contrasts']['Dstar']-r['contrasts']['Cstar']+local_gap)
            near(r['contrasts']['Delta_base'], r['contrasts']['E_T2']-r['contrasts']['Estar'])
            near(0., r['contrasts']['Dstar'])
        for part in r['diagnostics'].values():
            if sum(d['n'] for d in part) != r['n']:
                raise ValueError('Partition count differs')
            for j in range(12):
                near(math.fsum(d['sums'][j] for d in part), r['sums'][j])
    primary = {str(h): summarize([r for r in rows if (r['horizon'], r['target_scale'], r['q']) == (h, 26, 1)])
               for h in (16, 32)}
    support = []
    for h in (16, 32):
        for f in range(26, 37, 2):
            for q in (1, 4, 16, 64):
                # These 8 F1/64 records give support once per overlapping view,
                # not once for every duplicated model and budget.
                selected = [r for r in rows if (r['horizon'], r['target_scale'], r['q'], r['model'], r['budget_bytes']) == (h, f, q, 'F1', 65536)]
                support.append(dict(horizon=h, target_scale=f, q=q, **summarize(selected)))
    exceptions = [dict({k: r[k] for k in (*AXES, 'phase_quarters', 'ownership', 'n', 'adequate_support', 'context_answers')},
        **{m: r['contrasts'][m] for m in ('Cstar', 'Kstar', 'Estar', 'Delta_base')}) for r in rows if r['n']
        and r['contrasts']['Cstar'] > 0 and r['contrasts']['Kstar'] > 0]
    return dict(schema_version=1, source_run=str(root), manifest_sha256=expected.upper(),
        review_sha256=sha(review_path), input_sha256=hashes, reducer_sha256=sha(__file__), python=sys.version,
        rows=len(rows), nonempty_rows=sum(r['n'] > 0 for r in rows), primary=primary,
        groups=accounting(root, rows), support=support, joint_positive_rows=exceptions,
        copies=copy_groups(rows), portfolios=portfolios(root, rows),
        checks=dict(primitive_losses=True, partitions=True, original_csv_reductions=True,
                    cost_deduplication=True, loss_identities=True),
        scope='Retrospective descriptive accounting; no fits or new source arrays')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output, root = args.output.resolve(), args.run.resolve()
    if output == root or root in output.parents or output in root.parents or output.exists():
        parser.error('Use a new accounting file outside the immutable run')
    result = analyze(root, args.manifest_sha256, args.review)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, sort_keys=True, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    print(f'B6e accounting reconciled: {result["rows"]} rows; {result["nonempty_rows"]} nonempty\n'
          f'Output: {output}\nSHA-256: {sha(output)}')


if __name__ == '__main__':
    main()
