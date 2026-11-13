"""Read-only B6d loss/copy/cost accounting; no model fit or token-array reads."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


CHANNELS = ('unchanged', 'anchor_f1', 'transport_f1', 'transport', 'transport_qa',
            'local_f1', 'local_family', 'local_mg', 'shared')
GAINS = dict(base_drift_gain=(1, 2), first_order_transport_gain=(0, 2),
    transport_gain=(0, 3), context_gain=(2, 3), qa_gain=(4, 3), A_T1=(5, 2),
    A_T2=(5, 3), E_U=(0, 6), E_T1=(2, 6), E_T2=(3, 6))
AXES = ('instrument', 'horizon', 'model', 'budget_bytes', 'target_scale', 'q')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest().upper()


def table(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def near(a, b):
    if a is None:
        assert b in (None, ''), (a, b)
    else:
        assert math.isclose(a, float(b), rel_tol=1e-10, abs_tol=1e-10), (a, b)


def read_rows(root, expected):
    manifest = load(root/'manifest.json')
    for file in ('identity.json', 'summary.json', 'rows.jsonl', 'aggregates.csv', 'portfolios.csv'):
        assert sha(root/file) == manifest['artifacts'][file], file
    with (root/'rows.jsonl').open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == expected == load(root/'summary.json')['rows']
    keys = [tuple(r[k] for k in (*AXES, 'phase_quarters', 'ownership')) for r in rows]
    assert len(set(keys)) == len(rows)
    for r in rows:
        assert r['channels'] == list(CHANNELS) and r['adequate_support'] == (r['n'] >= 1024)
        for metric, (a, b) in GAINS.items():
            near((r['sums'][a]-r['sums'][b])/r['n'] if r['n'] else None, r['contrasts'][metric])
        for part in r['diagnostics'].values():
            assert sum(x['n'] for x in part) == r['n']
            for j in range(9):
                near(math.fsum(x['sums'][j] for x in part), r['sums'][j])
    return rows


def summarize(group, adequate_only=False):
    selected = [r for r in group if r['n'] and (not adequate_only or r['adequate_support'])]
    n = sum(r['n'] for r in selected)
    result = dict(population='adequate' if adequate_only else 'all', panels=len(group),
        scored_panels=len(selected), answer_visits=n,
        min_answers=min((r['n'] for r in selected), default=None),
        max_answers=max((r['n'] for r in selected), default=None))
    for j, name in enumerate(CHANNELS):
        result[name+'_weighted'] = math.fsum(r['sums'][j] for r in selected)/n if n else None
        result[name+'_equal'] = math.fsum(r['sums'][j]/r['n'] for r in selected)/len(selected) if selected else None
    for metric, (a, b) in GAINS.items():
        result[metric+'_weighted'] = math.fsum(r['sums'][a]-r['sums'][b] for r in selected)/n if n else None
        result[metric+'_equal'] = math.fsum(r['contrasts'][metric] for r in selected)/len(selected) if selected else None
        result[metric+'_positive'] = sum(r['contrasts'][metric] > 0 for r in selected)
        if metric.startswith('E_'):
            result[metric+'_le_005'] = sum(r['contrasts'][metric] <= .05 for r in selected)
    for field in ('context_answers', 'known_symbols', 'anchor_known_transitions',
                  'reference_known_transitions', 'common_copy_matches', 'first_order_copy_matches'):
        result[field+'_fraction'] = sum(r[field] for r in selected)/n if n else None
    return result


def grouped(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in AXES)].append(r)
    return [dict(zip(AXES, key), **summarize(members, adequate))
            for key, members in sorted(groups.items()) for adequate in (False, True)]


def check_aggregates(root, groups):
    index = {tuple(str(r[k]) for k in (*AXES, 'population')): r for r in groups}
    original, seen = table(root/'aggregates.csv'), set()
    assert len(original) == len(groups)*len(GAINS)
    for r in original:
        pop = 'adequate' if r['adequate_only'] == 'True' else 'all'
        key = tuple(r[k] for k in AXES)+(pop,)
        g, metric = index[key], r['metric']
        assert (key, metric) not in seen
        seen.add((key, metric))
        assert g['answer_visits'] == int(r['answer_visits'])
        assert g['scored_panels'] == int(r['evaluable_panels'])
        assert g[metric+'_positive'] == int(r['positive_rows'])
        near(g[metric+'_weighted'], r['answer_weighted'])
        near(g[metric+'_equal'], r['equal_panel'])
        if metric.startswith('E_'):
            assert g[metric+'_le_005'] == int(r['within_band_rows'])


def copy_groups(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['q'] == 1:
            for book in ('common_anchor_copy', 'actual_first_order_copy'):
                for d in r['diagnostics'][book]:
                    groups[tuple(r[k] for k in AXES)+(book, d['region'], d['category'])].append(d)
    result = []
    for key, members in sorted(groups.items()):
        n = sum(d['n'] for d in members)
        sums = [math.fsum(d['sums'][j] for d in members) for j in range(9)]
        out = dict(zip((*AXES, 'book', 'region', 'category'), key), answer_visits=n)
        out.update({name+'_sum': sums[j] for j, name in enumerate(CHANNELS)})
        out.update({m: (sums[a]-sums[b])/n if n else None for m, (a, b) in GAINS.items()})
        result.append(out)
    return result


def portfolios(root, rows):
    axes = ('instrument', 'horizon', 'phase_quarters', 'ownership', 'model', 'budget_bytes', 'q')
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in axes)].append(r)
    output = []
    for key, members in sorted(groups.items()):
        scored = [r for r in members if r['n']]
        n = sum(r['n'] for r in scored)
        bundles = {r['bundle_sha256']: r['serving_bytes'] for r in members}
        out = dict(zip(axes, key), declared_targets=len(members), evaluable_targets=len(scored), answer_visits=n,
            transport_serving_bytes=sum(bundles.values()), local_serving_bytes=sum(r['local_bytes'] for r in members),
            shared_serving_bytes=max(r['shared_bytes'] for r in members),
            weighted_transport_excess=math.fsum(r['sums'][3]-r['sums'][6] for r in scored)/n if n else None,
            equal_target_transport_excess=math.fsum(r['contrasts']['E_T2'] for r in scored)/len(scored) if scored else None,
            weighted_transport_minus_shared=math.fsum(r['sums'][3]-r['sums'][8] for r in scored)/n if n else None,
            weighted_transport_minus_mg=math.fsum(r['sums'][3]-r['sums'][7] for r in scored)/n if n else None)
        output.append(out)
    index = {tuple(str(r[k]) for k in axes): r for r in output}
    original = table(root/'portfolios.csv')
    assert len(original) == len(output)
    for r in original:
        g = index[tuple(r[k] for k in axes)]
        for field in ('declared_targets', 'evaluable_targets', 'answer_visits',
                      'transport_serving_bytes', 'local_serving_bytes', 'shared_serving_bytes'):
            assert g[field] == int(r[field])
        for field in ('weighted_transport_excess', 'equal_target_transport_excess'):
            near(g[field], r[field])
    return output


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.run.resolve(), args.output.resolve()
    assert output != root and root not in output.parents and output not in root.parents
    assert not output.exists() or not any(output.iterdir()), 'Use a new derived-output directory'
    assert sha(root/'manifest.json') == args.manifest_sha256.upper()
    identity, review = load(root/'identity.json'), load(args.review)
    assert review['status'] == 'verified' and review['rows'] == 6144
    assert review['manifest_sha256'] == args.manifest_sha256.upper()
    assert all(review[k] for k in ('full_probability_replay', 'full_copy_replay',
                                 'full_source_count_replay', 'full_paired_reductions'))
    print('[readout] Complete B6d saved ledgers; no model fit, token arrays or snapshots', flush=True)
    rows = read_rows(root, 6144)
    groups = grouped(rows)
    check_aggregates(root, groups)
    source = Path(identity['prepared_run'])
    assert sha(source/'manifest.json') == identity['prepared_manifest_sha256']
    source_rows = read_rows(source, 1024)
    source_groups = grouped(source_rows)
    check_aggregates(source, source_groups)
    costs = portfolios(root, rows)
    outputs = dict(grouped_contrasts=groups, source_diagnostic_groups=source_groups,
        primary_groups=[r for r in groups if r['target_scale'] == 26 and r['q'] == 1],
        copy_q1=copy_groups(rows), portfolio_losses=costs)
    output.mkdir(parents=True, exist_ok=True)
    for name, values in outputs.items():
        write_csv(output/(name+'.csv'), values)
    inputs = {str(root/file): sha(root/file) for file in ('manifest.json', 'identity.json',
        'summary.json', 'rows.jsonl', 'aggregates.csv', 'portfolios.csv')}
    inputs.update({str(source/file): sha(source/file) for file in ('manifest.json', 'rows.jsonl', 'aggregates.csv')})
    inputs[str(args.review.resolve())] = sha(args.review)
    record = dict(run=str(root), inputs=inputs, code_sha256=sha(__file__), python=sys.version,
        rows=len(rows), empty_rows=sum(not r['n'] for r in rows), source_diagnostic_rows=len(source_rows),
        full_aggregate_reduction=True, full_partition_conservation=True, full_portfolio_accounting=True,
        source_diagnostic_independent_probability_replay=False, no_model_fit=True,
        outputs={name+'.csv': sha(output/(name+'.csv')) for name in outputs})
    (output/'accounting.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'[completed] {len(rows):,} target rows + {len(source_rows):,} source diagnostic rows; '
          f'all aggregations/partitions/portfolios reconciled\nOutput: {output}', flush=True)


if __name__ == '__main__':
    main()
