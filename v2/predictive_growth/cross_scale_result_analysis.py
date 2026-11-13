"""Post-readout B6c accounting; reads saved results only, never fits models."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


CHANNELS = ('prediction', 'own_m0', 'own_f1', 'qa', 'local_m0', 'local_f1', 'local_family')
METRICS = ('A', 'G', 'K', 'E', 'D')
AXES = ('instrument', 'source_scale', 'target_scale', 'model', 'budget_bytes', 'horizon')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest().upper()


def adequate(row):
    return not row['sparse_support'] and not row['sparse_training']


def summarize(group):
    scored = [r for r in group if r['n']]
    n = sum(r['n'] for r in scored)
    out = dict(panels=len(group), scored_panels=len(scored), n=n)
    for metric in METRICS:
        out[metric+'_weighted'] = math.fsum(r[metric]*r['n'] for r in scored)/n if n else None
        out[metric+'_equal'] = math.fsum(r[metric] for r in scored)/len(scored) if scored else None
        out[metric+'_positive'] = sum(r[metric] > r[metric+'_tolerance'] for r in scored)
        out[metric+'_negative'] = sum(r[metric] < -r[metric+'_tolerance'] for r in scored)
    for name in CHANNELS:
        out[name+'_mean'] = math.fsum(r[name+'_sum'] for r in scored)/n if n else None
    for field in ('context_answers', 'known_symbol_answers', 'known_transition_answers', 'copy_matches'):
        out[field+'_fraction'] = sum(r[field] for r in scored)/n if n else None
    for eps in (0, .01, .05):
        out['E_le_'+str(eps)] = sum(r['E'] <= (r['E_tolerance'] if eps == 0 else eps) for r in scored)
    return out


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--review', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if output == run or run in output.parents:
        raise ValueError('Derived accounting must be outside the frozen run')
    output.mkdir(parents=True, exist_ok=True)
    identity, review = load(run/'identity.json'), load(args.review)
    assert review['status'] == 'verified' and review['rows'] == 102528
    assert review['manifest_sha256'] == digest(run/'manifest.json')
    assert all(review[k] for k in ('full_copy_replay', 'full_probability_replay', 'full_retained_segment_counts'))
    rows, copy_groups = [], defaultdict(lambda: dict(n=0, sums=[0.0]*7))
    for key in identity['keys']:
        with (run/'panels'/key/'rows.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                diag = r.pop('diagnostics')
                rows.append(r)
                if r['q'] != 1 or not (r['instrument'] == 'shared' or r['source_scale'] == r['target_scale']):
                    continue
                for d in diag['copy']:
                    k = tuple(r[a] for a in AXES)+(d['region'], d['category'])
                    g = copy_groups[k]
                    g['n'] += d['n']
                    g['sums'] = [a+b for a, b in zip(g['sums'], d['sums'])]
    assert len(rows) == review['rows']
    groups = defaultdict(list)
    for r in rows:
        for population in ('all', 'adequate'):
            if population == 'adequate' and not adequate(r):
                continue
            groups[(population, *[str(r[a]) for a in AXES], r['q'])].append(r)
    grouped = [dict(zip(('population', *AXES, 'q'), k), **summarize(g)) for k, g in sorted(groups.items())]
    # Independent accounting of the published aggregations, not another replay.
    index = {tuple(str(r[a]) for a in ('population', *AXES, 'q')): r for r in grouped}
    with (run/'aggregates.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            got = index[tuple(r[a] for a in ('population', *AXES, 'q'))]
            assert got['n'] == int(r['n'])
            for m in METRICS:
                for old, new in (('answer_weighted', 'weighted'), ('equal_panel', 'equal')):
                    a, b = r[m+'_'+old], got[m+'_'+new]
                    assert (not a and b is None) or math.isclose(float(a), b, rel_tol=1e-12, abs_tol=1e-11)
    write_csv(output/'grouped_contrasts.csv', grouped)
    copies = []
    for k, g in sorted(copy_groups.items(), key=lambda v: str(v[0])):
        n, sums = g['n'], g['sums']
        p, _, own, qa, _, local, family = sums
        copies.append(dict(zip((*AXES, 'region', 'category'), k), n=n,
            **{c+'_sum': v for c, v in zip(CHANNELS, sums)},
            G=(own-p)/n if n else None, K=(qa-p)/n if n else None,
            A=(local-p)/n if n else None, E=(p-family)/n if n else None))
    write_csv(output/'copy_q1_shared_and_diagonal.csv', copies)
    primary = [r for r in rows if r['instrument'] == 'shared' and r['target_scale'] == 26 and r['q'] == 1]
    write_csv(output/'primary_shared_rows.csv', primary)
    portfolios = []
    serving = defaultdict(list)
    for r in rows:
        if r['q'] == 1 and (r['instrument'] == 'shared' or r['source_scale'] == r['target_scale']):
            serving[(r['instrument'], r['model'], r['budget_bytes'], r['horizon'], r['phase_quarters'], r['ownership'])].append(r)
    for p in load(run/'portfolios.json'):
        base = {k: v for k, v in p.items() if k != 'routing'}
        for population in ('all', 'adequate'):
            chosen = {}
            for instrument in ('shared', 'matrix'):
                key = (instrument, *[p[k] for k in ('model', 'budget_bytes', 'horizon', 'phase_quarters', 'ownership')])
                chosen[instrument] = {r['target_scale']: r for r in serving[key] if r['n'] and
                    r['target_scale'] in p['routing']['scales'] and (population == 'all' or adequate(r))}
            assert chosen['shared'].keys() == chosen['matrix'].keys()
            scales = list(chosen['shared'])
            shared, local = [chosen['shared'][f] for f in scales], [chosen['matrix'][f] for f in scales]
            n = sum(r['n'] for r in shared)
            assert n == sum(r['n'] for r in local)
            portfolios.append(dict(**base, population=population, evaluable_scales=' '.join(map(str, sorted(scales))), n=n,
                E_weighted=math.fsum(a['prediction_sum']-b['prediction_sum'] for a,b in zip(shared,local))/n if n else None,
                E_scale_macro=math.fsum(a['loss_mean']-b['loss_mean'] for a,b in zip(shared,local))/len(scales) if scales else None))
    write_csv(output/'portfolio_losses.csv', portfolios)
    pooling = []
    for slot in sorted((Path(identity['prepared_run'])/'panels').iterdir()):
        if not slot.is_dir():
            continue
        segments = load(slot/'segments.json')
        n = sum(s['tokens'] for s in segments)
        for s in segments:
            pooling.append(dict(slot=slot.name, exponent=s['exponent'], tokens=s['tokens'], fraction=s['tokens']/n))
    write_csv(output/'pooling.csv', pooling)
    report = dict(rows=len(rows), review=review, aggregation_recomputed=True,
        retrospective=True, no_statistical_inference=True, snapshot_reads=0,
        input_manifest=digest(run/'manifest.json'), review_file_sha256=digest(args.review),
        script_sha256=digest(Path(__file__)), outputs={p.name: digest(p) for p in sorted(output.glob('*.csv'))})
    (output/'accounting.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
