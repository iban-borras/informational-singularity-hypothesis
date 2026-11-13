"""Retrospective B6 reductions from closed outputs; no executor/core imports."""
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from statistics import median

import numpy as np


EPS = 1e-12
PREDICTORS = ('M0', 'M1', 'MG', 'QA')
GROUPS = ('unknown-or-mixed', 'retained-prefix', 'first-frame-copy')


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest().upper()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(root, expected):
    require(sha(root/'manifest.json') == expected, 'Run manifest identity differs')
    manifest = read(root/'manifest.json')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.is_file() and p != root/'manifest.json'}
    require(actual == set(manifest['artifacts']), 'Run file inventory differs')
    for name, value in manifest['artifacts'].items():
        path = (root/name).resolve()
        require(root in path.parents and sha(path) == value, f'Artifact changed: {name}')
    identity = read(root/'identity.json')
    require(hashlib.sha256(canonical(identity)).hexdigest().upper() == manifest['identity_sha256'],
            'Run/identity binding differs')
    return manifest, identity


def near(actual, expected, label):
    if expected is None:
        require(actual is None, label)
    else:
        require(np.allclose(actual, expected, atol=1e-10, rtol=1e-12), label)


def reduce(losses, positions, tail=0):
    if not len(positions):
        return dict(n=0, losses=None, loss_sums=None, gain=None, smoothing_gain=None,
                    context_gain=None, tail_tokens=tail)
    values = losses[positions]
    means, sums = values.mean(axis=0).tolist(), values.sum(axis=0).tolist()
    return dict(n=len(positions), losses=means, loss_sums=sums,
                gain=means[1]-means[2], smoothing_gain=means[1]-means[3],
                context_gain=means[3]-means[2], tail_tokens=tail)


def score_check(stored, expected):
    require(stored['n'] == expected['n'], 'Score count differs')
    for name in ('losses', 'loss_sums', 'gain', 'smoothing_gain', 'context_gain'):
        near(stored[name], expected[name], f'Score {name} differs')
    if expected['n']:
        near(stored['gain'], stored['smoothing_gain']+stored['context_gain'], 'Additive gain differs')


def csv_check(stored, fields):
    for name, value in fields.items():
        text = stored[name]
        if value is None:
            require(text == '', f'CSV nonempty {name}')
        elif isinstance(value, (float, np.floating)):
            near(float(text), value, f'CSV {name} differs')
        else:
            require(text == str(value), f'CSV {name} differs')


def describe(rows):
    a = [r for r in rows if r['n']]
    result = dict(rows=len(rows), scored=len(a), empty=len(rows)-len(a),
                  answers_min=min((r['n'] for r in a), default=None),
                  answers_max=max((r['n'] for r in a), default=None),
                  fewer_than_32_answers=sum(r['n'] < 32 for r in a),
                  both_M1_QA_better=sum(r['gain'] > EPS and r['context_gain'] > EPS for r in a),
                  context_above_reference_max=sum(r['context_gain'] > r['reference_context_gain_max']+EPS for r in a),
                  positive_context_above_reference_max=sum(r['context_gain'] > EPS and
                      r['context_gain'] > r['reference_context_gain_max']+EPS for r in a))
    for name in ('gain', 'smoothing_gain', 'context_gain'):
        values = [r[name] for r in a]
        result.update({name+'_positive': sum(v > EPS for v in values),
                       name+'_negative': sum(v < -EPS for v in values),
                       name+'_zero': sum(abs(v) <= EPS for v in values),
                       name+'_min': min(values, default=None),
                       name+'_median': median(values) if values else None,
                       name+'_max': max(values, default=None)})
    return result


def table(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, key), **describe(grouped[key])) for key in sorted(grouped)]


def csv_bytes(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def analyse(prepared, evaluation, output, prepared_sha, evaluation_sha):
    prepared, evaluation, output = (Path(p).resolve() for p in (prepared, evaluation, output))
    require(all(output != p and p not in output.parents and output not in p.parents
                for p in (prepared, evaluation)), 'Readout output overlaps a frozen input')
    require(not output.exists(), 'Readout already exists; preserve it and use a new path')
    pm, pi = inventory(prepared, prepared_sha)
    em, ei = inventory(evaluation, evaluation_sha)
    require(pm['stage'] == 'prepare' and em['stage'] == 'evaluate', 'Stage pair differs')
    require(ei['prepared_manifest_sha256'] == prepared_sha and ei['prepared_identity_sha256'] == pm['identity_sha256'],
            'Frozen stage chain differs')
    require(ei['bindings'] == pi['bindings'] and len(ei['bindings']) == 144, 'Fixed panels differ')
    csv_rows = {}
    with (evaluation/'matrix.csv').open(newline='', encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            key = (r['key'], int(r['budget_bytes']), int(r['q']))
            require(key not in csv_rows, 'Duplicate matrix row')
            csv_rows[key] = r
    rows, cats, panels, identities = [], [], {}, []
    literal_errors = []
    for index, b in enumerate(ei['bindings']):
        key = b['key']
        train = read(prepared/'panels'/key/'checkpoint.json')
        target = read(evaluation/'panels'/key/'checkpoint.json')
        for record, identity, stage in ((train, pm['identity_sha256'], 'prepare'),
                                        (target, em['identity_sha256'], 'evaluate')):
            require(record['binding'] == b and record['identity_sha256'] == identity and record['stage'] == stage,
                    'Panel checkpoint chain differs')
            require(record['payload_sha256'] == hashlib.sha256(canonical(record['payload'])).hexdigest().upper(),
                    'Panel payload differs')
        p, t = target['payload'], train['payload']
        require(p['training_tokens'] == t['training_tokens'], 'Training count differs')
        require(t['target_payload_reads'] == 0, 'Preparation disclosed target reads')
        panels[key] = (p, t)
        a, budget_arrays = b['panel'], {}
        for model_record in t['models']:
            budget = model_record['budget_bytes']
            model = read(prepared/'panels'/key/model_record['filename'])
            require(model['training_tokens'] == t['training_tokens'] and sum(model['unigram']) == t['training_tokens'],
                    'Model training counts differ')
            require(len(canonical(model)) == model_record['retained_bytes'] <= budget, 'Retained budget differs')
            losses = np.load(evaluation/'panels'/key/f'losses-{budget}.npy', allow_pickle=False)
            groups = np.load(evaluation/'panels'/key/f'contexts-groups-{budget}.npy', allow_pickle=False)
            require(losses.shape == (p['target_tokens'], 4) and np.isfinite(losses).all() and np.all(losses >= 0),
                    'Loss trace shape/values differ')
            require(groups.shape == (len(losses), 2) and groups.dtype == np.dtype('int64'), 'Context/group shape differs')
            require(np.all((groups[:, 1] >= 0) & (groups[:, 1] <= 2)) and
                    np.all((groups[:, 0] >= -1) & (groups[:, 0] < len(model['contexts']))), 'Context/group bounds differ')
            budget_arrays[budget] = (losses, groups)
            lengths = np.array([len(c['word']) for c in model['contexts']]+[0], dtype=np.int64)
            state_hash = hashlib.sha256(canonical({k: v for k, v in model.items() if k != 'budget_bytes'})).hexdigest().upper()
            identities.append(dict(key=key, budget_bytes=budget, retained_bytes=len(canonical(model)),
                contexts=len(model['contexts']), max_retained_context_tokens=int(max(lengths)),
                predictive_state_sha256=state_hash))
            selected = [r for r in p['rows'] if r['budget_bytes'] == budget]
            require([r['q'] for r in selected] == [1, 4, 16, 64], 'Package domain differs')
            for r in selected:
                q, n = r['q'], len(losses)
                positions = np.arange(q, n//q*q, q, dtype=np.int64)
                positions = positions[positions >= 128]
                expected = reduce(losses, positions, n % q)
                score_check(r['original'], expected)
                near(r['original']['tail_tokens'], n % q, 'Tail differs')
                require(r['matched_context_answers'] == int(np.count_nonzero(groups[positions, 0] >= 0)),
                        'Matched context count differs')
                require([c['category'] for c in r['conditioning_categories']] == list(GROUPS), 'Copy categories differ')
                for kind, c in enumerate(r['conditioning_categories']):
                    local = positions[groups[positions, 1] == kind]
                    score_check(c, reduce(losses, local))
                    cats.append(dict(key=key, **a, budget_bytes=budget, q=q, category=c['category'],
                        n=c['n'], gain=c['gain'], smoothing_gain=c['smoothing_gain'], context_gain=c['context_gain'],
                        **{f'loss_sum_{name}': c['loss_sums'][i] if c['n'] else 0. for i, name in enumerate(PREDICTORS)}))
                require(sum(c['n'] for c in r['conditioning_categories']) == len(positions), 'Copy counts differ')
                require(sum(r['answer_copy_counts'].values()) == len(positions), 'Answer-only counts differ')
                refs = r['arrangements']
                require([v['seed'] for v in refs] == list(range(1, 32)), 'Reference seeds differ')
                for v in refs:
                    require(v['n'] == len(positions), 'Reference score count differs')
                    if v['n']:
                        means = np.array(v['losses'])
                        score_check(v, dict(n=v['n'], losses=means, loss_sums=means*v['n'],
                            gain=means[1]-means[2], smoothing_gain=means[1]-means[3], context_gain=means[3]-means[2]))
                    else:
                        score_check(v, expected)
                extrema = {}
                for name in ('gain', 'smoothing_gain', 'context_gain'):
                    values = [v[name] for v in refs if v['n']]
                    for label, fn in (('min', min), ('median', median), ('max', max)):
                        field = f'reference_{name}_{label}'
                        extrema[field] = fn(values) if values else None
                        near(r[field], extrema[field], f'Reference {field} differs')
                literal_errors.append(r['literal_max_error'])
                matched = lengths[groups[positions, 0]] if len(positions) else np.array([], dtype=np.int64)
                row = dict(key=key, **a, training_tokens=t['training_tokens'], target_tokens=n,
                    budget_bytes=budget, q=q, n=len(positions),
                    **{name: expected[name] for name in ('gain', 'smoothing_gain', 'context_gain')}, **extrema,
                    **{f'loss_{name}': expected['losses'][i] if len(positions) else None for i, name in enumerate(PREDICTORS)},
                    matched_context_answers=r['matched_context_answers'],
                    matched_context_tokens_median=float(np.median(matched)) if len(matched) else None,
                    matched_context_tokens_max=int(matched.max()) if len(matched) else None,
                    movable=r['movable'], distinct_arrangements=r['distinct_arrangements'],
                    reference_context_empirically_flat=r['reference_context_empirically_flat'],
                    scored_package_span_bits_min=r['scored_package_span_bits_min'],
                    scored_package_span_bits_max=r['scored_package_span_bits_max'])
                csv_check(csv_rows.pop((key, budget, q)), {k: v for k, v in row.items() if not k.startswith('matched_context_tokens_')})
                rows.append(row)
        panels[key] += (all(np.array_equal(budget_arrays[65536][i], budget_arrays[262144][i]) for i in (0, 1)),)
        if index % 24 == 23:
            print(f'[reduction] {index+1}/144 panels checked from stored loss traces', flush=True)
    require(not csv_rows and len(rows) == 1152, 'Matrix coverage differs')
    twins = []
    for key, (p, t, equal) in panels.items():
        if p['panel']['ownership'] == 'left':
            other, training, _ = panels[key.replace('-left-', '-right-')]
            twins.append(dict(key=key, training_equal=t['training_token_sha256'] == training['training_token_sha256'],
                              target_equal=p['target_token_sha256'] == other['target_token_sha256']))
    by_scale = table(rows, ('horizon', 'ell'))
    by_scale_budget_q = table(rows, ('horizon', 'ell', 'budget_bytes', 'q'))
    by_horizon_budget_q = table(rows, ('horizon', 'budget_bytes', 'q'))
    distributions = dict(all=describe(rows), by_horizon=table(rows, ('horizon',)),
        by_scale=by_scale, by_horizon_budget_q=by_horizon_budget_q,
        equal_budget_loss_and_context_panels=sum(v[2] for v in panels.values()),
        left_right_pairs=len(twins), left_right_training_token_twins=sum(r['training_equal'] for r in twins),
        left_right_target_token_twins=sum(r['target_equal'] for r in twins),
        distinct_training_target_token_pairs=len({(t['training_token_sha256'], p['target_token_sha256'])
                                                  for p, t, _ in panels.values()}),
        reported_literal_max_error=max(literal_errors),
        predictive_states_distinct=len({r['predictive_state_sha256'] for r in identities}),
        no_statistical_inference=True, independent_probability_replay=False,
        checks='full inventories, stage/checkpoint bindings, original loss reductions, categories, reference arithmetic and CSV')
    # These pooled categories are overlapping descriptive views, never independent samples.
    copy_summary = []
    grouped = defaultdict(list)
    for c in cats:
        grouped[(c['horizon'], c['budget_bytes'], c['q'], c['category'])].append(c)
    for key in sorted(grouped):
        members = grouped[key]
        count = sum(c['n'] for c in members)
        sums = [sum(c['loss_sum_'+name] for c in members) for name in PREDICTORS]
        copy_summary.append(dict(zip(('horizon', 'budget_bytes', 'q', 'category'), key), n=count,
            gain=(sums[1]-sums[2])/count if count else None,
            smoothing_gain=(sums[1]-sums[3])/count if count else None,
            context_gain=(sums[3]-sums[2])/count if count else None))
    output.mkdir(parents=True)
    artifacts = {'statistics.json': canonical(distributions), 'rows.csv': csv_bytes(rows),
                 'categories.csv': csv_bytes(cats), 'scale_budget_q.csv': csv_bytes(by_scale_budget_q),
                 'category_pools.csv': csv_bytes(copy_summary), 'model_states.json': canonical(identities),
                 'token_twins.json': canonical(twins)}
    for name, value in artifacts.items():
        (output/name).write_bytes(value)
    manifest = dict(outcome='retrospective-source-dependency-grammar-readout-completed',
        prepared_manifest_sha256=prepared_sha, evaluated_manifest_sha256=evaluation_sha,
        readout_code_sha256=sha(Path(__file__)), numpy=np.__version__, completed_utc=datetime.now(timezone.utc).isoformat(),
        artifacts={name: sha(output/name) for name in artifacts})
    (output/'manifest.json').write_bytes(canonical(manifest))
    print(json.dumps(distributions['all'], indent=2))
    print(f'Output: {output}\nManifest SHA-256: {sha(output/"manifest.json")}')
