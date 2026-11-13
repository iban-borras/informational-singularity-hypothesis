"""Independent CSV/loss accounting of closed B6a outputs; no executor imports."""
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


EPS = 1e-12
LOSSES = ['loss_sum_'+p for p in ('M0', 'M1', 'MG', 'QA')]
SUMS = ['n', *LOSSES, 'raw_gain_sum', 'smoothing_gain_sum', 'context_gain_sum',
        'gain_positive', 'gain_negative', 'gain_zero',
        *[u+'_'+s+'_sum' for u in ('char', 'bit') for s in ('union', 'hull', 'gap')]]
TEXT = {'key', 'ownership', 'word', 'decoded_word', 'region', 'partition'}
INTS = {'ell', 'horizon', 'phase_quarters', 'budget_bytes', 'training_tokens',
        'target_tokens', 'q', 'context_tokens', 'context_id', 'training_mass',
        'n', 'gain_positive', 'gain_negative', 'gain_zero'}


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest().upper()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def near(a, b, label):
    require(np.isclose(a, b, rtol=1e-12, atol=1e-9), label)


def inventory(root, expected):
    root = Path(root).resolve()
    require(sha(root/'manifest.json') == expected, 'Manifest identity differs')
    manifest = read(root/'manifest.json')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.is_file() and p != root/'manifest.json'}
    require(actual == set(manifest['artifacts']), 'Inventory differs')
    for name, value in manifest['artifacts'].items():
        path = (root/name).resolve()
        require(root in path.parents and sha(path) == value, 'Artifact differs: '+name)
    identity = read(root/'identity.json')
    require(hashlib.sha256(canonical(identity)).hexdigest().upper() == manifest['identity_sha256'],
            'Run identity binding differs')
    return manifest, identity


def table(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            yield {k: v if k in TEXT else None if v == '' else
                   int(v) if k in INTS or k.startswith(('char_', 'bit_')) else float(v)
                   for k, v in row.items()}


def key(row):
    return row['key'], row['budget_bytes'], row['q']


def valid(row):
    n = row['n']
    require(n >= 0 and row['gain_positive']+row['gain_negative']+row['gain_zero'] == n,
            'Sign counts differ')
    for name in LOSSES:
        require(np.isfinite(row[name]) and row[name] >= 0, 'Invalid loss sum')
    near(row['raw_gain_sum'], row[LOSSES[1]]-row[LOSSES[2]], 'Raw gain differs')
    near(row['smoothing_gain_sum'], row[LOSSES[1]]-row[LOSSES[3]], 'Smoothing gain differs')
    near(row['context_gain_sum'], row[LOSSES[3]]-row[LOSSES[2]], 'Context gain differs')
    if n:
        near(row['context_gain'], row['context_gain_sum']/n, 'Context mean differs')
    else:
        require(row['context_gain'] is None, 'Empty mean is not null')
    for unit in ('char', 'bit'):
        require(row[unit+'_hull_sum'] == row[unit+'_union_sum']+row[unit+'_gap_sum'],
                'Support sums differ')


def pooled(rows):
    result = {k: (sum if k in INTS or k.startswith(('char_', 'bit_')) else math.fsum)(r[k] for r in rows)
              for k in SUMS}
    result['context_gain'] = result['context_gain_sum']/result['n'] if result['n'] else None
    return result


def conservation(parts, whole):
    total = pooled(parts)
    for name in SUMS:
        if name in INTS or name.startswith(('char_', 'bit_')):
            require(total[name] == whole[name], 'Partition count/support differs: '+name)
        elif name.endswith('_gain_sum'):
            first, second = {'raw_gain_sum': (LOSSES[1], LOSSES[2]),
                             'smoothing_gain_sum': (LOSSES[1], LOSSES[3]),
                             'context_gain_sum': (LOSSES[3], LOSSES[2])}[name]
            # A difference inherits absolute uncertainty from BOTH loss sums.
            bound = sum(1e-9+1e-12*abs(whole[x]) for x in (first, second))
            for r in [*parts, whole]:
                near(r[name], r[first]-r[second], 'Derived gain is not its loss difference')
            bound += sum(abs(r[name]-(r[first]-r[second])) for r in [*parts, whole])
            bound += np.finfo(float).eps*(len(parts)+2)*sum(
                abs(r[x]) for r in [*parts, whole] for x in (name, first, second))
            require(abs(total[name]-whole[name]) <= bound, 'Derived gain conservation differs: '+name)
        else:
            near(total[name], whole[name], 'Partition loss/gain differs: '+name)


def csv_bytes(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def analyse(root, output, expected):
    root, output = Path(root).resolve(), Path(output).resolve()
    require(root != output and root not in output.parents and output not in root.parents,
            'Output overlaps closed input')
    require(not output.exists(), 'Preserve the existing readout; use a new directory')
    manifest, identity = inventory(root, expected)
    require(manifest['outcome'] == 'descriptive-frozen-word-cartography-completed', 'Wrong outcome')
    grouped = {}
    for name in ('rows', 'lengths', 'ancestry', 'words'):
        groups = defaultdict(list)
        for row in table(root/(name+'.csv')):
            valid(row)
            groups[key(row)].append(row)
        grouped[name] = groups
    whole = grouped['rows']
    require(all(len(v) == 1 for v in whole.values()), 'Duplicate whole row')
    for name in ('lengths', 'ancestry', 'words'):
        require(set(grouped[name]) == set(whole), 'Incomplete '+name+' domain')
        for k, parts in grouped[name].items():
            conservation(parts, whole[k][0])
            labels = [('context_id',), ('context_tokens',), ('region', 'partition')][
                ('words', 'lengths', 'ancestry').index(name)]
            require(len({tuple(r[x] for x in labels) for r in parts}) == len(parts),
                    'Duplicate partition labels')
    panels, candidate_counts = [], defaultdict(int)
    for number, binding in enumerate(identity['bindings']):
        panel_key = binding['key']
        for budget in (65536, 262144):
            relative = f'panels/{panel_key}/losses-{budget}.npy'
            path = Path(identity['inputs']['evaluated'])/relative
            require(sha(path) == identity['evaluated_artifacts'][relative], 'Frozen loss trace differs')
            losses = np.load(path, mmap_mode='r', allow_pickle=False)
            with np.load(root/'panels'/panel_key/f'diagnostics-{budget}.npz', allow_pickle=False) as archive:
                diag, columns = archive['diagnostics'], archive['columns'].tolist()
            require(columns == read(root/'summary.json')['diagnostics_columns'], 'Diagnostic schema differs')
            require(np.array_equal(diag[:, 0], np.arange(128, len(losses))), 'Diagnostic positions differ')
            for name in ('answer_coordinate_candidates', 'answer_typed_candidates',
                         'word_coordinate_candidates', 'word_typed_candidates', 'ambiguous_word'):
                values = diag[:, columns.index(name)]
                for label, mask in (('unknown', values < 0), ('zero', values == 0), ('positive', values > 0)):
                    candidate_counts[name+'_'+label] += int(np.count_nonzero(mask))
                candidate_counts[name+'_multiple'] += int(np.count_nonzero(values > 1))
            for q in (1, 4, 16, 64):
                k = panel_key, budget, q
                r = whole[k][0]
                ix = np.arange(q, len(losses)//q*q, q)
                ix = ix[ix >= 128]
                values = losses[ix]
                require(r['n'] == len(ix), 'Original loss position count differs')
                for i, name in enumerate(LOSSES):
                    near(r[name], values[:, i].sum(), 'Original paired loss sum differs')
                gain = values[:, 3]-values[:, 2]
                for name, mask in (('gain_positive', gain > EPS), ('gain_negative', gain < -EPS),
                                   ('gain_zero', np.abs(gain) <= EPS)):
                    require(r[name] == int(np.count_nonzero(mask)), 'Original token signs differ')
                lengths, ancestry = grouped['lengths'][k], grouped['ancestry'][k]
                words = grouped['words'][k]
                require(sum(v['n'] for v in words if v['context_id'] < 0) ==
                        sum(v['n'] for v in lengths if v['context_tokens'] == 0), 'Fallback differs')
                for length in {v['context_tokens'] for v in lengths}:
                    a = [v for v in words if v['context_tokens'] == length]
                    b = next(v for v in lengths if v['context_tokens'] == length)
                    conservation(a, b)
                d = diag[ix-128]
                for a in ancestry:
                    region = ['unknown-or-mixed', 'retained-prefix', 'first-frame-copy'].index(a['region'])
                    partition = ['unknown-or-mixed', 'certified-unmatched-or-fallback', 'exact-training-word'].index(a['partition'])
                    mask = (d[:, 3] == region) & (d[:, 8] == partition)
                    require(a['n'] == int(np.count_nonzero(mask)), 'Diagnostic ancestry count differs')
                    for i, name in enumerate(LOSSES):
                        near(a[name], values[mask, i].sum(), 'Diagnostic ancestry losses differ')
                short = pooled([v for v in lengths if v['context_tokens'] <= 3])
                long = pooled([v for v in lengths if v['context_tokens'] > 3])
                exact = pooled([v for v in ancestry if v['partition'] == 'exact-training-word'])
                panels.append(dict(key=panel_key, **binding['panel'], budget_bytes=budget, q=q,
                    **pooled([r]), short_n=short['n'], long_n=long['n'], exact_n=exact['n'],
                    short_gain_sum=short['context_gain_sum'], long_gain_sum=long['context_gain_sum'],
                    exact_gain_sum=exact['context_gain_sum'],
                    long_gain_share=long['context_gain_sum']/r['context_gain_sum'] if r['n'] and r['context_gain'] > EPS else None,
                    exact_gain_share=exact['context_gain_sum']/r['context_gain_sum'] if r['n'] and r['context_gain'] > EPS else None,
                    max_used_context=max((v['context_tokens'] for v in lengths if v['n']), default=None)))
        if number % 24 == 23:
            print(f'[readout] {number+1}/{len(identity["bindings"])} panels: paired losses and partitions conserved', flush=True)
    require(len(panels) == len(whole), 'Panel/row domain differs')
    artifacts = {'panels.csv': csv_bytes(panels)}
    for name, columns in (('lengths', ('horizon', 'ell', 'budget_bytes', 'q', 'context_tokens')),
                          ('ancestry', ('horizon', 'ell', 'budget_bytes', 'q', 'region', 'partition'))):
        pools = defaultdict(list)
        for parts in grouped[name].values():
            for row in parts:
                pools[tuple(row[k] for k in columns)].append(row)
        rows = [dict(zip(columns, k), **pooled(pools[k])) for k in sorted(pools)]
        artifacts[name+'_pools.csv'] = csv_bytes(rows)
    scales = defaultdict(list)
    for row in panels:
        scales[tuple(row[k] for k in ('horizon', 'ell', 'budget_bytes', 'q'))].append(row)
    scale_rows = []
    for k in sorted(scales):
        members = scales[k]
        total = pooled(members)
        a = dict(zip(('horizon', 'ell', 'budget_bytes', 'q'), k), views=len(members), **total)
        for label in ('short', 'long', 'exact'):
            a[label+'_n'] = sum(r[label+'_n'] for r in members)
            a[label+'_gain_sum'] = sum(r[label+'_gain_sum'] for r in members)
            a[label+'_gain_share'] = a[label+'_gain_sum']/a['context_gain_sum'] if a['n'] and a['context_gain'] > EPS else None
        for label in ('long', 'exact'):
            values = [r[label+'_gain_share'] for r in members if r[label+'_gain_share'] is not None]
            a[label+'_gain_share_min'] = min(values, default=None)
            a[label+'_gain_share_max'] = max(values, default=None)
        scale_rows.append(a)
    artifacts['scales.csv'] = csv_bytes(scale_rows)
    display = grouped['words'][('e20-p0-left-h16', 65536, 1)]
    active = [r for r in display if r['n'] and r['context_id'] >= 0]
    ranked = sorted(active, key=lambda r: (-r['context_gain_sum'], tuple(map(int, r['word'].split()))))
    artifacts['illustrative_words.json'] = canonical(dict(panel='e20-p0-left-h16', budget_bytes=65536, q=1,
        display_only=True, largest=ranked[:10], smallest=list(reversed(ranked[-10:]))))
    stats = dict(rows=len(panels), scored_rows=sum(r['n'] > 0 for r in panels),
        all_partitions_conserved=True, original_paired_losses_checked=True,
        independent_probability_or_matcher_replay=False, candidate_counts=dict(candidate_counts),
        pooling='overlapping descriptive views; not independent samples',
        shares='signed contributions / net total only when mean gain exceeds 1e-12; otherwise undefined',
        main_h16_q1_budget65536=[r for r in scale_rows if r['horizon'] == 16 and r['q'] == 1 and r['budget_bytes'] == 65536])
    artifacts['statistics.json'] = canonical(stats)
    output.mkdir(parents=True)
    for name, value in artifacts.items():
        (output/name).write_bytes(value)
    result = dict(outcome='retrospective-frozen-word-cartography-readout-completed',
        parent_manifest_sha256=expected, readout_code_sha256=sha(Path(__file__)),
        numpy=np.__version__, completed_utc=datetime.now(timezone.utc).isoformat(),
        artifacts={name: sha(output/name) for name in artifacts})
    (output/'manifest.json').write_bytes(canonical(result))
    print(f'Output: {output}\nManifest SHA-256: {sha(output/"manifest.json")}', flush=True)
    return stats
