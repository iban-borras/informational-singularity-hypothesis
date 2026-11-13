"""Independent B6f literal suffix/forest/edge oracle. No executor imports."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest().upper()


def equal(a, b, path=''):
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError('Oracle field domain differs: '+path)
        for k in a:
            equal(a[k], b[k], path+'/'+str(k))
    elif isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            raise ValueError('Oracle list domain differs: '+path)
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, path+'/'+str(i))
    elif isinstance(a, float):
        if not isinstance(b, (int, float)) or not math.isfinite(b) or not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f'Oracle numeric mismatch {path}: {a} vs {b}')
    elif a != b:
        raise ValueError(f'Oracle mismatch {path}: {a} vs {b}')


def literal_events(raw, horizon, ell):
    bits = [0]
    for c in raw:
        bits.append(bits[-1]+int(c in '01'))
    units = [(c, i, i+1, 0, bits[i], bits[i+1]) for i, c in enumerate(raw)]
    for step in range(1, horizon+1):
        out, i = [], 0
        while i < len(units):
            j = i+1
            if units[i][0] == '(':
                while j < len(units) and units[j][0] in '01':
                    j += 1
                if j > i+1 and j < len(units) and units[j][0] == ')':
                    out.append((str(int(all(u[0] == '1' for u in units[i+1:j]))),
                        units[i][1], units[j][2], step, units[i][4], units[j][5]))
                    i = j+1
                    continue
            out.append(units[i])
            i += 1
        units = out
    bit_offsets = [i for i, c in enumerate(raw) if c in '01']
    cuts = list(range(1, len(raw))) if ell is None else [bit_offsets[i] for i in range(ell, len(bit_offsets), ell)]
    return [[u[1], u[2], u[4], u[5], u[3], int(u[0])] for u in units
            if u[3] and any(u[1] < c < u[2] for c in cuts)]


def literal_words(a, k, segments):
    counter, positions = Counter(), []
    for i in range(k, len(a)):
        ss = segments[i-k:i+1]
        if ss[0] < 0 or any(s != ss[0] for s in ss):
            continue
        counter[tuple(int(x) for x in a[i-k:i+1])] += 1
        positions.append(i)
    return counter, positions


def packed(word):
    value = 0
    for symbol in word:
        value = value*72+symbol
    return value


def check_counts(saved, counter, positions):
    # NpzFile reloads a whole member on every lookup; keep arrays outside the word loop.
    keys, counts, stored_positions = saved['keys'], saved['counts'], saved['positions']
    if len(keys) != len(counter) or list(stored_positions) != positions:
        raise ValueError('Literal word domain/positions differ')
    for i, (word, count) in enumerate(sorted(counter.items())):
        if int(keys[i]) != packed(word) or int(counts[i]) != count:
            raise ValueError('Literal following-count mismatch')


def marginal(counter):
    result = Counter()
    for word, count in counter.items():
        result[word[:-1]] += count
    return result


def residual(counter, base, context):
    c = [counter[context+(z,)] for z in range(72)]
    b = [base[(context[-1], z)] for z in range(72)]
    cm, bm = sum(c), sum(b)
    r = [math.log((n+.5)/(cm+36))-math.log((v+.5)/(bm+36)) for n, v in zip(c, b)]
    center = math.fsum(r)/72
    return [v-center for v in r], cm


def drift(counters, k):
    cs = [marginal(counters[i, k]) for i in range(4)]
    common = sorted(set(cs[0]) & set(cs[1]))
    total = sum(cs[0][c]+cs[1][c] for c in common)
    result = []
    for context in common:
        values = [residual(counters[i, k], counters[i, 1], context) for i in range(4)]
        rs, masses = [v[0] for v in values], [v[1] for v in values]
        available = all(masses)
        interaction = [d-b-c+a for a, b, c, d in zip(*rs)] if available else None
        result.append(dict(context=packed(context), masses=masses, source_weight=(cs[0][context]+cs[1][context])/total,
            available=bool(available), support32=all(m >= 32 for m in masses),
            scale_drift23=math.fsum(abs(a-b) for a, b in zip(rs[0], rs[1]))/72,
            interaction=interaction))
    return dict(rows=result, occupancy=[dict(contexts=len(c), visits=sum(c.values()),
        shared_source_mass=sum(c[x] for x in common)) for c in cs], source_mass=total,
        available_weight=math.fsum(r['source_weight'] for r in result if r['available']))


def edges(runs):
    return [(a, b) for run in runs for a, b in zip(run, run[1:]) if a >= 0 and b >= 0]


def edge_ledger(source, target):
    old, new = Counter(edges(source)), Counter(edges(target))
    a, b = sum(old.values()), sum(new.values())
    unknown = sum(x < 0 or y < 0 for run in target for x, y in zip(run, run[1:]))
    source_unknown = sum(x < 0 or y < 0 for run in source for x, y in zip(run, run[1:]))
    inherited = bool(a and b and set(old) == set(new) and all(old[e]*b == new[e]*a for e in old)
                     and not unknown and not source_unknown)
    return dict(n_edges_mapped_unchanged=sum(n for e, n in new.items() if e in old),
        n_edges_changed_known=sum(n for e, n in new.items() if e not in old), n_edges_unknown=unknown,
        source_edges=a, target_edges=b, inherited_certificate=inherited, source_unknown_edges=source_unknown,
        unique_ancestral_pairs=len(new), source_counts=[[*e, n] for e, n in sorted(old.items())],
        target_counts=[[*e, n] for e, n in sorted(new.items())])


def prepare_predictor(state, training):
    if any(state.get(k) != v for k, v in dict(schema_version=1, alphabet=72, alpha=.5,
                                             backoff=8., warmup=128, max_expansion=128).items()):
        raise ValueError('Unsupported frozen predictor parameters')
    uni, pairs = Counter(training), Counter(zip(training, training[1:]))
    equal(state['unigram'], [uni[z] for z in range(72)])
    equal(state['transitions'], [[pairs[u, z] for z in range(72)] for u in range(72)])
    words = {}
    for entry in state['contexts']:
        context = tuple(entry['word'])
        found = Counter(training[i] for i in range(len(context), len(training))
                        if tuple(training[i-len(context):i]) == context)
        equal(entry['counts'], [found[z] for z in range(72)])
        if len(context) > 4 or sum(found.values()) < 4 or context in words:
            raise ValueError('Invalid retained conditional context')
        words[context] = (entry['counts'], sum(entry['counts']))
    return words, state['transitions'], [sum(row) for row in state['transitions']]


def pair_score(pieces, view, a, b, predictor):
    pa, pb = pieces[a], pieces[b]
    tail, head = pa[view][-4:], pb[view][:4]
    if not pa.get('tail_available', True) or not pb.get('head_available', True) or not tail or not head:
        return None
    words, table, masses = predictor
    history, c, k, active = list(tail), 0., 0., 0
    for z in head:
        last = history[-1]
        q = (table[last][z]+.5)/(masses[last]+36)
        found = None
        for size in range(2, min(4, len(history))+1):
            w = tuple(history[-size:])
            if w in words:
                found = words[w]
        p = qa = q
        if found is not None:
            n, mass = found
            p = (n[z]+8*q)/(mass+8)
            qa = (mass*table[last][z]/masses[last]+8*q)/(mass+8)
            active += 1
        c += math.log2(p/q)
        k += math.log2(p/qa)
        history.append(z)
    return c, k, len(head), active


def score(pieces, view, runs, predictor, quotient, cache):
    ee = edges(runs)
    frequency = Counter(ee)
    data = []
    for a, b in ee:
        if (a, b) not in cache:
            cache[a, b] = pair_score(pieces, view, a, b, predictor)
        if cache[a, b] is not None:
            data.append(((a, b), cache[a, b], 1/frequency[a, b] if quotient else 1.))
    denominator = math.fsum(w for _, _, w in data)
    return dict(C=math.fsum(w*s[0]/s[2] for _, s, w in data)/denominator if denominator else None,
        K=math.fsum(w*s[1]/s[2] for _, s, w in data)/denominator if denominator else None,
        edges=len(data), unique_edges=len({e for e, _, _ in data}),
        prefix_visits=sum(s[2] for _, s, _ in data), active=sum(s[3] for _, s, _ in data),
        eligible_edge_counts=[[*e, n] for e, n in sorted(Counter(e for e, _, _ in data).items())])


def permutations(data):
    multiplicity = Counter(i for run in data['target_runs'] for i in run if i >= 0)
    groups = defaultdict(list)
    for i, piece in enumerate(data['pieces']):
        signature = (piece['length_bits'], piece.get('image_pattern', 'certified'), multiplicity[i],
            min(4, len(piece['low'])), min(4, len(piece['high'])),
            piece.get('head_available', True), piece.get('tail_available', True))
        groups[signature].append(i)
    groups = list(groups.values())
    size = len(data['pieces'])
    result = []
    if math.prod(math.factorial(len(g)) for g in groups) <= data['replicas']+1:
        for replacements in itertools.product(*(itertools.permutations(g) for g in groups)):
            mapping = list(range(size))
            for group, replacement in zip(groups, replacements):
                for i, value in zip(group, replacement):
                    mapping[i] = value
            result.append(mapping)
    else:
        rng = np.random.Generator(np.random.PCG64(data['reference_seed']))
        for _ in range(data['replicas']):
            mapping = list(range(size))
            for group in groups:
                values = rng.permutation(np.asarray(group))
                for i, value in zip(group, values):
                    mapping[i] = int(value)
            result.append(mapping)
    return dict(classes=groups, maps=result)


def remap(runs, mapping):
    return [[mapping[i] if i >= 0 else -1 for i in run] for run in runs]


def change_status(delta, ds, certificate):
    if certificate:
        if abs(delta) > 1e-11 or any(abs(x) > 1e-11 for x in ds):
            raise ValueError('Certified inheritance score changed')
        return 'certified-inheritance'
    return ('unresolved' if not ds else 'zero-net-contrast-unresolved'
            if abs(delta-math.fsum(ds)/len(ds)) <= 1e-12 else 'mixed-change')


def analytic():
    weights = {(0, 1): 1., (1, 2): 2., (2, 3): 3., (0, 2): 0., (2, 1): 2., (1, 3): 4.}
    before, after = [[0, 1, 2, 3]], [[0, 2, 1, 3]]
    def value(runs):
        pairs = edges(runs)
        return math.fsum(weights.get(p, 0) for p in pairs)/len(pairs)
    ds = [value(remap(after, p))-value(remap(before, p)) for p in itertools.permutations(range(4))]
    ledger = edge_ledger(before, after)
    residuals = [residual(Counter({(0, 0, z): mass for z in range(72)}),
                          Counter({(0, z): 2*mass for z in range(72)}), (0, 0))[0] for mass in (10, 100)]
    return dict(balanced=dict(observed=0., reference=ds, ledger=ledger,
        status=change_status(0., ds, ledger['inherited_certificate'])),
        occupancy_zero_residual=all(abs(x) <= 1e-12 for r in residuals for x in r)
            and all(abs(a-b) <= 1e-12 for a, b in zip(*residuals)))


def verify_case(folder):
    folder = Path(folder)
    data, actual = read(folder/'case.json'), read(folder/'result.json')
    certificate = data['other_certificate']
    if data['kind'] == 'certified_other':
        equal(dict(operation='bit-complement', parent_raw=data['source_raw'],
                   output_raw=''.join('1' if c == '0' else '0' if c == '1' else c for c in data['source_raw'])), certificate)
    elif certificate is not None:
        raise ValueError('Unexpected other-transform certificate')
    equal(data['source_raw']+'1'+data['source_raw']+(certificate['output_raw'] if certificate else '(00)(11)(01)'), data['target_raw'])
    equal(data['source_events'], literal_events(data['source_raw'], data['horizon'], data['ell']))
    equal(data['target_events'], literal_events(data['target_raw'], data['horizon'], data['ell']))
    source_index = {tuple(e): i for i, e in enumerate(data['source_events'])}
    matches = [source_index.get(tuple(a[1:])+tuple(e[4:6]), -1) if a[0] else -1
               for a, e in zip(data['ancestry'], data['target_events'])]
    equal(matches, actual['matches'])
    chars = len(data['source_raw'])
    bits = sum(c in '01' for c in data['source_raw'])
    expected_ancestry = []
    for e in data['target_events']:
        if e[1] <= chars:
            expected_ancestry.append([1, *e[:4]])
        elif chars+1 <= e[0] and e[1] <= 2*chars+1:
            expected_ancestry.append([2, e[0]-chars-1, e[1]-chars-1, e[2]-bits-1, e[3]-bits-1])
        else:
            expected_ancestry.append([0, -1, -1, -1, -1])
    equal(expected_ancestry, data['ancestry'])
    equal([data['kind'] == 'certified_other' and a[0] == 0 for a in expected_ancestry], data['certified_other'])
    parts, counters = {}, {}
    with np.load(folder/'counts.npz', allow_pickle=False) as saved:
        for k in (1, 2, 3, 4):
            for i in range(4):
                counter, pos = literal_words(data['sequences'][i], k, data['segments'][i])
                check_counts({p: saved[f'{i}-{k}-{p}'] for p in ('keys', 'counts', 'positions')}, counter, pos)
                counters[i, k] = counter
            counts = [0]*4
            for j in range(k, len(matches)):
                ids = list(range(j-k, j+1))
                kk = [data['ancestry'][i][0] for i in ids]
                mm = [matches[i] for i in ids]
                group = 3
                if all(data['certified_other'][i] for i in ids):
                    group = 2
                elif all(kk):
                    if len(set(kk)) == 1 and all(i >= 0 for i in mm) and mm == list(range(mm[0], mm[0]+k+1)):
                        group = 0
                    elif len(set(kk)) > 1:
                        group = 1
                counts[group] += 1
            parts[str(k)] = counts
    equal(parts, actual['partitions'])
    expected_drift = {str(k): drift(counters, k) for k in (1, 2, 3, 4)}
    equal(expected_drift, read(folder/'cartography.json'))
    refs = permutations(data)
    equal(refs, read(folder/'permutations.json'))
    equal(dict(distinct_maps=len({tuple(m) for m in refs['maps']}), references=len(refs['maps']),
        movable_pieces=sum(len(g) for g in refs['classes'] if len(g) > 1),
        moved_instances=[sum(i != x for i, x in enumerate(m)) for m in refs['maps']]), actual['mobility'])
    ledger = edge_ledger(data['source_runs'], data['target_runs'])
    equal(ledger, actual['ledger'])
    replayed = []
    for row in actual['order_rows']:
        name = f'{row["view"]}-{row["model"]}-{row["budget"]}'
        state = read(folder/(name+'.json'))
        train = [z for p in data['pieces'] for z in p[row['view']]]
        predictor = prepare_predictor(state, train)
        cache = {}
        observed = [score(data['pieces'], row['view'], r, predictor, row['quotient'], cache)
                    for r in (data['source_runs'], data['target_runs'])]
        references = [[score(data['pieces'], row['view'], remap(r, m), predictor, row['quotient'], cache)
                       for r in (data['source_runs'], data['target_runs'])] for m in refs['maps']]
        expected = dict(view=row['view'], model=row['model'], budget=row['budget'], quotient=row['quotient'],
                        observed=observed, references=references)
        for channel in ('C', 'K'):
            delta = observed[1][channel]-observed[0][channel] if all(x[channel] is not None for x in observed) else None
            ds = [p[1][channel]-p[0][channel] for p in references if all(x[channel] is not None for x in p)]
            certificate = ledger['inherited_certificate'] and all(x['edges'] for x in observed)
            expected[channel] = dict(observed_delta=delta, reference_deltas=ds,
                double_contrast=delta-math.fsum(ds)/len(ds) if delta is not None and ds else None,
                reference_range=[min(ds), max(ds)] if ds else None,
                distinct_reference_deltas=len({round(x, 12) for x in ds}),
                status=change_status(delta, ds, certificate) if delta is not None else 'missing')
        equal(expected, row)
        replayed.append(expected)
    equal(analytic(), actual['analytic'])
    # Every stored PASS must follow explicit predicates, never the stored flag alone.
    checks = dict(partition_conservation=all(sum(parts[str(k)]) == max(0, len(matches)-k) for k in (1, 2, 3, 4)),
        compensated_change_not_inherited=actual['analytic']['balanced']['status'] == 'zero-net-contrast-unresolved'
            and ledger is not None and actual['analytic']['balanced']['ledger']['n_edges_changed_known'] > 0,
        occupancy_separation=actual['analytic']['occupancy_zero_residual'])
    checks['literal_copy_payloads_equal'] = all(data['source_raw'][a[1]:a[2]] == data['target_raw'][e[0]:e[1]]
                                               for a, e in zip(data['ancestry'], data['target_events']) if a[0])
    checks['coupled_inventories_preserved'] = all(
        Counter(i for run in remap(r, m) for i in run) == Counter(i for run in r for i in run)
        for m in refs['maps'] for r in (data['source_runs'], data['target_runs']))
    kind = data['kind']
    if kind in ('literal_copy', 'copy_multiplicity', 'active_order'):
        checks['inheritance_zero'] = all(r[c]['status'] in ('certified-inheritance', 'missing') for r in replayed for c in ('C', 'K'))
    if kind == 'active_order':
        r = next(r for r in replayed if (r['view'], r['model'], r['budget'], r['quotient']) == ('low', 'F3', 65536, False))
        checks['active_continuation'] = all(r['observed'][0][c] > .01 and r['observed'][0][c]-
            math.fsum(p[0][c] for p in r['references'])/len(r['references']) > .01 for c in ('C', 'K'))
    if kind == 'phase_shift':
        checks['selection_censoring_visible'] = any(a[0] and m < 0 for a, m in zip(data['ancestry'], matches))
    if kind == 'certified_other':
        checks['other_not_unknown'] = parts['1'][2] > 0
    if kind == 'piece_order':
        checks.update(changed_edges_visible=ledger['n_edges_changed_known'] > 0,
                      changed_order_detected=any(abs(r[c]['observed_delta'] or 0) > .01 for r in replayed for c in ('C', 'K')))
    if kind == 'residual_change':
        checks['residual_change_visible'] = any(r['interaction'] is not None and max(map(abs, r['interaction'])) > .01
                                               for d in expected_drift.values() for r in d['rows'])
    if kind == 'gap_barrier':
        checks.update(barrier_censors_words=sum(counters[0, 4].values()) < len(data['sequences'][0])-4,
                      unknown_edge_visible=ledger['n_edges_unknown'] > 0)
    if kind == 'flat_order':
        checks['flat_reference_visible'] = all(max(p[0]['C'] for p in r['references'])-
            min(p[0]['C'] for p in r['references']) <= 1e-12 for r in replayed)
    if kind == 'sparse_coarse':
        checks['coarse_sparse_visible'] = all(r['observed'][0]['prefix_visits'] < 128 for r in replayed if r['view'] == 'high')
    equal(checks, actual['checks'])
    if not all(checks.values()) or actual['passed'] is not True:
        raise ValueError('Synthetic capability fixture failed')
    expected_domain = {(v, f'F{k}', b, q) for v in ('low', 'high') for k in (3, 4)
                       for b in (65536, 262144) for q in (False, True)}
    if {(r['view'], r['model'], r['budget'], r['quotient']) for r in replayed} != expected_domain or len(replayed) != 16:
        raise ValueError('Incomplete compatibility domain')
    return dict(order_rows=16, reference_pairs=sum(len(r['references']) for r in replayed),
                cartography_rows=sum(len(d['rows']) for d in expected_drift.values()))


def verify_profile(folder):
    folder = Path(folder)
    actual = read(folder/'result.json')
    with np.load(folder/'input.npz', allow_pickle=False) as saved:
        a, segments = saved['tokens'].tolist(), saved['segments'].tolist()
    base, _ = literal_words(a, 1, segments)
    for row in actual['profiles']:
        k = row['order']
        counter, positions = literal_words(a, k, segments)
        with np.load(folder/f'counts-{k}.npz', allow_pickle=False) as stored:
            check_counts(stored, counter, positions)
        cs = sorted(marginal(counter))
        computed = [residual(counter, base, c) for c in cs[:256]]
        equal([r for r, _ in computed], row['residual'])
        equal([m for _, m in computed], row['masses'])
        equal([min(256, len(cs)), 72], row['max_dense_batch'])
        equal(len(counter), row['words'])
        equal(len(cs), row['contexts'])
        equal(sum(counter.values()), row['visits'])
    if [r['order'] for r in actual['profiles']] != [1, 2, 3, 4] or actual['n'] != len(a):
        raise ValueError('Profile domain differs')
    return dict(tokens=len(a), orders=4)


def inventory(run, expected=None):
    run = Path(run).resolve()
    if expected is not None and sha(run/'manifest.json') != expected.upper():
        raise ValueError('Manifest identity differs')
    value = read(run/'manifest.json')
    files = {p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file() and p != run/'manifest.json'}
    if files != set(value['artifacts']):
        raise ValueError('Immutable run inventory differs')
    for name, digest in value['artifacts'].items():
        p = (run/name).resolve()
        if run not in p.parents or not p.is_file() or sha(p) != digest:
            raise ValueError('Immutable run artifact differs: '+name)
    return value
