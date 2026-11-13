"""B6dm: masked conditional prediction; target assignments never enter predict()."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import hashlib
import random
import re


def require(ok, message):
    if not ok: raise ValueError(message)


def path(row):
    return tuple((s['child']['rank'], s['parent']['rank'], s['other_max_rank'], s['unique']) for s in row['context']['path'])


def vocabulary(inventories):
    words = sorted({w for x in inventories for w in x['words']})
    paths = sorted({tuple(map(tuple, p)) for x in inventories for p in x['paths']})
    weights = []
    for w in words:
        m = re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)', w)
        require(m is not None and '0' in m[2], 'Compatible literal')
        weights.append(len(m[1]) + len(m[3]) + 1)
    specs = [dict(id=x['id'], contents=sorted(words.index(w) for w in x['words']),
                  paths=sorted(paths.index(tuple(map(tuple, p))) for p in x['paths'])) for x in inventories]
    return words, paths, weights, specs


def mask(rows, inventories):
    words, paths, weights, specs = vocabulary(inventories)
    parents = [r['context']['stop_parent'] for r in rows]
    return dict(schema='b6dm-view-v1', contents=words, paths=[[list(s) for s in p] for p in paths],
                weights=weights, inventories=specs, site_paths=[paths.index(path(r)) for r in rows],
                counts=[sum(r['word'] == w for r in rows) for w in words],
                adjacency=[[i != j and (a['stop'] <= b['start'] or b['stop'] <= a['start'])
                            for j, b in enumerate(parents)] for i, a in enumerate(parents)])


KEYS = {'schema', 'contents', 'paths', 'weights', 'inventories', 'site_paths', 'counts', 'adjacency'}


def validate(v):
    require(set(v) == KEYS and v['schema'] == 'b6dm-view-v1', 'Strict predictor view')
    n, c, g = len(v['site_paths']), len(v['contents']), len(v['paths'])
    require(n <= 256 and len(v['counts']) == len(v['weights']) == c and sum(v['counts']) == n, 'View dimensions')
    require(all(type(x) is int and x >= 0 for x in v['counts']), 'Integer margins')
    require(all(type(x) is int and 0 <= x < g for x in v['site_paths']), 'Path indices')
    a = v['adjacency']
    require(len(a) == n and all(len(r) == n for r in a), 'Adjacency dimensions')
    require(all(type(a[i][j]) is bool and a[i][j] == a[j][i] and (i != j or not a[i][j])
                for i in range(n) for j in range(n)), 'Boolean symmetric adjacency')
    require(len({x['id'] for x in v['inventories']}) == len(v['inventories']), 'Unique inventory IDs')
    for x in v['inventories']:
        require(len(set(x['contents'])) == len(set(x['paths'])) == 2, 'Two distinct contents and paths')
        require(all(0 <= i < c for i in x['contents']) and all(0 <= i < g for i in x['paths']), 'Inventory indices')
        require(v['weights'][x['contents'][0]] != v['weights'][x['contents'][1]], 'Unequal content weights')
        require(len(v['paths'][x['paths'][0]]) != len(v['paths'][x['paths'][1]]), 'Unequal reaches')


def fit(rows, v):
    a = [[1] * len(v['contents']) for _ in v['paths']]
    paths = [tuple(map(tuple, p)) for p in v['paths']]
    for r in rows: a[paths.index(path(r))][v['contents'].index(r['word'])] += 1
    return a


def constant_law(v, a):
    gs, cs = sorted(set(v['site_paths'])), [i for i, n in enumerate(v['counts']) if n]
    return not gs or not cs or all(a[g][c] * a[gs[0]][cs[0]] == a[g][cs[0]] * a[gs[0]][c] for g in gs for c in cs)


def compile_pairs(v):
    """Production: each physical pair maps its assigned contents to a bin."""
    lookup = {}
    for k, inv in enumerate(v['inventories']):
        g, h = inv['paths']; c, d = inv['contents']
        for x, y in ((c, d), (d, c)):
            aligned = (v['weights'][x] - v['weights'][y]) * (len(v['paths'][g]) - len(v['paths'][h])) > 0
            lookup[g, h, x, y] = 2*k + int(aligned)
            lookup[h, g, y, x] = 2*k + int(aligned)
    pairs = []
    for i, j in combinations(range(len(v['site_paths'])), 2):
        g, h = v['site_paths'][i], v['site_paths'][j]
        if v['adjacency'][i][j]:
            table = {(c, d): b for (x, y, c, d), b in lookup.items() if x == g and y == h}
            if table: pairs.append((i, j, table))
    return pairs


def count_pairs(recipe, pairs, size):
    bins = [0] * (2*size)
    for i, j, table in pairs:
        b = table.get((recipe[i], recipe[j]))
        if b is not None: bins[b] += 1
    return bins


def count_join(v, recipe):
    """Checker: inventory-specific Cartesian joins, independent of pair compiler."""
    sites = {}
    for i, (g, c) in enumerate(zip(v['site_paths'], recipe)): sites.setdefault((g, c), []).append(i)
    bins = []
    for inv in v['inventories']:
        g, h = inv['paths']; c, d = inv['contents']; row = [0, 0]
        for x, y in ((c, d), (d, c)):
            aligned = (v['weights'][x] > v['weights'][y]) == (len(v['paths'][g]) > len(v['paths'][h]))
            row[int(aligned)] += sum(v['adjacency'][i][j] for i in sites.get((g, x), []) for j in sites.get((h, y), []))
        bins.extend(row)
    return bins


def score(bins):
    if not bins or any(bins[i] + bins[i+1] == 0 for i in range(0, len(bins), 2)): return None
    return sum((F(bins[i+1], bins[i] + bins[i+1]) for i in range(0, len(bins), 2)), F()) / (len(bins)//2)


def draw(v, a, rng):
    left = list(v['counts']); recipe = []; weight = 1
    for g in v['site_paths']:
        masses = [n * a[g][c] for c, n in enumerate(left)]
        z = sum(masses); pick = rng.randrange(z); cumulative = 0
        for c, m in enumerate(masses):
            cumulative += m
            if pick < cumulative: break
        recipe.append(c); left[c] -= 1; weight *= z
    return recipe, weight


def check_draw(v, a, rng, recipe, weight):
    remaining = dict(enumerate(v['counts'])); product = 1
    for i, g in enumerate(v['site_paths']):
        z = sum(remaining[c] * a[g][c] for c in remaining); ticket = rng.randrange(z)
        for c in remaining:
            ticket -= remaining[c] * a[g][c]
            if ticket < 0: break
        require(recipe[i] == c and remaining[c] > 0, 'Reconstructed recipe')
        remaining[c] -= 1; product *= z
    require(product == weight and not any(remaining.values()), 'Reconstructed weight and exact margins')


def summarize(records, inv_ids, weighted):
    accepted = [r for r in records if r['score'] is not None]
    hist = Counter(); losses = Counter(); patterns = Counter()
    for r in records:
        losses.update(r['lost']); patterns[','.join(map(str, r['lost']))] += 1
        if r['score'] is not None: hist[F(r['score'])] += int(r['weight']) if weighted else 1
    total = sum(hist.values()); weights = [int(r['weight']) if weighted else 1 for r in accepted]
    ess = F(total*total, sum(w*w for w in weights)) if total else F()
    maximum = F(max(weights), total) if total else None
    quantiles = []
    if total:
        for q in (F(1, 4), F(1, 2), F(3, 4)):
            acc = 0
            for s, w in sorted(hist.items()):
                acc += w
                if acc >= q*total: quantiles.append(str(s)); break
    return dict(attempts=len(records), full_support=len(accepted), distinct_recipes=len({tuple(r['recipe']) for r in records}),
                loss_by_inventory={str(i): losses[i] for i in inv_ids}, loss_patterns=dict(sorted(patterns.items())),
                mean=str(sum((s*w for s, w in hist.items()), F()) / total) if total else None,
                quartiles=quantiles, histogram=[dict(score=str(s), mass=str(w), ties=sum(r['score'] == str(s) for r in accepted)) for s, w in sorted(hist.items())],
                ess=str(ess), max_normalized_weight=str(maximum) if maximum is not None else None,
                quality=len(accepted) >= 32 and (not weighted or (ess >= 32 and maximum <= F(1, 10))))


def sample(v, a, seed, attempts, weighted, guard=lambda: None, notify=lambda i,n: None):
    validate(v)
    require(len(a) == len(v['paths']) and all(len(r) == len(v['contents']) and all(type(x) is int and x > 0 for x in r) for r in a), 'Positive affinity matrix')
    rng, checker = random.Random(seed), random.Random(seed); pairs = compile_pairs(v); records = []
    for k in range(attempts):
        guard(); recipe, w = draw(v, a, rng); bins = count_pairs(recipe, pairs, len(v['inventories']))
        check_draw(v, a, checker, recipe, w)
        require(bins == count_join(v, recipe), 'Independent physical bins')
        s = score(bins)
        records.append(dict(index=k, recipe=recipe, weight=str(w), bins=bins, score=None if s is None else str(s),
                            lost=[x['id'] for i, x in enumerate(v['inventories']) if bins[2*i] + bins[2*i+1] == 0]))
        notify(k+1, attempts)
    return dict(records=records, summary=summarize(records, [x['id'] for x in v['inventories']], weighted),
                verification=dict(recipes=attempts, weights=attempts, bins=2*len(v['inventories'])*attempts, discrepancies=0))


def seed(bank, region, depth, batch):
    return int.from_bytes(hashlib.sha256(f'B6dm-v1:{bank}:{region}:{depth}:{batch}'.encode('ascii')).digest(), 'big')


def predict(v, a, seed_value, attempts, guard=lambda: None, phase=lambda name: None, notify=lambda i,n: None):
    """No target pairing, score, file name or source metadata accepted here."""
    uniform = [[1] * len(v['contents']) for _ in v['paths']]
    phase('Uniform physical assignments')
    null = sample(v, uniform, seed_value, attempts, False, guard, notify)
    rank1 = constant_law(v, a)
    if rank1: model = null
    else:
        phase('Affinity SIS assignments')
        model = sample(v, a, seed_value, attempts, True, guard, notify)
    means = null['summary']['mean'], model['summary']['mean']
    delta = str(F(means[1]) - F(means[0])) if all(x is not None for x in means) else None
    return dict(null=null, model=model, rank1=rank1, prediction=delta,
                quality=null['summary']['quality'] and model['summary']['quality'])


def parent_trace(row, depth, lengths):
    """Reconstruct certified direct-copy intervals; never infer deeper genealogy."""
    p = row['context']['stop_parent']; x, y = p['start'], p['stop']; trace = {depth: (x, y)}
    a, z = row['source']['start'], row['source']['stop']; route = []
    while depth >= 22:
        n = lengths[str(depth)]; offsets = [o for o in (0, n+2) if o <= x < y <= o+n]
        if not offsets: break
        require(len(offsets) == 1, 'Unique direct-copy preimage')
        o = offsets[0]; route.append(dict(depth=depth, copy=1 if o == 0 else 2))
        a -= o; z -= o; x -= o; y -= o; depth -= 1; trace[depth] = (x, y)
    require(row['ancestry'] == dict(anchor_depth=depth, target=[a,z], parent=[x,y], route=route, unresolved_beyond_anchor=True), 'Saved ancestry equals reconstruction')
    return trace


def overlaps(a, b):
    return [d for d in sorted(a.keys() & b.keys()) if max(a[d][0], b[d][0]) < min(a[d][1], b[d][1])]


def select(banks, catalogs, inventories, lengths, guard=lambda: None):
    words, paths, _, _ = vocabulary(inventories); cells = {}; traces = {}
    for bank in ('old', 'new'):
        for region in ('copy1', 'copy2'):
            for depth in (22, 23, 24):
                guard()
                key = f'{bank}:{region}:{depth}'
                rows = sorted((r for r in banks[bank][str(depth)]['rows'] if r['quarter'] == 1 and r['provenance']['region'] == region
                               and r['word'] in words and path(r) in paths), key=lambda r: (r['source']['start'], r['source']['stop'], r['id']))
                certs = {r['id']: r for r in catalogs[bank]['by_depth'][str(depth)]['rows']}
                missing = [r['id'] for r in rows if r['id'] not in certs]
                for r in rows:
                    guard()
                    require(tuple(r['features'][k] for k in ('rank','bottom','children','child_ones','value')) == (2,1,1,0,0), 'Compatible class')
                    require(r['context']['reach'] == len(path(r))-1, 'Complete path encodes reach exactly')
                    if r['id'] in certs: require(r == certs[r['id']], 'Exact saved certificate row')
                    traces[key, r['id']] = parent_trace(r, depth, lengths)
                require(len({r['id'] for r in rows}) == len(rows), 'Unique physical sites')
                require(all(a['source']['stop'] <= b['source']['start'] for a,b in zip(rows, rows[1:])), 'Disjoint source sites')
                cells[key] = dict(bank=bank, region=region, depth=depth, rows=rows,
                                  eligible_ids=[r['id'] for r in rows], missing_certificates=missing, purged=[], selection_ok=len(rows) <= 256 and not missing)
    development = [(key, r['id'], traces[key, r['id']]) for key,c in cells.items() if c['depth'] == 22 for r in c['rows']]
    for key, c in cells.items():
        if c['depth'] == 22: continue
        retained = []
        for r in c['rows']:
            guard()
            hits = [dict(cohort=k, id=i, depths=ds) for k,i,t in development if (ds := overlaps(traces[key,r['id']], t))]
            if hits: c['purged'].append(dict(id=r['id'], reasons=hits))
            else: retained.append(r)
        c['rows'] = retained
    targets = sorted(k for k,c in cells.items() if c['depth'] != 22); edges = []
    for a,b in combinations(targets, 2):
        count=0; first=None
        for x in cells[a]['rows']:
            guard()
            for y in cells[b]['rows']:
                if overlaps(traces[a,x['id']], traces[b,y['id']]):
                    count+=1
                    if first is None:first=[x['id'],y['id']]
        if count: edges.append(dict(a=a,b=b,overlapping_pairs=count,first_witness=first))
    components = [] ; unseen = set(targets)
    while unseen:
        component = {min(unseen)}
        while True:
            extended = component | {e['a'] for e in edges if e['b'] in component} | {e['b'] for e in edges if e['a'] in component}
            if extended == component: break
            component = extended
        unseen -= component; components.append(sorted(component))
    graph = dict(edges=edges,components=components,weights={k:str(F(1,len(components)*len(c))) for c in components for k in c}, independence_claim=False)
    return cells, graph
