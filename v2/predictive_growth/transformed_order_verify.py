"""Independent B6g synthetic oracle: literal ancestry, quadratic aliases, scores.

Standard library only. Does not import the new producer, cases, runner, NumPy,
finite-memory implementation or compiled compatibility kernel.
"""
from collections import defaultdict
import math
import random

from .interval_provenance_oracle import Reader


def require(ok, message):
    if not ok:
        raise ValueError('B6g independent: '+message)


def equal(a, b, path=''):
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), 'object domain '+path)
        for k in a:
            equal(a[k], b[k], path+'/'+str(k))
    elif isinstance(a, (tuple, list)):
        require(isinstance(b, (tuple, list)) and len(a) == len(b), 'list domain '+path)
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, path+'/'+str(i))
    elif isinstance(a, float):
        require(isinstance(b, (int, float)) and math.isfinite(b) and abs(a-b) <= 1e-11, 'score '+path)
    else:
        require(a == b, 'value '+path)


def certificate(reader, expression):
    v, (lo, hi) = expression['view'], expression['query_chars']
    atoms = reader.replay(v, lo, hi)
    origins, flags, operations = {}, set(), set()
    literals = {}
    for view in reader.value['views']:
        if view['kind'] == 'literal':
            role = 'literal/'+view['data'][0]
            literals[role] = max(literals.get(role, 0), reader.sizes[view['content']])

    def hull(origin, a, b):
        old = origins.get(origin, [a, b])
        origins[origin] = [min(old[0], a), max(old[1], b)]

    def visit(atom):
        k = atom['kind']
        if k == 'copied':
            hull(atom['origin'], atom['char'], atom['char']+1)
        elif k == 'literal':
            flags.add('literal')
            role = 'literal/'+atom['role']
            hull(role, 0, literals[role])
        elif k == 'unknown':
            flags.add('unknown')
        else:
            require(k == 'collapse' and bool(atom['parents']), 'complete collapse parents')
            flags.add('collapse'); operations.add(atom['operation'])
            for parent in atom['parents']:
                visit(parent)
    for a in atoms:
        visit(a)
    affine = None
    if atoms and all(a['kind'] == 'copied' for a in atoms):
        a = atoms[0]
        if all(b['origin'] == a['origin'] and b['char'] == a['char']+i for i, b in enumerate(atoms)):
            affine = [a['origin'], a['char'], a['char']+len(atoms)]
    content = reader.value['views'][v]['content']
    text = reader.text(content)
    bits = [sum(c in '01' for c in text[:x]) for x in (lo, hi)]
    return dict(chars=hi-lo, physical_class='U' if 'unknown' in flags else 'C' if affine else 'A',
        affine=affine, flags=sorted(flags), operations=sorted(operations),
        ancestor_hulls=[[o, *origins[o]] for o in sorted(origins)],
        expression=dict(view=v, query_chars=[lo, hi], query_bits=bits, semantics='complete-ordered-parent-DAG'))


def component_oracle(pieces):
    # Deliberately unlike the producer's interval sweep / union-find.
    neighbours = [set() for _ in pieces]
    for i, a in enumerate(pieces):
        for j in range(i):
            b = pieces[j]
            if any(x == y and max(lo, a0) < min(hi, a1)
                   for x, lo, hi in a['certificate']['ancestor_hulls']
                   for y, a0, a1 in b['certificate']['ancestor_hulls']):
                neighbours[i].add(j); neighbours[j].add(i)
    remaining, components = set(range(len(pieces))), []
    while remaining:
        group, queue = set(), [min(remaining)]
        while queue:
            i = queue.pop()
            if i not in group:
                group.add(i); queue.extend(neighbours[i]-group)
        remaining -= group
        components.append(sorted(group))
    return components


def classes_oracle(pieces, components):
    signatures = []
    for serial, ids in enumerate(components):
        signature = []
        tracks = sorted({pieces[i]['track'] for i in ids})
        for t in tracks:
            ordered = sorted((i for i in ids if pieces[i]['track'] == t), key=lambda i: pieces[i]['position'])
            first = pieces[ordered[0]]['position']
            slots = []
            for i in ordered:
                p, c = pieces[i], pieces[i]['certificate']
                availability = tuple(tuple(sum(z >= 0 for z in p[s][key]) for key in ('head', 'tail'))
                                     for s in ('low', 'high'))
                attr = (p['bits'], c['chars'], c['physical_class'], tuple(c['flags']), tuple(c['operations']),
                        p['barrier_before'], availability)
                slots.append((p['position']-first, attr))
            signature.append((t, tuple(slots)))
        if any(pieces[i]['certificate']['physical_class'] == 'U' for i in ids):
            signature.append(('pinned-unknown', serial))
        signatures.append(tuple(signature))
    groups = []
    for i, s in enumerate(signatures):
        preceding = next((j for j in range(i) if signatures[j] == s), None)
        if preceding is None:
            groups.append([i])
        else:
            next(g for g in groups if preceding in g).append(i)
    return groups


def map_oracle(pieces, seed):
    components = component_oracle(pieces)
    classes = classes_oracle(pieces, components)
    random_state, maps = random.Random(seed), [list(range(len(pieces)))]
    for _ in range(127):
        replacement = list(range(len(pieces)))
        for group in classes:
            targets = list(group)
            for i in range(len(targets)-1, 0, -1):
                j = random_state.randrange(i+1)
                targets[i], targets[j] = targets[j], targets[i]
            for a, b in zip(group, targets):
                source = sorted(components[a], key=lambda i: (pieces[i]['track'], pieces[i]['position']))
                target = sorted(components[b], key=lambda i: (pieces[i]['track'], pieces[i]['position']))
                for x, y in zip(source, target):
                    replacement[x] = y
        require(sorted(replacement) == list(range(len(pieces))), 'nonbijective rigid map')
        maps.append(replacement)
    return dict(components=components, exchange_classes=classes, maps=maps,
                mobile_pieces=sum(len(components[i]) for g in classes if len(g) > 1 for i in g),
                distinct_maps=len({tuple(m) for m in maps}))


def edge_score(left, right, state):
    tail = [z for z in left if z >= 0]
    head = [z for z in right if z >= 0]
    if not tail or not head:
        return None
    total_c = total_k = 0.
    active = 0
    history = list(tail)
    for symbol in head:
        last = history[-1]
        transition = state['transitions'][last]
        q1 = (transition[symbol]+.5)/(sum(transition)+36)
        candidates = [c for c in state['contexts'] if len(c['word']) <= len(history)
                      and history[-len(c['word']):] == c['word']]
        if candidates:
            context = max(candidates, key=lambda c: len(c['word']))
            mass = sum(context['counts'])
            pg = (context['counts'][symbol]+8*q1)/(mass+8)
            qa = (mass*transition[symbol]/sum(transition)+8*q1)/(mass+8)
            total_c += math.log2(pg/q1)
            total_k += math.log2(pg/qa)
            active += 1
        history.append(symbol)
    return total_c/len(head), total_k/len(head), len(head), active


def scores_oracle(pieces, maps, state):
    by_track = defaultdict(list)
    for i, piece in enumerate(pieces):
        by_track[piece['track']].append(i)
    edges = []
    for track, ids in sorted(by_track.items()):
        ids.sort(key=lambda i: pieces[i]['position'])
        require([pieces[i]['position'] for i in ids] == list(range(len(ids))), 'physical positions')
        for a, b in zip(ids, ids[1:]):
            if not pieces[b]['barrier_before']:
                kinds = {pieces[x]['certificate']['physical_class'] for x in (a, b)}
                edges.append((track, a, b, 'U' if 'U' in kinds else 'C' if kinds == {'C'} else 'A'))
    rows = []
    cache = {}
    for scale in ('low', 'high'):
        for replica, mapping in enumerate(maps):
            for track in sorted(by_track):
                for domain in ('all', 'C', 'A', 'U'):
                    selected = [e for e in edges if e[0] == track and (domain == 'all' or e[3] == domain)]
                    scores = []
                    for _, a, b, _ in selected:
                        key = scale, mapping[a], mapping[b]
                        if key not in cache:
                            cache[key] = edge_score(pieces[key[1]][scale]['tail'], pieces[key[2]][scale]['head'], state)
                        if cache[key] is not None:
                            scores.append(cache[key])
                    rows.append(dict(scale=scale, track=track, domain=domain, replica=replica,
                        edges=len(selected), scored_edges=len(scores),
                        prefix_visits=sum(s[2] for s in scores), active=sum(s[3] for s in scores),
                        C=math.fsum(s[0] for s in scores)/len(scores) if scores else None,
                        K=math.fsum(s[1] for s in scores)/len(scores) if scores else None))
    return rows


def response_oracle(reader, view, event):
    a, b, ba, bb, height, value = event
    text = reader.text(reader.value['views'][view]['content'])
    require([sum(c in '01' for c in text[:x]) for x in (a, b)] == [ba, bb], 'response bit ranks')
    fragment = text[a:b]
    require(fragment.startswith('(') and fragment.endswith(')'), 'primitive event ends')
    import re
    pattern = re.compile(r'\([01]+\)')
    for step in range(1, height+1):
        fragment = pattern.sub(lambda m: str(int('0' not in m[0])), fragment)
        if len(fragment) == 1 and fragment in '01':
            require(step == height and int(fragment) == value, 'response rank/value')
            return dict(status='certified-operational-response', rank=height, value=value, bits=bb-ba)
    raise ValueError('B6g independent: response did not collapse')


def diagnostics_oracle(pieces, bundle, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['scale'], row['track'], row['domain']].append(row)
    tracks = defaultdict(list)
    for i, p in enumerate(pieces):
        tracks[p['track']].append(i)
    edges = []
    for ids in tracks.values():
        ids.sort(key=lambda i: pieces[i]['position'])
        edges.extend((a, b) for a, b in zip(ids, ids[1:]) if not pieces[b]['barrier_before'])
    original = set(edges)
    changed = [sum((m[a], m[b]) not in original for a, b in edges) for m in bundle['maps']]
    result = []
    for (scale, track, domain), rr in sorted(grouped.items()):
        rr.sort(key=lambda r: r['replica'])
        relevant = []
        unknown = 0
        for a, b in edges:
            if pieces[a]['track'] != track:
                continue
            kinds = {pieces[p]['certificate']['physical_class'] for p in (a, b)}
            kind = 'U' if 'U' in kinds else 'C' if kinds == {'C'} else 'A'
            if domain == 'all' or kind == domain:
                unknown += kind == 'U'
                relevant.append((a, b))
        def scored(a, b):
            return pieces[a][scale]['tail'][0] >= 0 and pieces[b][scale]['head'][0] >= 0
        eligible = [edge for edge in relevant if scored(*edge)]
        support = [i for i, ids in enumerate(bundle['components'])
                   if any(a in ids or b in ids for a, b in eligible)]
        restrictions = []
        for m in bundle['maps']:
            require([scored(m[a], m[b]) for a, b in relevant] == [scored(a, b) for a, b in relevant],
                    'reference changed eligible boundary positions')
            mapped = [(m[a], m[b]) for a, b in eligible]
            if mapped not in restrictions:
                restrictions.append(mapped)
        require(all(r['scored_edges'] == len(eligible) for r in rr), 'domain score count')
        reasons = ([name for name, condition in (
            ('no-scored-edges', not eligible),
            ('fewer-than-32-ancestor-bundles', len(support) < 32),
            ('fewer-than-16-domain-maps', len(restrictions) < 16),
            ('unknown-provenance', unknown > 0)) if condition])
        for channel in ('C', 'K'):
            values = [r[channel] for r in rr[1:] if r[channel] is not None]
            flat = not values or max(values)-min(values) <= 1e-12
            if unknown:
                status = 'unresolved-provenance'
            elif not eligible:
                status = 'missing'
            elif len(restrictions) == 1:
                status = 'inconclusive-immobile'
            elif flat:
                status = 'inconclusive-flat'
            else:
                status = 'limited-descriptive-reference' if reasons else 'finite-descriptive-reference-only'
            result.append(dict(scale=scale, track=track, domain=domain, channel=channel,
                observed=rr[0][channel], reference_range=[min(values), max(values)] if values else None,
                distinct_scores=len({round(v, 11) for v in values}),
                immobile=len(restrictions) == 1, flat=flat,
                contributing_bundles=len(support), distinct_domain_maps=len(restrictions),
                scored_edges=len(eligible), unknown_edges=unknown,
                limited=bool(reasons), limitation_reasons=reasons, status=status))
    return dict(diagnostics_revision=2, rows=result, distinct_maps=bundle['distinct_maps'], mobile_pieces=bundle['mobile_pieces'],
                components=len(bundle['components']), changed_boundaries=changed)


def verify(payload, value):
    require(value['schema'] == 'hsi-b6g-bundle-v1', 'schema')
    reader = Reader(payload)
    pieces = value['pieces']
    for piece in pieces:
        actual = certificate(reader, piece['certificate']['expression'])
        equal(actual, piece['certificate'])
    import hashlib
    seed = int.from_bytes(hashlib.sha256(f'B6g-bundle-v1/{value["kind"]}/{value["seed"]}'.encode()).digest()[:16], 'little')
    bundle = map_oracle(pieces, seed)
    equal(bundle, value['bundle'])
    count = 0
    for name, state in value['states'].items():
        rows = scores_oracle(pieces, bundle['maps'], state)
        equal(rows, value['scores'][name])
        equal(diagnostics_oracle(pieces, bundle, rows), value['diagnostics'][name])
        count += len(rows)
        if value['kind'] in ('exact-copy', 'large-coordinate', 'flat'):
            keyed = {(r['scale'], r['track'], r['domain'], r['replica']): r for r in rows}
            for r in rows:
                if r['track'] == 0:
                    other = keyed[r['scale'], 1, r['domain'], r['replica']]
                    for channel in ('C', 'K'):
                        equal(r[channel], other[channel], 'copy-invariance')
    response = value['response']
    equal(response_oracle(reader, response['view'], response['event']), response['result'])
    return dict(status='verified', pieces=len(pieces), components=len(bundle['components']),
                distinct_maps=bundle['distinct_maps'], score_rows=count, kind=value['kind'])
