"""Independent B6dt reconstruction from frozen rows; no producer imports."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def signature(row):
    return tuple((s['child']['rank'], s['parent']['rank'], s['other_max_rank'], s['unique'])
                 for s in row['context']['path'])


def local_reason(row):
    context = row['context']; steps = context.get('path', [])
    if (context.get('eligible'), context.get('reason'), context.get('termination')) != (True, 'internal', 'subordinate'):
        return 'not-internal-subordinate'
    if not steps or len(steps) != context.get('reach', -2) + 1:
        return 'incomplete-path'
    if row['source']['rank'] != 2:
        return 'not-rank2'
    prior = {k: row['source'][k] for k in ('start', 'stop', 'rank')}
    for index, step in enumerate(steps):
        child, parent, other = step['child'], step['parent'], step['other_max_rank']
        if child != prior:
            return 'disconnected-path'
        if not (parent['start'] < child['start'] and child['start'] < child['stop'] and child['stop'] < parent['stop']):
            return 'invalid-containment'
        if parent['rank'] - 1 != max(child['rank'], other):
            return 'invalid-ranks'
        if index + 1 == len(steps):
            if step['unique'] or other <= child['rank']:
                return 'not-strictly-subordinate'
        elif not step['unique'] or other >= child['rank']:
            return 'nonunique-prefix'
        prior = parent
    return None if prior == context['stop_parent'] else 'incomplete-stop'


def reconstruct(row, depth, lengths):
    source, parent = row['source'], row['context']['stop_parent']
    initial = (source['start'], source['stop'], parent['start'], parent['stop'])
    assert initial[2] <= initial[0] < initial[1] <= initial[3]
    # Enumerate entire possible copy routes, then choose the unique longest one.
    # This does not use the saved route to choose any branch.
    candidates = [((), (0,))]
    for count in range(1, depth - 20):
        for choices in product((1, 2), repeat=count):
            offsets = [0]
            for d, choice in zip(range(depth, depth-count, -1), choices):
                n = lengths[str(d)]
                absolute_start = offsets[-1] + (n + 2 if choice == 2 else 0)
                if not absolute_start <= initial[2] < initial[3] <= absolute_start + n:
                    break
                offsets.append(absolute_start)
            if len(offsets) == count + 1:
                candidates.append((choices, tuple(offsets)))
    longest = max(len(c[0]) for c in candidates)
    chosen = [c for c in candidates if len(c[0]) == longest]
    assert len(chosen) == 1
    choices, offsets = chosen[0]
    states = {str(depth-i): dict(source=[initial[0]-o, initial[1]-o], parent=[initial[2]-o, initial[3]-o])
              for i, o in enumerate(offsets)}
    anchor = depth-longest
    route = [dict(depth=depth-i, copy=c) for i, c in enumerate(choices)]
    assert row['ancestry'] == dict(anchor_depth=anchor, target=states[str(anchor)]['source'],
                                   parent=states[str(anchor)]['parent'], route=route, unresolved_beyond_anchor=True)
    reason = local_reason(row)
    origin = source['start']; features = row['features']
    internal = dict(word=row['word'], features={k: features[k] for k in ('rank', 'bottom', 'children', 'child_ones', 'value', 'W', 'Z')}, path=[])
    for step in row['context']['path']:
        normalized = {name: [step[name]['start']-origin, step[name]['stop']-origin, step[name]['rank']]
                      for name in ('child', 'parent')}
        internal['path'].append(dict(**normalized, rival=step['other_max_rank'], unique=step['unique']))
    identity = hashlib.sha256(json.dumps(internal, sort_keys=True, separators=(',', ':')).encode()).hexdigest().upper()
    n = lengths[str(depth)]; provenance = dict(region='outside-two-direct-copies', protected=False, canonical_target=None, canonical_parent=None, mate_start=None)
    for copy, shift in ((1, 0), (2, n+2)):
        if shift <= initial[0] < initial[1] <= shift+n:
            protected = shift <= initial[2] < initial[3] <= shift+n
            provenance = dict(region=f'copy{copy}', protected=protected,
                              canonical_target=[initial[0]-shift, initial[1]-shift],
                              canonical_parent=[initial[2]-shift, initial[3]-shift] if protected else None,
                              mate_start=initial[0]+(n+2)*(1 if copy == 1 else -1) if protected else None)
    assert row['provenance'] == provenance
    return dict(states=states, route=route, anchor_depth=anchor,
                anchor_kind='B22-derived-prefix' if anchor == 21 else f'B{anchor}-source',
                local_context_certified=reason is None, reason=reason,
                immediate_copy_preserved=reason is None and bool(route), identity=identity,
                history_before_anchor_known=False)


def physical(depth, state):
    return (depth, *state['source'], *state['parent'])


def pair_bins(view, rows):
    """Count original physical pairs, not products of table entries."""
    paths = [tuple(map(tuple, p)) for p in view['paths']]
    gs = [paths.index(signature(r)) for r in rows]
    cs = [view['contents'].index(r['word']) for r in rows]
    answer = [0] * (2*len(view['inventories']))
    for i, j in combinations(range(len(rows)), 2):
        p, q = rows[i]['context']['stop_parent'], rows[j]['context']['stop_parent']
        if not (p['stop'] <= q['start'] or q['stop'] <= p['start']):
            continue
        for k, inv in enumerate(view['inventories']):
            if set(inv['paths']) == {gs[i], gs[j]} and set(inv['contents']) == {cs[i], cs[j]}:
                aligned = ((view['weights'][cs[i]] > view['weights'][cs[j]]) ==
                           (len(paths[gs[i]]) > len(paths[gs[j]])))
                answer[2*k+int(aligned)] += 1
    return answer


def verify():
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[3]
    results = root/'hsi_agents_project/results/hsi_v2'
    base = results/'table_lineage_feasibility'; run = base/'saved922_copy_transport_20261106'
    def guard():
        assert time.perf_counter()-started < 120, 'Checker120s cap'
        assert datetime.now(timezone.utc) < datetime.fromisoformat('2026-11-06T14:08:00+01:00'), 'Human checkpoint'
    manifest = read(run/'manifest.json'); approved = read(base/'validation_20261106.json')
    assert manifest['status'] == 'completed' and manifest['failure'] is None
    assert approved['status'] == 'passed' and approved['auditor_verdict'] == 'APPROVE'
    assert approved['code'] == manifest['code']
    for name, expected in manifest['code'].items():
        guard(); assert digest(root/name) == expected
    for entries, anchor in ((manifest['inputs'], root), (manifest['artifacts'], run)):
        for name, e in entries.items():
            guard(); assert (anchor/name).stat().st_size == e['bytes'] and digest(anchor/name) == e['sha256']
    assert {p.name for p in run.iterdir()} == set(manifest['artifacts']) | {'manifest.json'}
    package = results/'observable_table_sufficiency/readout_20261106/package_index.json'
    assert digest(package) == '24D2120875FEB9E6CDD8BFD802433B43FBFC1D5EF861A30E58A1FAFB73033072'
    entries = {e['path']: e for e in read(package)['entries']}
    def bound(path):
        guard(); name = path.relative_to(root).as_posix(); e = entries[name]
        assert digest(path) == e['sha256'] and path.stat().st_size == e['bytes']
        assert manifest['inputs'][name] == dict(sha256=e['sha256'], bytes=e['bytes'])
        return read(path)
    saved_binding = read(run/'source_bindings.json'); bindings = saved_binding['bindings']; lengths = saved_binding['lengths']
    bank_roots = dict(old=results/'common_support_bank/B22_B23_B24_fixed_bank_20261102', new=results/'second_assignment_bank/B22_B23_B24_second_bank_20261103')
    banks = {}
    for bank, folder in bank_roots.items():
        banks[bank] = {}
        for depth in ('22', '23', '24'):
            assert bound(folder/f'bank{depth}/source_binding.json') == bindings
            assert bound(folder/f'bank{depth}/lengths.json') == lengths
            banks[bank][depth] = bound(folder/f'bank{depth}/bank.json')
    sources = bindings['bindings']
    for depth, source in sources.items():
        assert entries[source['path']]['sha256'] == source['sha256']
        assert entries[source['path']]['bytes'] == source['bytes']
    for depth in (23, 24):
        c = bindings['copies'][str(depth)]; n = lengths[str(depth)]
        assert c['status'] == 'certified' and c['predecessor_chars'] == n == sources[str(depth-1)]['summary']['chars']
        assert (c['source_sha256'], c['predecessor_sha256']) == (sources[str(depth)]['sha256'], sources[str(depth-1)]['sha256'])
        assert [(p['start'], p['stop']) for p in c['copies']] == [(0, n), (n+2, 2*n+2)]
        assert sources[str(depth)]['summary']['chars'] >= 2*n+2
    prefix = results/'historical_cohort_feasibility/B22_fixed_provenance_20261102'
    pc, pm = bound(prefix/'copy_certificate.json'), bound(prefix/'manifest.json')
    assert pc == bindings['copy22'] and pc['status'] == 'exact-two-source-intervals-equal'
    n = lengths['22']; assert pc['predecessor_chars'] == n and pc['intervals'] == [[0, n], [n+2, 2*n+2]]
    assert 'no independently recovered B21' in pc['anchor'] and saved_binding['prefix_is_independent_B21'] is False
    assert pm['status'] == 'completed' and saved_binding['prefix_manifest_sha256'] == digest(prefix/'manifest.json')
    assert pm['artifacts']['copy_certificate.json'] == digest(prefix/'copy_certificate.json')
    assert [v['sha256'] for k, v in pm['inputs'].items() if k.endswith('baseline_B22.bin')] == [sources['22']['sha256']]
    assert pm['artifacts']['reference.bin'] == sources['22']['sha256']
    frozen = results/'balanced_context_forecasts/B22_train_B23_B24_balanced_two1024_20261106'
    dn = results/'context_certificate_coverage/B22_B23_B24_fixed922_20261106'
    cohorts, inventories = bound(frozen/'cohorts.json'), bound(frozen/'inventories.json')
    catalogs, coverage = bound(dn/'cohort_catalogs.json'), bound(dn/'coverage.json')
    dr = bound(dn.parent/'result_validation_receipt_20261106.json')
    assert dr['status'] == 'validated' and dr['manifest_sha256'] == digest(dn/'manifest.json')
    ds = results/'observable_table_sufficiency/twelve_views_20261106'
    certificates = bound(ds/'certificates.json'); dsmanifest = bound(ds/'manifest.json')
    receipt = bound(ds.parent/'result_validation_receipt_20261106.json')
    assert dsmanifest['status'] == 'completed' and dsmanifest['failure'] is None
    assert receipt['status'] == 'validated' and receipt['manifest_sha256'] == digest(ds/'manifest.json')
    assert certificates['status'] == 'table-sufficient-certified'
    result = read(run/'lineages.json'); expected_keys = {f'{b}:copy{c}:{d}' for b in ('old', 'new') for c in (1, 2) for d in (22, 23, 24)}
    assert set(cohorts) == set(result['cohorts']) == set(result['proofs']) == expected_keys
    rows, views, proofs, tables = {}, {}, {}, {}
    byphysical, byanchor = defaultdict(list), defaultdict(list)
    physical_bins = {}
    for key, cohort in cohorts.items():
        guard(); bank, region, depth = key.split(':'); d = int(depth)
        candidates = {r['id']: r for r in banks[bank][depth]['rows']}
        certified = {r['id']: r for r in catalogs[bank]['by_depth'][depth]['rows']}
        rows[key] = rs = [candidates[i] for i in cohort['retained_ids']]
        assert [e['target_id'] for e in coverage[key]] == cohort['retained_ids']
        for r, e in zip(rs, coverage[key]):
            assert r == certified[r['id']]
            s, p = r['source'], r['context']['stop_parent']
            assert 0 <= p['start'] < p['stop'] <= sources[depth]['summary']['chars']
            assert e['physical'] == [depth, s['start'], s['stop'], p['start'], p['stop']]
            assert e['evidence'] and all(a['source_sha256'] == sources[depth]['sha256'] for a in e['evidence'])
            assert len({a['context_sha256'] for a in e['evidence']}) == 1
            assert hashlib.sha256(r['word'].encode('ascii')).hexdigest().upper() == r['features']['source_sha256']
        v = bound(frozen/(key.replace(':', '_')+'_view.json')); views[key] = v
        paths = [tuple(map(tuple, p)) for p in v['paths']]
        gs = [paths.index(signature(r)) for r in rs]; cs = [v['contents'].index(r['word']) for r in rs]
        assert gs == v['site_paths'] and [cs.count(c) for c in range(8)] == v['counts']
        assert len(paths) == 5 and len(v['contents']) == 8 and len(v['inventories']) == len(inventories) == 20
        assert certificates['cells'][key]['complete']
        for i, r in enumerate(rs):
            p = r['context']['stop_parent']
            for j, other in enumerate(rs):
                q = other['context']['stop_parent']
                assert v['adjacency'][i][j] == (i != j and (p['stop'] <= q['start'] or q['stop'] <= p['start']))
        t = [[sum(g == a and c == b for g, c in zip(gs, cs)) for b in range(8)] for a in range(5)]
        tables[key] = t
        expected_table = [[x-1 for x in row] for row in bound(frozen/(key.replace(':', '_')+'_affinities.json'))] if d == 22 else certificates['original_checks'][key]['table']
        assert t == expected_table
        proofs[key] = []
        for row in rs:
            rebuilt = reconstruct(row, d, lengths); rebuilt.update(id=row['id'], cohort=key); proofs[key].append(rebuilt)
            member = (key, row['id'], rebuilt['identity'], rebuilt['local_context_certified'])
            byphysical[physical(d, rebuilt['states'][depth])].append(member)
            if rebuilt['local_context_certified']:
                byanchor[physical(rebuilt['anchor_depth'], rebuilt['states'][str(rebuilt['anchor_depth'])])].append(member)
        assert proofs[key] == result['proofs'][key]
        summary = dict(entries=len(rs), table=t, local_context_certified=sum(p['local_context_certified'] for p in proofs[key]),
                       immediate_copy_preserved=sum(p['immediate_copy_preserved'] for p in proofs[key]),
                       anchor_counts=dict(Counter(p['anchor_kind'] for p in proofs[key])),
                       unresolved=[dict(id=p['id'], reason=p['reason'] or 'parent-outside-certified-copy') for p in proofs[key] if not p['immediate_copy_preserved']])
        assert summary == result['cohorts'][key]
        physical_bins[key] = pair_bins(v, rs)
        print('Reconstructed frozen row identities, copy routes and original table:', key, flush=True)
    for mapping in (byphysical, byanchor):
        assert all(len({m[2] for m in members}) == 1 for members in mapping.values())
    assert result['physical_multiplicities'] == [dict(key=list(k), members=[list(m[:2]) for m in v]) for k, v in sorted(byphysical.items())]
    assert result['anchor_multiplicities'] == [dict(key=list(k), kind='B22-derived-prefix' if k[0] == 21 else f'B{k[0]}-source', members=[list(m[:2]) for m in v]) for k, v in sorted(byanchor.items())]
    transition_counts = []
    for saved in result['transitions']:
        d = saved['source_depth']; assert saved['target_depth'] == d+1 and d in (22, 23)
        expected_links = []; src, dst = set(), set()
        for key in cohorts:
            if not key.endswith(f':{d+1}'):
                continue
            for p in proofs[key]:
                if not p['local_context_certified'] or str(d) not in p['states']:
                    continue
                source_key = physical(d, p['states'][str(d)])
                origin = [m for m in byphysical.get(source_key, []) if m[3]]
                if origin:
                    assert all(m[2] == p['identity'] for m in origin)
                    src.add(source_key); dst.add(physical(d+1, p['states'][str(d+1)]))
                    expected_links.append(dict(target_cohort=key, target_id=p['id'], source_physical=list(source_key), source_entries=[list(m[:2]) for m in origin]))
        expected = dict(source_depth=d, target_depth=d+1, source_distinct_physical=sum(k[0] == d for k in byphysical),
                        target_distinct_physical=sum(k[0] == d+1 for k in byphysical), matched_source_physical=len(src), matched_target_physical=len(dst),
                        links=expected_links, observed_sampled_copy_links=bool(expected_links), link_record_unit='target-cohort-entry')
        assert saved == expected
        transition_counts.append(dict(source_depth=d, target_depth=d+1, source_matches=len(src), target_matches=len(dst)))
    assert len(result['transitions']) == 2
    controls_checked = images_checked = bins_checked = 0
    controls = {(c['cohort'], c['destination']): c for c in result['copy_controls']}
    expected_controls = {(k, d) for k in cohorts for d in range(int(k.split(':')[-1])+1, 25)}
    assert set(controls) == expected_controls and len(controls) == len(result['copy_controls'])
    for (key, destination), saved in controls.items():
        guard(); d = int(key.split(':')[-1]); controls_checked += 1
        if not all(p['local_context_certified'] for p in proofs[key]):
            assert saved == dict(cohort=key, destination=destination, status='not-certified-internal-context')
            continue
        images = [((), 0)]
        for next_depth in range(d+1, destination+1):
            images = [(choices+(copy,), offset+(lengths[str(next_depth)]+2 if copy == 2 else 0))
                      for choices, offset in images for copy in (1, 2)]
        expected_images = [dict(copies=list(choices), offset=offset,
                                groups=[dict(id=r['id'], source=[r['source']['start']+offset, r['source']['stop']+offset],
                                             parent=[r['context']['stop_parent']['start']+offset, r['context']['stop_parent']['stop']+offset]) for r in rows[key]])
                           for choices, offset in images]
        assert saved['images'] == expected_images
        # Verify every transported parent is in its certified full-source image,
        # and every pair of such full-source images is disjoint.
        full_length = sources[str(d)]['summary']['chars']
        intervals = [(offset, offset+full_length) for _, offset in images]
        assert all(a[1] <= b[0] or b[1] <= a[0] for a, b in combinations(intervals, 2))
        for image, interval in zip(expected_images, intervals):
            assert all(interval[0] <= g['parent'][0] < g['parent'][1] <= interval[1] for g in image['groups'])
            assert interval[1] <= sources[str(destination)]['summary']['chars']
        k = len(images); union = [[k*n for n in line] for line in tables[key]]
        products = []
        v = views[key]
        for inv in v['inventories']:
            low_g, high_g = sorted(inv['paths'], key=lambda g: len(v['paths'][g]))
            low_c, high_c = sorted(inv['contents'], key=lambda c: v['weights'][c])
            products.extend([union[low_g][high_c]*union[high_g][low_c], union[low_g][low_c]*union[high_g][high_c]])
        assert products == [k*k*b for b in physical_bins[key]]
        assert saved == dict(cohort=key, destination=destination, status='exact-copy-control', images=expected_images,
                             multiplicity=k, table_per_image=tables[key], union_table=union, bin_multiplier=k*k,
                             score_and_support_preserved=True, independent_replicas=False, transformed_H_branch_measured=False)
        images_checked += k; bins_checked += len(products)
    total = sum(map(len, rows.values()))
    assert total == result['cohort_entries'] == 922 and result['distinct_physical_sites'] == len(byphysical)
    assert result['certified_anchor_classes'] == len(byanchor)
    assert result['status'] == 'completed-lineage-feasibility' and result['controls_unchanged'] and result['prior_predictor_verdict_unchanged']
    assert result['historical_independence_claim'] is False and result['new_H_calls'] == result['new_payload_queries'] == 0
    guard()
    report = dict(status='reconstructed', manifest_sha256=digest(run/'manifest.json'), verifier_sha256=digest(Path(__file__)),
                  code_identities=len(manifest['code']), bound_inputs=len(manifest['inputs']), artifacts=len(manifest['artifacts']),
                  cohorts=len(rows), cohort_entries=total, distinct_physical_sites=len(byphysical), anchor_classes=len(byanchor),
                  local_context_certified=sum(p['local_context_certified'] for ps in proofs.values() for p in ps),
                  immediate_copy_preserved=sum(p['immediate_copy_preserved'] for ps in proofs.values() for p in ps),
                  transitions=transition_counts, copy_controls=controls_checked, copy_images=images_checked,
                  original_pair_bins=sum(map(len, physical_bins.values())), scaled_control_bins=bins_checked,
                  new_payload_queries=0, new_draws=0, measured_validation_seconds=time.perf_counter()-started)
    with (base/'result_reconstruction_20261106.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2); f.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    verify()
