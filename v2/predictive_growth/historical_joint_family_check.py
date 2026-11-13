"""B6eu independent saved-file checker: Cartesian labels and literal bits."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from itertools import product
import json
from math import factorial
from pathlib import Path
import time
import psutil


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def check(root, run, config):
    prior = root / config['prior_run']
    for folder_key, package_key, receipt_key, names in [
        ('prior_run', 'first_package', 'first_receipt', ['controls_before_responses.json', 'schedule.json', 'frame_binding.json'] + [f'case{i:02}.json' for i in range(12)]),
        ('second_run', 'second_package', 'second_receipt', ['prefix_certificate.json', 'response.json', 'changes_before_response.json'])]:
        package = {e['path']: e for e in read(root / config[package_key])['entries']}
        folder = Path(config[folder_key])
        old_manifest = read(root / folder / 'manifest.json')
        assert old_manifest['status'] == 'completed'
        for name in ['manifest.json', *names]:
            relative = (folder / name).as_posix()
            digest = hashlib.sha256((root / relative).read_bytes()).hexdigest().upper()
            assert digest == package[relative]['sha256']
            if name != 'manifest.json':
                assert digest == old_manifest['artifacts'][name]['sha256']
        receipt_path = config[receipt_key]
        assert hashlib.sha256((root / receipt_path).read_bytes()).hexdigest().upper() == package[receipt_path]['sha256']
        receipt = read(root / receipt_path)
        assert receipt['status'] == 'passed'
        assert receipt['run_manifest_sha256'] == hashlib.sha256((root / folder / 'manifest.json').read_bytes()).hexdigest().upper()
    cases = [read(prior / f'case{i:02}.json') for i in range(12)]
    control_pack = read(prior / 'controls_before_responses.json')
    assert len(control_pack['controls']) == 12 and control_pack['responses_used_for_selection'] is False
    assert all(c['case'] == i and c['control'] == control_pack['controls'][i] for i, c in enumerate(cases))
    plan = read(prior / 'schedule.json')
    frame = read(prior / 'frame_binding.json')
    assert frame['frame'] == '(W0)1' and frame['state'] == 0 and frame['site_shift'] == 1
    assert plan['geometry'] == [30000000000, 500000000, 10000]
    assert plan['input_chars'] == frame['frame_chars']
    raw, maps = {}, {}
    for case in cases:
        c = case['control']
        for local, oid in enumerate(c['origin_indices']):
            sites = sorted((s['copy'], s['start'], s['stop']) for s in c['sites'] if s['origin'] == local)
            word = c['words'][local]
            assert all(s['word'] == word for s in c['sites'] if s['origin'] == local)
            item = (tuple(c['origins'][local]), word, sites)
            assert oid not in raw or raw[oid] == item
            raw[oid] = item
        for row in case['ledger']:
            site = c['sites'][row['site']]
            assert row['copy'] == site['copy'] and row['origin'] == site['origin']
            assert row['input_position'] == site['start'] + 1 + row['local_offset']
            key = row['input_position'], row['chunk']
            value = {k: row[k] for k in ('mode', 'pruned_chars', 'post_prune_offset', 'drop', 'retained_offset')}
            assert key not in maps or maps[key] == value
            maps[key] = value
    groups = defaultdict(list)
    for oid, (span, word, sites) in sorted(raw.items()):
        assert word.startswith('(') and word.endswith(')') and set(word[1:-1]) == {'0', '1'}
        assert [s[0] for s in sites] == [1, 2]
        assert sites[0][1:] == span and sites[1][1] - sites[0][1] == 90362617150
        assert all(z - a == len(word) for _, a, z in sites)
        groups[(len(word), word.count('1'))].append(oid)
    intervals = sorted((a, z) for _, _, sites in raw.values() for _, a, z in sites)
    assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))
    # All saved words are flat leaves; length and exact parentheses mask coincide.
    block_rows = []
    allowed = {}
    for key, ids in groups.items():
        words = sorted({raw[i][1] for i in ids})
        counts = [sum(raw[i][1] == w for i in ids) for w in words]
        size = factorial(len(ids))
        for n in counts:
            size //= factorial(n)
        block_rows.append(dict(origins=ids, texts=words, counts=counts, assignments=size))
        allowed.update({i: words for i in ids})
    # Producer orders the parenthesis masks lexically, hence shorter flat leaves first.
    block_rows.sort(key=lambda b: len(b['texts'][0]))
    fam = read(run / 'family_before_enumeration.json')
    assert fam['classes'] == block_rows
    assert [o['id'] for o in fam['origins']] == sorted(raw)
    for o in fam['origins']:
        span, word, sites = raw[o['id']]
        assert o == dict(id=o['id'], span=list(span), word=word,
                         sites=[dict(copy=c, start=a, stop=z) for c, a, z in sites], allowed=allowed[o['id']])
    expected_rows = []
    for oid, (_, word, sites) in sorted(raw.items()):
        offsets = [p for p in range(len(word)) if any(w[p] != word[p] for w in allowed[oid])]
        for copy, a0, z0 in sites:
            a, z = a0 + 1, z0 + 1
            for offset in offsets:
                p = a + offset
                chunks = [c for c in plan['chunks'] if c['start'] <= p < c['stop']]
                assert chunks
                for chunk in chunks:
                    r = dict(origin=oid, copy=copy, local_offset=offset, input_position=p, chunk=chunk['id'])
                    if chunk['start'] <= a and z <= chunk['stop']:
                        assert (p, chunk['id']) not in maps or maps[p, chunk['id']]['mode'] == 'collapsed-same-and'
                        r.update(mode='collapsed-same-and', evidence='whole allowed leaf AND0')
                    elif (p, chunk['id']) not in maps:
                        r.update(mode='unresolved-map', evidence='missing exact partial map')
                    else:
                        old = maps[p, chunk['id']]
                        q, n = old['post_prune_offset'], old['pruned_chars']
                        drop = 10000 if chunk['ordinal'] > 0 and n > 10000 else 0
                        assert 0 <= q < n and old['drop'] == drop
                        assert old['mode'] == ('retained-copy' if q >= drop else 'trimmed-copy')
                        assert old['retained_offset'] == (q - drop if q >= drop else None)
                        r.update(old, evidence='saved exact position/chunk')
                    expected_rows.append(r)
    dep = read(run / 'dependencies_before_enumeration.json')
    assert dep == dict(rows=expected_rows, counts=dict(Counter(r['mode'] for r in expected_rows)),
                       complete=all(r['mode'] != 'unresolved-map' for r in expected_rows),
                       variable_input_positions=len({r['input_position'] for r in expected_rows}))
    images = sorted((r for r in expected_rows if r['mode'] == 'retained-copy'), key=lambda r: (r['chunk'], r['retained_offset']))
    output_keys = [(r['chunk'], r['retained_offset']) for r in images]
    assert len(output_keys) == len(set(output_keys))
    baseline = ''.join(raw[r['origin']][1][r['local_offset']] for r in images)
    # Cartesian labels filtered by exact margins, independent of multiset recursion.
    blocks = []
    for block in block_rows:
        target = Counter({i: n for i, n in enumerate(block['counts'])})
        blocks.append([labels for labels in product(range(len(block['texts'])), repeat=len(block['origins']))
                       if Counter(labels) == target])
    expected = []
    for choices in product(*blocks):
        assignment = {oid: block['texts'][label] for block, labels in zip(block_rows, choices)
                      for oid, label in zip(block['origins'], labels)}
        assert Counter(assignment.values()) == Counter(word for _, word, _ in raw.values())
        for copy in [1, 2]:
            assert Counter(assignment[oid] for oid, (_, _, sites) in raw.items() for c, _, _ in sites if c == copy) == Counter(
                word for _, word, sites in raw.values() for c, _, _ in sites if c == copy)
        bits = ''.join(assignment[r['origin']][r['local_offset']] for r in images)
        expected.append(dict(labels=[list(c) for c in choices], original=all(assignment[i] == raw[i][1] for i in raw),
                             F1_variable_values=bits, F1_distance=sum(x != y for x, y in zip(bits, baseline)) if dep['complete'] else None,
                             F1_ones_delta=bits.count('1') - baseline.count('1') if dep['complete'] else None))
    actual = read(run / 'assignments.json')
    assert actual == dict(assignments=expected, output_keys=[list(x) for x in output_keys], original_values=baseline,
                          full_output_patterns=dict(Counter(r['F1_variable_values'] for r in expected)) if dep['complete'] else None)
    assert len(expected) == fam['assignment_count'] and sum(r['original'] for r in expected) == 1
    prefix = read(root / config['second_run'] / 'prefix_certificate.json')
    response = read(root / config['second_run'] / 'response.json')
    second = read(run / 'second_pass.json')
    assert prefix['status'] == 'certified' and response['status'] == 'erasure-certified'
    if not dep['complete']:
        assert second == dict(status='unresolved', reason='incomplete first map')
    elif len(response['ledger']) != 1 or response['ledger'][0]['kind'] != 'and':
        assert second == dict(status='unresolved', reason='unsupported saved H2 map')
    else:
        leaf = response['ledger'][0]
        assert len(response['ledger']) == 1 and leaf['kind'] == 'and'
        known = {x['position']: x['original'] for x in leaf['changes']}
        segments = {s['chunk']: s for s in prefix['segments']}
        positions = []
        unresolved = None
        for image in images:
            if image['chunk'] not in segments:
                unresolved = 'missing global output offset'
                break
            seg = segments[image['chunk']]
            assert seg['pruned_chars'] == image['pruned_chars'] and seg['drop'] == image['drop']
            p = seg['output'][0] + image['retained_offset']
            if p not in known:
                unresolved = 'variable support outside saved H2 certificate'
                break
            assert leaf['input'][0] < p < leaf['input'][1] - 1
            assert known[p] == raw[image['origin']][1][image['local_offset']]
            positions.append(p)
        if unresolved is not None:
            assert second == dict(status='unresolved', reason=unresolved)
        else:
            fixed = leaf['zeros_original'] - sum(known[p] == '0' for p in positions)
            assert len(positions) == len(set(positions))
            assert second == dict(status='erasure-certified' if fixed > 0 else 'unresolved', whole_H2_equal=True if fixed > 0 else None,
                                  potential_F1_positions=sorted(positions), fixed_zeros=fixed, H2_leaf=leaf['input'],
                                  H2_output_position=leaf['output_position'], method='complete joint variable support plus saved unchanged-zero obstruction')
            if fixed > 0:
                for row in expected:
                    zeros = fixed + row['F1_variable_values'].count('0')
                    assert zeros > 0
    summary = read(run / 'summary.json')
    assert summary['status'] == 'completed' and summary['origins'] == len(raw)
    assert summary['physical_sites'] == sum(len(x[2]) for x in raw.values()) and summary['classes'] == len(block_rows)
    assert summary['semantic_assignments'] == len(expected) and summary['first_map_complete'] == dep['complete']
    assert summary['map_counts'] == dep['counts'] and summary['variable_input_positions'] == dep['variable_input_positions']
    assert summary['F1_distances'] == dict(Counter(str(r['F1_distance']) for r in expected))
    assert summary['F1_ones_deltas'] == dict(Counter(str(r['F1_ones_delta']) for r in expected))
    assert summary['F1_distinct_words'] == (len(actual['full_output_patterns']) if dep['complete'] else None)
    assert summary['H2_status'] == second['status'] and summary['whole_H2_family_equal'] == second.get('whole_H2_equal')
    assert summary['source_payload_reads'] == summary['new_H_passes'] == 0 and summary['probability_measure'] is None
    return dict(status='passed', origins=len(raw), assignments=len(expected), variable_input_positions=dep['variable_input_positions'],
                image_counts=dep['counts'], F1_patterns=actual['full_output_patterns'], H2=second,
                independence='No producer imports; Cartesian label assignments, literal stored bits and reconstructed physical margins')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    root, run = Path(args.root), Path(args.run)
    config = read(args.config)
    manifest = read(run / 'manifest.json')
    assert manifest['status'] == 'completed' and config['status'] == 'approved'
    assert hashlib.sha256(Path(args.config).read_bytes()).hexdigest().upper() == manifest['validation_sha256']
    assert datetime.now().astimezone() < datetime.fromisoformat(config['main_cutoff'])
    assert manifest['inputs'] == config['inputs']
    checked = 0
    entries = [(root / e['path'], e) for e in manifest['inputs']]
    entries.extend((run / name, e) for name, e in manifest['artifacts'].items())
    for path, entry in entries:
        assert path.suffix.lower() != '.bin', 'No payload reads'
        data = path.read_bytes()
        assert len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest().upper() == entry['sha256'].upper()
        checked += 1
    result = check(root, run, config)
    assert datetime.now().astimezone() < datetime.fromisoformat(config['main_cutoff'])
    peak = psutil.Process().memory_info().peak_wset
    assert peak < 4 << 30
    assert sum(p.stat().st_size for p in run.parent.rglob('*') if p.is_file()) < 127 << 20
    result.update(checked_identities=checked, elapsed_seconds=time.monotonic()-started, checked_at=datetime.now().astimezone().isoformat(),
                  run_manifest_sha256=hashlib.sha256((run / 'manifest.json').read_bytes()).hexdigest().upper(), rss_peak_bytes=peak)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"B6eu separate check passed: {result['assignments']} assignments; {checked} identities.")


if __name__ == '__main__':
    main()
