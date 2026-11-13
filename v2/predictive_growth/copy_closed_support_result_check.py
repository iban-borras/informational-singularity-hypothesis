"""Separate B6ek saved-certificate/result reconstruction; no producer imports."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    path = Path(path)
    assert path.stat().st_size <= 2 << 20, 'Compact record limit'
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def check(config, run):
    started = time.monotonic()
    cfg, manifest = read(config), read(run / 'manifest.json')
    assert cfg['status'] == 'approved' and manifest['status'] == 'completed'
    assert manifest['validation_sha256'] == digest(config)
    for entry in cfg['inputs']:
        assert digest(ROOT / entry['path']) == entry['sha256']
    for name, identity in manifest['artifacts'].items():
        path = run / name
        assert path.stat().st_size == identity['bytes'] and digest(path) == identity['sha256']
    data = lambda key: read(ROOT / cfg[key])
    package = {x['path']: x['sha256'] for x in data('source_package')['entries']}
    for key in ('bridge_manifest', 'bridge_result', 'bindings', 'copies'):
        assert package[cfg[key]] == digest(ROOT / cfg[key])
    bridge, result, bindings, copies = (data(k) for k in ('bridge_manifest', 'bridge_result', 'bindings', 'copies'))
    old, grammar = data('old_receipt'), data('grammar_manifest')
    source = data('ej_summary')['source_sha256']
    assert grammar['artifacts']['inputs/B23.json'] == digest(ROOT / cfg['old_receipt'])
    assert old['state_sha256'] == source and old['depth'] == 23
    assert bridge['status'] == 'completed'
    assert bridge['artifacts']['baseline_result.json'] == digest(ROOT / cfg['bridge_result'])
    assert bridge['artifacts']['baseline_B23.bin'] == bindings['23']['sha256']
    retained = [v['sha256'] for k, v in bridge['inputs'].items() if k.replace('\\', '/').endswith('/sources/B23.bin')]
    assert retained == [source]
    assert any(x['depth'] == 23 and x['method'] == 'separate-exact-word-equality' for x in result['verification'])
    cert = copies['23']; n = bindings['22']['summary']['chars']
    assert n > 0 and cert['status'] == 'certified'
    assert cert['source_sha256'] == bindings['23']['sha256'] and cert['predecessor_sha256'] == bindings['22']['sha256']
    assert cert['predecessor_chars'] == n
    intervals = [(0, n), (n + 2, 2 * n + 2)]
    assert [(c['start'], c['stop']) for c in cert['copies']] == intervals
    physical = data('catalogue')['physical']; pairs = data('ej_support')['equal_ones_content_pairs']
    assert len(physical) == 35 and len(pairs) == 2
    locations = {(p['start_char'], p['stop_char']): p for p in physical}
    assert len(locations) == 35 and len({p['id'] for p in physical}) == 35
    ordered = sorted(locations)
    assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))
    records = []
    for number, words in enumerate(pairs):
        saved = read(run / f'family{number}.json')
        assert saved['words'] == words and words[0] != words[1]
        assert len(words[0]) == len(words[1]) and words[0].count('1') == words[1].count('1')
        assert all(w[0] == '(' and w[-1] == ')' and set(w[1:-1]) <= {'0', '1'} and '0' in w for w in words)
        selected = [p for p in physical if p['actual'] in words]
        expected = {}; origins = {}
        for p in selected:
            x, z = p['start_char'], p['stop_char']
            assert z - x == len(p['actual'])
            route = [(j + 1, x - lo, z - lo) for j, (lo, hi) in enumerate(intervals) if lo <= x and z <= hi]
            assert len(route) <= 1
            row = dict(id=p['id'], start=x, stop=z, status='outside-projection')
            if route:
                j, a, b = route[0]; key = (a, b); value = words.index(p['actual'])
                assert key not in origins or origins[key] == value
                origins[key] = value
                row.update(status='included', copy=j, origin=[a, b])
            expected[p['id']] = row
        assert saved['original_sites'] == [expected[p['id']] for p in selected]
        keys = sorted(origins); observed = [origins[k] for k in keys]
        assert all(a[1] <= b[0] for a, b in zip(keys, keys[1:]))
        assert saved['observed'] == observed and len(saved['closed_origins']) == len(keys)
        added = 0
        for row, key in zip(saved['closed_origins'], keys):
            assert row['origin'] == list(key) and row['observed'] == origins[key]
            assert len(row['sites']) == 2
            for j, site in enumerate(row['sites']):
                location = (key[0] + intervals[j][0], key[1] + intervals[j][0])
                assert (site['start'], site['stop']) == location and site['copy'] == j + 1
                prior = locations.get(location)
                assert site['catalogue_id'] == (prior['id'] if prior else None)
                if prior: assert prior['actual'] == words[origins[key]]
                else: added += 1
        # Exhaustive bit patterns, separate from the producer's subset enumeration.
        assert len(keys) <= 16, 'Independent finite reconstruction ceiling'
        assignments = {x for x in itertools.product((0, 1), repeat=len(keys)) if sum(x) == sum(observed)}
        actual = [tuple(x) for x in saved['assignments']]
        assert len(actual) == len(set(actual)) and set(actual) == assignments
        assert tuple(observed) in assignments and saved['observed_admissible'] is True
        for assignment in actual:
            for multiplicity in (1, 2):
                assert Counter(v for v in assignment for _ in range(multiplicity)) == Counter(v for v in observed for _ in range(multiplicity))
        supported = len(set(observed)) == 2
        verdict = 'mobile-in-declared-projection' if supported and len(assignments) > 1 else 'missing-content-in-projection'
        assert saved['assignment_count'] == len(assignments) and saved['verdict'] == verdict
        assert saved['added_counterparts'] == added and saved['outside_sites'] == sum(x['status'] == 'outside-projection' for x in expected.values())
        assert saved['ancestor_context_content_inventories_certified'] is False and saved['earlier_ancestry_independence'] is False
        records.append(dict(chars=len(words[0]), origins=len(keys), assignments=len(assignments), verdict=verdict, outside_sites=saved['outside_sites'], added_counterparts=added))
    summary = read(run / 'summary.json')
    assert summary['new_source_queries'] == summary['association_scores'] == summary['new_H_P_passes'] == 0
    for row, expected in zip(summary['families'], records):
        for key in ('chars', 'origins', 'verdict', 'outside_sites', 'added_counterparts'): assert row[key] == expected[key]
        assert row['assignment_count'] == expected['assignments']
    return dict(status='verified', scope='saved certificate bridge, complete routes and exact declared inventories; no new historical validation', families=records, seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    answer = check(args.config, args.run)
    args.output.write_text(json.dumps(answer, indent=2) + '\n', encoding='utf8')
    print('B6ek independent finite reconstruction:', answer['status'])
