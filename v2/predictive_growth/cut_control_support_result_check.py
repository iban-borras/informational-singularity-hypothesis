"""Independent B6en saved-evidence reconstruction; no producer imports."""
import argparse
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import re
import time
import psutil

ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def read(path):
    path = Path(path)
    assert path.stat().st_size <= 16 << 20, 'Compact record limit'
    return json.loads(path.read_text(encoding='utf8'))


def check(config, run):
    started = time.monotonic()
    cfg, manifest = read(config), read(run / 'manifest.json')
    deadline = datetime.datetime.fromisoformat(cfg['checkpoint'])
    process = psutil.Process(); peak = 0
    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        assert peak <= 4 << 30, 'Verifier RSS cap'
        assert datetime.datetime.now(datetime.timezone.utc) < deadline, 'Whole-stage deadline'
    guard()
    assert cfg['status'] == 'approved' and manifest['status'] == 'completed'
    assert manifest['validation_sha256'] == digest(config)
    for row in cfg['inputs']:
        path = ROOT / row['path']
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256']
    for name, row in manifest['artifacts'].items():
        path = run / name
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256']
    data = lambda key: read(ROOT / cfg[key])
    parent = {x['path']: x['sha256'] for x in data('parent_package')['entries']}
    for key in ('bindings', 'copies', 'bridge', 'bridge_manifest', 'catalogue', 'global_binding', 'ad_manifest'):
        assert parent[cfg[key]] == digest(ROOT / cfg[key])
    ae, ad = data('ae_manifest'), data('ad_manifest')
    assert digest(ROOT / cfg['ae_manifest']) == '8C08A7C39E930E77FB1F4B6A17498FEA10744EE46A8E4E48FEBF2E89C00E9A65'
    assert ae['status'] == ad['status'] == 'completed'
    for key, name in (('windows', 'windows.json'), ('selection', 'selection.json'), ('dispatch', 'dispatch_verification.json')):
        assert ae['artifacts'][name] == digest(ROOT / cfg[key])
    for key in ('catalogue', 'global_binding'):
        assert ad['artifacts'][key + '.json'] == digest(ROOT / cfg[key])
    source = data('global_binding')['source_sha256']
    assert ae['inputs']['hsi_agents_project/results/hsi_v2/grammar_modules/B23_census_20261019/inputs/B23.bin']['sha256'] == source
    bm, bridge, bindings, copies = (data(k) for k in ('bridge_manifest', 'bridge', 'bindings', 'copies'))
    n = bindings['22']['summary']['chars']; copies = copies['23']
    assert bm['status'] == 'completed' and n == 90362617148
    assert bm['artifacts']['baseline_result.json'] == digest(ROOT / cfg['bridge'])
    assert bm['artifacts']['baseline_B23.bin'] == bindings['23']['sha256']
    old = [v['sha256'] for p, v in bm['inputs'].items() if p.replace('\\', '/').endswith('/sources/B23.bin')]
    assert old == [source]
    assert any(x['depth'] == 23 and x['method'] == 'separate-exact-word-equality' for x in bridge['verification'])
    assert copies['status'] == 'certified' and copies['source_sha256'] == bindings['23']['sha256']
    assert copies['predecessor_sha256'] == bindings['22']['sha256'] and copies['predecessor_chars'] == n
    intervals = [(0, n), (n + 2, 2 * n + 2)]
    assert [(c['start'], c['stop']) for c in copies['copies']] == intervals
    windows, selection, catalogue = data('windows'), data('selection'), data('catalogue')['physical']
    chunks = selection['chunks']
    assert len(windows) == len({w['id'] for w in windows}) == 43 and len(chunks) == 514 and len(catalogue) == 35
    assert data('dispatch') == dict(inner_chunks=514, outer_blocks=12, status='verified')
    assert [c['id'] for c in chunks] == list(range(514))
    support, selected, summary = (read(run / name) for name in ('support.json', 'selected_control.json', 'summary.json'))
    physical = {}; boundaries = []; occurrences = 0
    def add(a, z, word, label, window=False):
        assert re.fullmatch(r'\([01]+\)', word) and 3 <= len(word) <= 512 and z - a == len(word)
        key = a, z
        if key not in physical:
            physical[key] = dict(start=a, stop=z, word=word, labels=[], partial_images=[])
        row = physical[key]; assert row['word'] == word
        row['labels'].append(label)
        if window:
            row['partial_images'] = [dict(chunk=c['id'], start=c['start'], stop=c['stop'],
                missing_opening=c['start'] > a, missing_closing=c['stop'] < z) for c in chunks
                if a < c['start'] < z - 1 or a + 1 < c['stop'] < z]
    for w in windows:
        guard(); text = w['text']; assert len(text) == w['stop'] - w['start'] == 512
        assert hashlib.sha256(text.encode()).hexdigest().upper() == w['sha256']
        sw = next(x for x in selection['windows'] if x['id'] == w['id'])
        assert all(w[k] == v for k, v in sw.items())
        boundaries.append(dict(window=w['id'], starts_in_bits=text[0] in '01', ends_in_bits=text[-1] in '01'))
        for match in re.finditer(r'\([01]+\)', text):
            occurrences += 1
            add(w['start'] + match.start(), w['start'] + match.end(), match.group(), w['id'], True)
    for p in catalogue:
        add(p['start_char'], p['stop_char'], p['actual'], p['id'])
    ordered = [physical[k] for k in sorted(physical)]
    assert support['physical'] == ordered and support['boundary_censoring'] == boundaries
    outside = []; groups = {}
    for p in ordered:
        routes = [(p['start'] - lo, p['stop'] - lo) for lo, hi in intervals if lo <= p['start'] < p['stop'] <= hi]
        assert len(routes) <= 1
        if not routes: outside.append(p); continue
        key = routes[0]
        groups.setdefault(key, []).append(p)
    origins = []
    keys = sorted(groups)
    assert all(a[1] <= b[0] for a, b in zip(keys, keys[1:]))
    for key in keys:
        sites = groups[key]; assert len({p['word'] for p in sites}) == 1
        origins.append(dict(origin=list(key), word=sites[0]['word'], observed_sites=sites,
                            target=any(bool(p['partial_images']) for p in sites)))
    assert support['origins'] == origins and support['outside_projection'] == outside
    assert len(origins) <= 8192
    attempts = len(origins) * (len(origins) - 1) // 2
    assert attempts <= 2000000
    pairs = []
    for i, a in enumerate(origins):
        guard()
        for j in range(i + 1, len(origins)):
            b = origins[j]
            if (a['target'] or b['target']) and a['word'] != b['word'] and len(a['word']) == len(b['word']) and Counter(a['word']) == Counter(b['word']):
                pairs.append([i, j])
    assert len(pairs) <= 100000 and support['candidate_pairs'] == pairs and support['pair_attempts'] == attempts
    added = 0
    if not pairs:
        assert selected is None
    else:
        chosen = [origins[i] for i in pairs[0]]
        assert selected['origin_indices'] == pairs[0] and selected['origins'] == [x['origin'] for x in chosen]
        assert selected['words'] == [x['word'] for x in chosen]
        expected_sites = []
        for i, row in enumerate(chosen):
            a, z = row['origin']
            for copy, (offset, _) in enumerate(intervals, 1):
                key = a + offset, z + offset; prior = physical.get(key)
                if prior: assert prior['word'] == row['word']
                added += prior is None
                expected_sites.append(dict(origin=i, copy=copy, start=key[0], stop=key[1], word=row['word'],
                    previously_in_bank=prior is not None, certificate='certified full-copy transport through exact word bridge'))
        assert selected['sites'] == expected_sites and len({(p['start'], p['stop']) for p in expected_sites}) == 4
        assert selected['assignments'] == [[0, 1], [1, 0]] and selected['inventory_per_frontier_and_each_copy'] == {'0': 1, '1': 1}
        for assignment in selected['assignments']:
            for stratum in ('frontier', 1, 2):
                assert Counter(chosen[x]['word'] for x in assignment) == Counter(x['word'] for x in chosen)
        assert selected['target_origins'] == [i for i, row in enumerate(chosen) if row['target']]
        assert selected['changed_offsets'] == [i for i, (a, b) in enumerate(zip(*selected['words'])) if a != b]
        assert selected['added_counterparts'] == added and selected['coherent_control_certified'] is True and selected['H_survival_tested'] is False
    expected = dict(status='completed', windows=43, window_leaf_occurrences=occurrences, catalogue_sites=35,
        physical_bank_leaves=len(ordered), target_physical_leaves=sum(bool(p['partial_images']) for p in ordered),
        eligible_origins=len(origins), target_origins=sum(p['target'] for p in origins), outside_projection=len(outside),
        candidate_pairs=len(pairs), pair_attempts=attempts, selected_control_certified=bool(pairs), added_counterparts=added,
        verdict='coherent-control-supported' if pairs else 'no-compatible-pair-in-fixed-bank',
        new_source_queries=0, new_H_P_passes=0, H_survival_tested=False, full_source_census=False)
    assert summary == expected
    guard()
    return dict(status='passed', method='independent regex, edge predicate, origin and pair reconstruction',
                summary=expected, elapsed_seconds=time.monotonic() - started, rss_peak_bytes=peak,
                run_manifest_sha256=digest(run / 'manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.config, args.run)
    with args.output.open('x', encoding='utf8') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
