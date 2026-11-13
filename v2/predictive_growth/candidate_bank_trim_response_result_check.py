"""Independent B6ep chunk-first reconstruction; imports no B6ep producer."""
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
    assert path.stat().st_size <= 16 << 20
    return json.loads(path.read_text(encoding='utf8'))


def check_controls(controls, support):
    """Transport every frozen origin through both certified direct copies."""
    pairs, origins = support['candidate_pairs'], support['origins']
    assert len(pairs) == len(controls) == 12
    assert len({tuple(p) for p in pairs}) == 12
    physical = {(p['start'], p['stop']): p for p in support['physical']}
    for control, pair in zip(controls, pairs):
        chosen = [origins[i] for i in pair]
        assert control['origin_indices'] == pair
        assert control['origins'] == [p['origin'] for p in chosen]
        assert control['words'] == [p['word'] for p in chosen]
        assert any(p['target'] for p in chosen)
        assert pair[0] < pair[1]
        words = control['words']
        assert Counter(words[0]) == Counter(words[1]) and words[0] != words[1]
        assert control['assignments'] == [[0, 1], [1, 0]]
        for assignment in control['assignments']:
            assert Counter(words[i] for i in assignment) == Counter(words)
        sites = control['sites']
        assert [(s['origin'], s['copy']) for s in sites] == [(0, 1), (0, 2), (1, 1), (1, 2)]
        for site in sites:
            p = chosen[site['origin']]
            shift = (site['copy']-1) * 90362617150
            key = p['origin'][0]+shift, p['origin'][1]+shift
            assert (site['start'], site['stop']) == key and site['word'] == p['word']
            if key in physical:
                assert physical[key]['word'] == p['word']
        by_position = sorted(sites, key=lambda s: s['start'])
        assert all(a['stop'] <= b['start'] for a, b in zip(by_position, by_position[1:]))
        assert control['differences'] == [i for i, (a, b) in enumerate(zip(*words)) if a != b]


def reconstruct(case, selection, windows, packs):
    words = case['words']
    assert len(words) == 2 and all(re.fullmatch(r'\([01]+\)', w) for w in words)
    assert words[0] != words[1] and Counter(words[0]) == Counter(words[1])
    differences = [i for i, (a, b) in enumerate(zip(*words)) if a != b]
    assert differences == case['differences']
    leaf_and = int('0' not in words[0])
    assert leaf_and == int('0' not in words[1])
    assert case['assignments'] == [[0, 1], [1, 0]]
    sites = case['sites']
    assert len(sites) == 4
    assert {(s['origin'], s['copy']) for s in sites} == {(0, 1), (0, 2), (1, 1), (1, 2)}
    assert case['origins'][0][1] <= case['origins'][1][0]
    points = {}
    for index, site in enumerate(sites):
        lo, hi = case['origins'][site['origin']]
        assert 0 <= lo < hi <= 90362617148 and hi-lo == len(words[site['origin']])
        shift = 0 if site['copy'] == 1 else 90362617150
        assert (site['start'], site['stop']) == (lo+shift, hi+shift)
        assert site['word'] == words[site['origin']]
        for offset in differences:
            point = site['start'] + offset
            assert point not in points
            points[point] = index, offset
    chunks = selection['chunks']
    assert selection['geometry'] == [30000000000, 500000000, 10000]
    assert len(chunks) == 514 and len({c['id'] for c in chunks}) == 514
    maps = {p['chunk']['id']: p for p in packs}
    assert len(maps) == len(packs)
    window_by_id = {w['id']: w for w in windows}
    expected, covered, outputs = {}, set(), set()
    for chunk in chunks:
        for position, (site_index, local_offset) in sorted(points.items()):
            if not chunk['start'] <= position < chunk['stop']:
                continue
            covered.add(position)
            site = sites[site_index]
            key = chunk['id'], position
            assert key not in expected
            common = dict(site=site_index, local_offset=local_offset,
                          post_prune_offset=None, drop=None, retained_offset=None)
            if chunk['start'] <= site['start'] and site['stop'] <= chunk['stop']:
                expected[key] = dict(common, mode='collapsed-same-and', reason=None)
                continue
            if chunk['id'] not in maps:
                expected[key] = dict(common, mode='unresolved-map', reason='chunk-not-mapped')
                continue
            pack = maps[chunk['id']]
            assert pack['chunk'] == chunk
            trim = 10000 if chunk['ordinal'] != 0 and pack['pruned_chars'] > 10000 else 0
            assert pack['drop'] == trim
            matches = [r for r in pack['groups'] if r['input_chars'][0] <= position < r['input_chars'][1]]
            if not matches:
                expected[key] = dict(common, mode='unresolved-map', reason='position-not-mapped')
                continue
            values = []
            for row in matches:
                assert row['chunk'] == chunk['id'] and row['kind'] == 'partial-leaf-copy'
                assert row['support'] is None and row['drop'] == trim
                window = window_by_id[row['window']]
                lo, hi = row['input_chars']
                assert max(window['start'], chunk['start']) <= lo <= position < hi <= min(window['stop'], chunk['stop'])
                assert window['text'][position-window['start']] == site['word'][local_offset]
                receipts = [r for r in pack['verification'] if r['window'] == row['window']]
                assert len(receipts) == 1 and receipts[0]['status'] == 'verified'
                assert receipts[0]['groups'] == sum(r['window'] == row['window'] for r in pack['groups'])
                first, end = row['pre_offset'], row['pre_offset'] + hi-lo
                assert 0 <= first < end <= pack['pruned_chars']
                retained_start = lo + min(hi-lo, max(0, trim-first))
                assert row['kept_from'] == retained_start and row['retained'] == (retained_start < hi)
                post = first+position-lo
                keep = position >= retained_start
                assert keep == (post >= trim)
                values.append((post, trim, post-trim if keep else None))
            assert len(set(values)) == 1, 'Conflicting partial-image maps'
            post, trim, target = values[0]
            if target is not None:
                out_key = chunk['id'], target
                assert out_key not in outputs, 'Retained output collision'
                outputs.add(out_key)
            expected[key] = dict(site=site_index, local_offset=local_offset,
                mode='retained-copy' if target is not None else 'trimmed-copy', reason=None,
                post_prune_offset=post, drop=trim, retained_offset=target)
    assert covered == set(points) and len(points) == 4*len(differences)
    return expected, outputs


def check(config, run):
    started = time.monotonic()
    cfg, manifest = read(config), read(run/'manifest.json')
    deadline = datetime.datetime.fromisoformat(cfg['checkpoint'])
    process = psutil.Process(); peak = 0
    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        assert peak <= 4 << 30 and datetime.datetime.now(datetime.timezone.utc) < deadline
    guard()
    assert cfg['status'] == 'approved' and manifest['status'] == 'completed'
    assert manifest['validation_sha256'] == digest(config)
    for row in cfg['inputs']:
        path = ROOT/row['path']
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256']
    for name, row in manifest['artifacts'].items():
        path = run/name
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256']
    data = lambda key: read(ROOT/cfg[key])
    parent = {e['path']: e['sha256'] for e in data('parent_package')['entries']}
    support_package = {e['path']: e['sha256'] for e in data('support_package')['entries']}
    assert parent[cfg['support_package']] == digest(ROOT/cfg['support_package'])
    for key in ('support', 'en_manifest', 'en_verification', 'bindings', 'copies', 'bridge', 'bridge_manifest', 'selection', 'windows', 'ae_manifest', 'dispatch'):
        assert support_package[cfg[key]] == digest(ROOT/cfg[key])
    for key in ('eo_ledger', 'eo_summary', 'eo_manifest', 'eo_verification'):
        assert parent[cfg[key]] == digest(ROOT/cfg[key])
    en, ev = data('en_manifest'), data('en_verification')
    assert en['status'] == 'completed' and ev['status'] == 'passed'
    assert ev['run_manifest_sha256'] == digest(ROOT/cfg['en_manifest'])
    assert en['artifacts']['support.json']['sha256'] == digest(ROOT/cfg['support'])
    eo, eov = data('eo_manifest'), data('eo_verification')
    assert eo['status'] == 'completed' and eov['status'] == 'passed'
    assert eov['run_manifest_sha256'] == digest(ROOT/cfg['eo_manifest'])
    for key, name in (('eo_ledger', 'image_ledger.json'), ('eo_summary', 'summary.json')):
        assert eo['artifacts'][name]['sha256'] == digest(ROOT/cfg[key])
    bindings, copies = data('bindings'), data('copies')['23']
    bridge, bm = data('bridge'), data('bridge_manifest')
    n = bindings['22']['summary']['chars']
    assert n == 90362617148 and bm['status'] == 'completed'
    assert bm['artifacts']['baseline_result.json'] == digest(ROOT/cfg['bridge'])
    assert bm['artifacts']['baseline_B23.bin'] == bindings['23']['sha256']
    assert any(r['depth'] == 23 and r['method'] == 'separate-exact-word-equality' for r in bridge['verification'])
    assert copies['status'] == 'certified' and copies['predecessor_chars'] == n
    assert copies['predecessor_sha256'] == bindings['22']['sha256']
    assert copies['source_sha256'] == bindings['23']['sha256']
    assert [(p['start'], p['stop']) for p in copies['copies']] == [(0,n), (n+2,2*n+2)]
    ae = data('ae_manifest')
    assert digest(ROOT/cfg['ae_manifest']) == '8C08A7C39E930E77FB1F4B6A17498FEA10744EE46A8E4E48FEBF2E89C00E9A65'
    assert ae['status'] == 'completed'
    source = ae['inputs']['hsi_agents_project/results/hsi_v2/grammar_modules/B23_census_20261019/inputs/B23.bin']['sha256']
    assert [v['sha256'] for p,v in bm['inputs'].items() if p.replace('\\','/').endswith('/sources/B23.bin')] == [source]
    for key, name in (('maps','chunk_maps.jsonl'), ('selection','selection.json'), ('windows','windows.json'), ('dispatch','dispatch_verification.json')):
        assert ae['artifacts'][name] == digest(ROOT/cfg[key])
    assert data('dispatch') == dict(status='verified', outer_blocks=12, inner_chunks=514)
    packs = [json.loads(line) for line in (ROOT/cfg['maps']).read_text(encoding='utf8').splitlines()]
    assert len(packs) == 54
    support, selection, windows = data('support'), data('selection'), data('windows')
    snapshot = read(run/'controls_before_responses.json'); controls = snapshot['controls']
    assert snapshot['case_order'] == support['candidate_pairs']
    assert snapshot['responses_used_for_selection'] is False
    check_controls(controls, support)
    results = []
    chunks = {c['id']: c for c in selection['chunks']}
    for index, control in enumerate(controls):
        guard()
        case = read(run/f'case{index:02d}.json')
        assert case['case'] == index and case['control'] == control
        expected, outputs = reconstruct(control, selection, windows, packs)
        ledger = case['ledger']; actual = {(r['chunk']['id'],r['input_position']):r for r in ledger}
        assert len(actual) == len(ledger) and actual.keys() == expected.keys()
        for key, computed in expected.items():
            row = actual[key]
            for field, value in computed.items():
                if field != 'reason':
                    assert row[field] == value, (index,key,field)
            site = control['sites'][computed['site']]
            assert row['chunk'] == chunks[key[0]]
            assert (row['origin'],row['copy']) == (site['origin'],site['copy'])
            assert row['original'] == control['words'][site['origin']][computed['local_offset']]
            assert row['replacement'] == control['words'][1-site['origin']][computed['local_offset']]
            assert row['original'] != row['replacement']
            if computed['mode'] == 'collapsed-same-and':
                assert row['leaf_and'] == int('0' not in site['word']) and row['evidence'] is None
                assert 'missing_reason' not in row
            elif computed['mode'] == 'unresolved-map':
                assert row['leaf_and'] is None and row['evidence'] is None
                assert row['missing_reason'] == computed['reason']
            else:
                assert row['leaf_and'] is None and 'missing_reason' not in row
                pack = next(p for p in packs if p['chunk']['id'] == key[0])
                evidence = [dict(window=g['window'],group=g,pruned_chars=pack['pruned_chars']) for g in pack['groups'] if g['input_chars'][0] <= key[1] < g['input_chars'][1]]
                assert row['evidence'] == evidence
        counts = dict(Counter(v['mode'] for v in expected.values()))
        unknown = counts.get('unresolved-map',0)
        result = dict(status='unresolved' if unknown else 'response-certified' if outputs else 'erasure-certified',
            changed_input_bits=4*len(control['differences']), image_count=len(expected), image_counts=counts,
            unresolved_images=unknown,known_retained_images=len(outputs),
            output_hamming_distance=None if unknown else len(outputs),
            whole_H_output_equal=None if unknown else not outputs,
            retained_output_keys=case['result']['retained_output_keys'])
        assert sorted(result['retained_output_keys']) == sorted([list(k) for k in outputs])
        assert len(result['retained_output_keys']) == len(outputs)
        assert case['result'] == result
        if index == 0:
            assert ledger == data('eo_ledger')
            old = data('eo_summary')
            for key in ('changed_input_bits','image_count','image_counts','output_hamming_distance','whole_H_output_equal','retained_output_keys'):
                assert result[key] == old[key]
            assert result['changed_input_bits'] == 8 and result['image_count'] == 10
            assert result['output_hamming_distance'] == 0 and result['whole_H_output_equal'] is True
        results.append(dict(case=index,origin_indices=control['origin_indices'],**result))
    expected_summary = dict(status='completed',cases=12,case_order=support['candidate_pairs'],
        case_status_counts=dict(Counter(r['status'] for r in results)),results=results,
        first_case_full_ledger_reproduced=True,separate_interventions=True,independent_samples=False,
        H_context='W',next_frame_claim=False,new_source_queries=0,new_H_P_passes=0,candidate_replacements=0)
    assert read(run/'summary.json') == expected_summary
    guard()
    assert sum(p.stat().st_size for p in run.parent.rglob('*') if p.is_file()) < 128 << 20
    return dict(status='passed',method='independent control transport and chunk-first changed-point product; retained-domain arithmetic',
        summary=expected_summary,run_manifest_sha256=digest(run/'manifest.json'),
        elapsed_seconds=time.monotonic()-started,rss_peak_bytes=peak)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    result = check(args.config,args.run)
    with args.output.open('x',encoding='utf8') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'summary'}))
