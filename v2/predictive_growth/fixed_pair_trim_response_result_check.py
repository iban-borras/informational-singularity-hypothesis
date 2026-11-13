"""Independent B6eo point-image reconstruction; no producer imports."""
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
    assert path.stat().st_size <= 16 << 20, 'Compact record ceiling'
    return json.loads(path.read_text(encoding='utf8'))


def reconstruct(selected, selection, windows, packs):
    """Enumerate chunks first, then changed points; derive copied images independently."""
    words = selected['words']
    assert len(words) == 2 and all(re.fullmatch(r'\([01]+\)', w) for w in words)
    assert len(words[0]) == len(words[1]) == 87
    assert Counter(words[0]) == Counter(words[1]) and words[0].count('1') == 35
    differences = [i for i in range(87) if words[0][i] != words[1][i]]
    assert differences == selected['changed_offsets'] == [65, 67]
    assert selected['origins'] == [[499989939, 499990026], [84248256771, 84248256858]]
    assert selected['assignments'] == [[0, 1], [1, 0]]
    assert selected['coherent_control_certified'] is True
    sites = selected['sites']
    assert len(sites) == 4 and {(s['origin'], s['copy']) for s in sites} == {(0, 1), (0, 2), (1, 1), (1, 2)}
    points = {}
    for index, site in enumerate(sites):
        base, stop = selected['origins'][site['origin']]
        shift = 0 if site['copy'] == 1 else 90362617150
        assert (site['start'], site['stop']) == (base + shift, stop + shift)
        assert site['word'] == words[site['origin']]
        for offset in differences:
            p = site['start'] + offset
            assert p not in points
            points[p] = (index, offset)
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
            if site['start'] >= chunk['start'] and site['stop'] <= chunk['stop']:
                expected[key] = dict(site=site_index, local_offset=local_offset,
                    mode='collapsed-same-and', post_prune_offset=None, drop=None, retained_offset=None)
                continue
            assert chunk['id'] in maps, 'Unresolved partial image: missing map pack'
            pack = maps[chunk['id']]
            assert pack['chunk'] == chunk
            trim = 10000 if chunk['ordinal'] != 0 and pack['pruned_chars'] > 10000 else 0
            assert pack['drop'] == trim
            matches = [r for r in pack['groups'] if r['input_chars'][0] <= position < r['input_chars'][1]]
            assert matches, 'Unresolved partial image: missing covering row'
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
                first, end = row['pre_offset'], row['pre_offset'] + hi - lo
                assert 0 <= first < end <= pack['pruned_chars']
                retained_start = lo + min(hi-lo, max(0, trim-first))
                assert row['kept_from'] == retained_start and row['retained'] == (retained_start < hi)
                post = first + position - lo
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
                mode='retained-copy' if target is not None else 'trimmed-copy',
                post_prune_offset=post, drop=trim, retained_offset=target)
    assert covered == set(points) and len(points) == 8
    return expected, outputs


def check(config, run):
    started = time.monotonic()
    cfg, manifest = read(config), read(run / 'manifest.json')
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
        path = ROOT / row['path']
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256']
    for name, row in manifest['artifacts'].items():
        path = run / name
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256']
    data = lambda key: read(ROOT / cfg[key])
    parent = {e['path']: e['sha256'] for e in data('parent_package')['entries']}
    for key in ('selected', 'en_manifest', 'en_verification', 'selection', 'windows', 'ae_manifest', 'dispatch'):
        assert parent[cfg[key]] == digest(ROOT / cfg[key])
    en, verification, ae = data('en_manifest'), data('en_verification'), data('ae_manifest')
    assert en['status'] == 'completed' and verification['status'] == 'passed'
    assert verification['run_manifest_sha256'] == digest(ROOT / cfg['en_manifest'])
    assert en['artifacts']['selected_control.json']['sha256'] == digest(ROOT / cfg['selected'])
    assert digest(ROOT / cfg['ae_manifest']) == '8C08A7C39E930E77FB1F4B6A17498FEA10744EE46A8E4E48FEBF2E89C00E9A65'
    assert ae['status'] == 'completed'
    for key, name in (('maps', 'chunk_maps.jsonl'), ('selection', 'selection.json'), ('windows', 'windows.json'), ('dispatch', 'dispatch_verification.json')):
        assert ae['artifacts'][name] == digest(ROOT / cfg[key])
    assert data('dispatch') == dict(status='verified', outer_blocks=12, inner_chunks=514)
    packs = [json.loads(line) for line in (ROOT / cfg['maps']).read_text(encoding='utf8').splitlines()]
    assert len(packs) == 54
    selected, selection, windows = data('selected'), data('selection'), data('windows')
    expected, outputs = reconstruct(selected, selection, windows, packs)
    ledger = read(run / 'image_ledger.json')
    actual = {(r['chunk']['id'], r['input_position']): r for r in ledger}
    assert len(actual) == len(ledger) and actual.keys() == expected.keys()
    chunks = {c['id']: c for c in selection['chunks']}
    for key, computed in expected.items():
        row = actual[key]
        assert all(row[k] == value for k, value in computed.items())
        site = selected['sites'][computed['site']]
        assert row['chunk'] == chunks[key[0]]
        assert (row['origin'], row['copy']) == (site['origin'], site['copy'])
        assert row['original'] == selected['words'][site['origin']][computed['local_offset']]
        assert row['replacement'] == selected['words'][1-site['origin']][computed['local_offset']]
        assert row['original'] != row['replacement']
        if computed['mode'] == 'collapsed-same-and':
            assert row['leaf_and'] == 0 and row['evidence'] is None
        else:
            assert row['leaf_and'] is None
            pack = next(p for p in packs if p['chunk']['id'] == key[0])
            evidence = [dict(window=g['window'], group=g, pruned_chars=pack['pruned_chars'])
                        for g in pack['groups'] if g['input_chars'][0] <= key[1] < g['input_chars'][1]]
            assert row['evidence'] == evidence
    site_rows = []
    for i, site in enumerate(selected['sites']):
        site_rows.append(dict(site=i, origin=site['origin'], copy=site['copy'], start=site['start'],
            counts=dict(Counter(v['mode'] for v in expected.values() if v['site'] == i))))
    assert read(run / 'per_site.json') == site_rows
    result = dict(status='certified-from-saved-maps', sites=4, changed_input_bits=8,
        input_difference_offsets=[65, 67], image_count=len(expected),
        image_counts=dict(Counter(v['mode'] for v in expected.values())),
        output_hamming_distance=len(outputs), whole_H_output_equal=not outputs,
        retained_output_keys=[list(k) for k in outputs], incomplete_images=0,
        coherent_four_site_swap=True, local_complement_fixed=True, H_context='W',
        next_frame_claim=False, new_source_queries=0, new_H_P_passes=0,
        original_flank_score_recomputed=False)
    summary = read(run / 'summary.json')
    assert sorted(summary['retained_output_keys']) == sorted(result['retained_output_keys'])
    result['retained_output_keys'] = summary['retained_output_keys']
    assert summary == result
    snapshot = read(run / 'selection_before_response.json')
    assert snapshot['sites'] == selected['sites'] and snapshot['differences'] == [65, 67]
    assert snapshot['chunks'] == 514 and snapshot['geometry'] == selection['geometry']
    assert snapshot['pair_replacement'] is False
    guard()
    assert sum(p.stat().st_size for p in run.parent.rglob('*') if p.is_file()) < 128 << 20
    return dict(status='passed', method='independent chunk-first point product and retained-input-domain trim arithmetic',
        summary=result, run_manifest_sha256=digest(run / 'manifest.json'),
        elapsed_seconds=time.monotonic()-started, rss_peak_bytes=peak)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = check(args.config, args.run)
    with args.output.open('x', encoding='utf8') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
