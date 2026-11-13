"""Separate B6em arithmetic checker; saved certificates only, no producer imports."""
import argparse, datetime, hashlib, json, time
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def check(cfg, run):
    def load(key):
        return json.loads((ROOT / cfg[key]).read_text(encoding='utf8'))
    def saved(name):
        return json.loads((run / name).read_text(encoding='utf8'))
    for entry in cfg['inputs']:
        p = ROOT / entry['path']
        assert p.stat().st_size == entry['bytes'] and digest(p) == entry['sha256']
    manifest = saved('manifest.json')
    assert manifest['status'] == 'completed'
    for name, entry in manifest['artifacts'].items():
        assert digest(run / name) == entry['sha256']
        assert (run / name).stat().st_size == entry['bytes']
    family, catalogue = load('family'), load('catalogue')
    words = family['words']
    assert len(words) == 2 and words[0] != words[1]
    for word in words:
        assert len(word) == 87 and word[0] == '(' and word[-1] == ')'
        assert set(word[1:-1]) == {'0', '1'} and word.count('1') == 35
    physical = {p['id']: p for p in catalogue['physical']}
    sites = []
    for origin_id, origin in enumerate(family['closed_origins']):
        for site in origin['sites']:
            actual, alternate = words[origin['observed']], words[1-origin['observed']]
            p = physical[site['catalogue_id']]
            assert [p['start_char'], p['stop_char']] == [site['start'], site['stop']]
            assert p['actual'] == actual
            sites.append(dict(id=p['id'], origin=origin_id, copy=site['copy'],
                start=site['start'], stop=site['stop'], actual=actual, replacement=alternate,
                changed_offsets=[j for j in range(87) if actual[j] != alternate[j]]))
    sites.sort(key=lambda s: s['start'])
    assert {s['id'] for s in sites} == {'core-013','core-014','core-017','core-018'}
    assert all(a['stop'] <= b['start'] for a,b in zip(sites,sites[1:]))
    selection = saved('selection_before_derivation.json')
    assert selection['sites'] == sites and selection['contexts'] == ['direct','frame_0']
    observations = {o['depth']:o for o in load('bridge')['observations']}
    state = int(observations[23]['terminal_bits'] == observations[23]['terminal_ones'])
    assert selection['state'] == state == 0
    first = observations[24]['pass_curve'][0]
    assert first['had_changes'] and first['output_chars'] > 1
    bindings = load('bindings'); n = bindings['23']['summary']['chars']
    rows = [json.loads(x) for x in (ROOT/cfg['responses']).read_text().splitlines()]
    expected = []; counts = []
    for context, offset in [('direct',0),('frame_0',1)]:
        prefixes = []
        for site in sites:
            old = [r for r in rows if (r['physical_id'],r['context'],r['comparison']) == (site['id'],context,'ideal')]
            assert len(old) == 1 and old[0]['verification']['status'] == 'verified'
            c = old[0]['certificate']['coverage']; a,z = site['start']+offset,site['stop']+offset
            assert c['core_chars'] == [a,z] and c['geometry'] == [30000000000,500000000,10000]
            assert c['input_chars'] == n+4*offset and c['origin'] == 0 and c['leaf_and'] == 0
            blocks = c['blocks']; prefixes.append(blocks); images = []; cursor = 0
            outer,inner,overlap = c['geometry']; step = inner-overlap
            for bi,block in enumerate(blocks):
                assert block['start'] == cursor
                read_end = min(cursor+outer,c['input_chars']); full = read_end-cursor == outer
                assert block['read_stop'] == read_end and block['full_read'] == full
                last = block['last_local_zero']
                assert (isinstance(last,int) and 0 <= last <= outer) if full else last is None
                length = (last or read_end-cursor) if full else read_end-cursor
                assert length > 0 and block['process_stop'] == cursor+length
                # Closed form, independent of the producer's advancing loop.
                final_j = max(0, (length-inner+step-1)//step)
                for j in range(final_j+1):
                    lo,hi = cursor+j*step,min(cursor+j*step+inner,cursor+length)
                    if lo < z-1 and a+1 < hi:
                        images.append(dict(block=bi,ordinal=j,start=lo,stop=hi,
                            contains_leaf=lo<=a and z<=hi,margin=min(a-lo,hi-z)))
                cursor += length
            assert cursor >= z and images and all(i['contains_leaf'] for i in images)
            expected.append(dict(id=site['id'],context=context,core=[a,z],blocks=blocks,images=images,
                changed_positions=[a+j for j in site['changed_offsets']],equal_leaf_and=0,
                pruned_chunk_equal=True,trimmed_chunk_equal=True))
            counts.extend(i['margin'] for i in images)
        for left in prefixes:
            for right in prefixes:
                k = min(len(left),len(right)); assert left[:k] == right[:k]
    assert saved('cut_certificates.json') == expected
    copies = load('copies')['24']
    assert copies['status'] == 'certified' and copies['predecessor_chars'] == n
    assert copies['predecessor_sha256'] == bindings['23']['sha256']
    assert copies['source_sha256'] == bindings['24']['sha256']
    assert [(x['start'],x['stop']) for x in copies['copies']] == [(0,n),(n+2,2*n+2)]
    windows = load('windows'); descendants = []
    for copy_id,shift in [(1,0),(2,n+2)]:
        for site in sites:
            w = next(w for w in windows if (w['depth'],w['copy'],w['origin']) == (23,site['copy'],site['origin']))
            assert w['start'] == site['start']-85 and w['stop'] == site['stop']+85
            assert 0 <= w['start'] < w['stop'] <= n and w['text'][85:172] == site['actual']
            descendants.append(dict(b24_copy=copy_id,b23_site=site['id'],frontier_origin=site['origin'],
                leaf=[site['start']+shift,site['stop']+shift],neighborhood=[w['start']+shift,w['stop']+shift],
                transport='unchanged direct copy; constructor deduction'))
    transported = []
    for score in load('scores'):
        mismatch = comparisons = 0
        for i,word_id in enumerate(score['assignment']):
            w = next(w for w in windows if w['depth'] == 22 and w['origin'] == i)
            bits = words[word_id][1:-1]
            for flank in (w['text'][:85],w['text'][172:]):
                assert len(flank) == 85
                for b,f in zip(bits,flank):
                    if f in '01':
                        comparisons += 1; mismatch += int(b)^int(f)
        matches = comparisons-mismatch
        assert [matches,comparisons] == score['fraction'] == [score['matches'],score['edges']]
        transported.append(dict(assignment=score['assignment'],fraction=score['fraction'],
            physical_matches=4*matches,physical_edges=4*comparisons))
    result = saved('descendants.json')
    assert result['sites'] == descendants and result['scores'] == transported
    assert result['original_edge_score_after_H'] is None
    summary = saved('summary.json'); changed = sum(len(s['changed_offsets']) for s in sites)
    checks = dict(sites=4,contexts=2,coverage_certificates=8,leaf_chunk_images=len(counts),minimum_margin=min(counts),
        B23_changed_bits=changed,B24_inherited_changed_bits=2*changed,B24_inherited_leaves=8,
        direct_H_output_equal=True,first_historical_frame_H_output_equal=True,transformed_suffix_equal=True,
        H_original_edge_score=None,new_H_P_passes=0,new_payload_queries=0,
        local_state_intervention=True,ancestral_B22_counterfactual=False)
    for key,value in checks.items(): assert summary[key] == value, key
    return dict(status='verified-internally',method='separate closed-form cut enumeration and XOR score reconstruction',
        checked=checks,transported_scores=transported,source_payload_reads=0,
        source_integrity='saved bound certificates reused; no new historical-source validation')


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();started=time.monotonic();cfg=json.loads(args.validation.read_text())
    deadline=datetime.datetime.fromisoformat(cfg['checkpoint'])
    assert datetime.datetime.now(datetime.timezone.utc)<deadline
    answer=check(cfg,args.run)
    assert datetime.datetime.now(datetime.timezone.utc)<deadline
    answer.update(elapsed_seconds=time.monotonic()-started,rss_bytes=psutil.Process().memory_info().rss,
        verifier_sha256=digest(Path(__file__)),validation_sha256=digest(args.validation))
    assert answer['rss_bytes']<4<<30
    with args.output.open('x',encoding='utf8') as f:json.dump(answer,f,indent=2);f.write('\n')
    print('B6em separate checker: PASS | 8 cut certificates, 8 descendants, 2 scores | no source query')


if __name__=='__main__':main()
