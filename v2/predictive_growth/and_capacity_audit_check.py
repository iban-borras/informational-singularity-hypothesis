"""B6ev independent saved-certificate checks; never imports the producer."""
import itertools
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path
import time
import psutil


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def fixtures():
    """Exhaust all short binary words, with a distinct literal regex oracle."""
    checks = 0
    for n in range(1, 9):
        for bits in itertools.product('01', repeat=n):
            word = ''.join(bits)
            for r in range(1, n + 1):
                partial = '(' + word[:r]
                # The prefix can include a separately reducible complete leaf.
                text = '(01)' + partial
                pruned = re.sub(r'\(([01]+)\)', lambda m: str(int('0' not in m[1])), text)
                _need(pruned == '0' + partial, 'Truncated leaf must remain literal')
                lower = max(0, r - word.count('1'))
                _need(word[:r].count('0') >= lower, 'Composition lower bound')
                if lower:
                    completed = partial + '111)'
                    _need(re.sub(r'\(([01]+)\)', lambda m: str(int('0' not in m[1])), completed) == '0', 'Optimistic remainder cannot activate AND')
                checks += 1
    return dict(status='passed', exhaustive_word_prefix_checks=checks,
                method='literal regex, every binary word of lengths 1 through 8')


def reconstruct(workspace):
    """Reconstruct the certificate from saved JSON, not the four changed offsets."""
    base = Path(workspace) / 'hsi_agents_project/results/hsi_v2'
    def read(path):
        return json.loads((base / path).read_text(encoding='utf-8-sig'))
    prior = 'historical_frame_responses/B23_actual_frame_20261110/'
    second = 'second_pass_response/B23_case2_second_H_20261111/'
    case = read(prior + 'case02.json')
    ctl = case['control']
    frame = read(prior + 'frame_binding.json')
    chunks = read(prior + 'schedule.json')['chunks']
    segs = read(second + 'prefix_certificate.json')['segments']
    response = read(second + 'response.json')
    physical = read('cut_control_support/B23_fixed_bank_20261110/support.json')['physical']
    oi = ctl['origin_indices'].index(4)
    word = ctl['words'][oi]
    sites = [s for s in ctl['sites'] if s['origin'] == oi and s['copy'] == 1]
    _need(len(sites) == 1 and sites[0]['word'] == word, 'Unique bound original site')
    site = sites[0]
    _need([site['start'], site['stop']] == ctl['origins'][oi], 'Original site identity')
    _need(frame['frame'] == '(W0)1' and frame['site_shift'] == 1 and frame['state'] == 0, 'Fixed frame/state')
    _need(re.fullmatch(r'\([01]+\)', word) is not None, 'Primitive source leaf')
    _need(site['stop'] - site['start'] == len(word), 'Source length')
    c = next(c for c in chunks if c['id'] == 0)
    s = next(s for s in segs if s['chunk'] == 0)
    opening = site['start'] + frame['site_shift']
    closing = site['stop'] + frame['site_shift'] - 1
    _need(c['start'] <= opening < c['stop'] <= closing, 'Partial leaf reaches chunk end')
    _need(c['ordinal'] == 0 and s['drop'] == 0 and s['output'][0] == 0, 'First chunk no trim')
    _need(s['output'][1] == s['pruned_chars'], 'Output length')
    suffix_chars = c['stop'] - opening
    r = suffix_chars - 1
    image_start = s['output'][1] - suffix_chars
    target = response['ledger'][0]
    _need(len(response['ledger']) == 1 and target['kind'] == 'and', 'One target primitive AND')
    _need(target['input'][0] == image_start and s['output'][1] < target['input'][1], 'Full-span target binding')
    support = target['input'][1] - target['input'][0] - 2
    _need(0 < r <= support and r < len(word) - 2, 'Distinct literal source prefix')
    _need(word[:suffix_chars] == '(' + word[1:1+r], 'Literal unmatched suffix')
    # Build each image independently by its distance from the output seam.
    mapped = [(k, s['output'][1] - (suffix_chars-k)) for k in range(1, r+1)]
    _need([p for _, p in mapped] == list(range(target['input'][0]+1, s['output'][1])), 'Complete contiguous bit map')
    legacy = [row for row in case['ledger'] if row['origin'] == oi and row['copy'] == 1 and row['chunk'] == 0]
    for row in legacy:
        _need(row['mode'] == 'retained-copy' and row['drop'] == 0 and row['pruned_chars'] == s['pruned_chars'], 'Legacy map type')
        _need(row['input_position'] == opening+row['local_offset'] and row['retained_offset'] == dict(mapped)[row['local_offset']], 'Legacy offset independently agrees')
    donor_rows = [row for row in physical if re.fullmatch(r'\([01]{' + str(len(word)-2) + r'}\)', row['word'])]
    _need(all(row['stop']-row['start'] == len(row['word']) for row in physical), 'All saved donor lengths')
    texts = sorted({row['word'] for row in donor_rows})
    _need(word in texts and bool(texts), 'Original in permissive donor catalogue')
    ones = word.count('1')
    return dict(
        geometry=dict(source_opening=opening, source_closing=closing, chunk_end=c['stop'],
                      output_seam=s['output'][1], output_opening=image_start,
                      source_prefix_bits=r, target_bits=support, other_bits=support-r,
                      target_leaf=target['input'], output_position=target['output_position'],
                      source_prefix=word[1:r+1], original_other_zeros=target['zeros_original']-word[1:r+1].count('0'),
                      legacy_checks=len(legacy)),
        capacity=dict(source_bits=len(word)-2, source_ones=ones,
                      forced_zero_lower_bound=max(0,r-ones), target_and_zero=r>ones),
        donor_screen=dict(physical_records=len(physical), exact_mask_records=len(donor_rows),
                          unique_texts=len(texts), max_ones=max(w.count('1') for w in texts),
                          min_prefix_zeros=min(w[1:r+1].count('0') for w in texts),
                          all_prefix_and_zero=all('0' in w[1:r+1] for w in texts),
                          selected=[dict(index=i,start=row['start'],stop=row['stop'],word=row['word']) for i,row in enumerate(physical) if row in donor_rows],
                          texts=[dict(word=w, ones=w.count('1'), prefix_zeros=w[1:r+1].count('0'),
                                      physical_multiplicity=sum(row['word']==w for row in donor_rows)) for w in texts]))


def compare(actual, expected):
    g, c, d = expected['geometry'], expected['capacity'], expected['donor_screen']
    ag, ac, ad = actual['geometry'], actual['capacity'], actual['donor_screen']
    _need(actual['status']=='certified', 'Completed certificate')
    wanted = dict(origin=4, source_frame_span=[g['source_opening'],g['source_closing']+1],
                  source_copied_span=[g['source_opening'],g['chunk_end']], source_bit_offsets=[1,g['source_prefix_bits']+1],
                  output_copied_span=[g['output_opening'],g['output_seam']], target_leaf=g['target_leaf'],
                  target_bits=g['target_bits'], copied_distinct_bits=g['source_prefix_bits'], other_target_bits=g['other_bits'],
                  source_prefix=g['source_prefix'], source_prefix_zeros=g['source_prefix'].count('0'),
                  original_other_zeros=g['original_other_zeros'], legacy_map_checks=g['legacy_checks'])
    _need(all(ag[k]==v for k,v in wanted.items()), 'Independent complete geometry comparison')
    n,w,r=c['source_bits'],c['source_ones'],g['source_prefix_bits']
    wanted = dict(source_bits=n,source_ones=w,required_distinct_bits=r,min_required_zeros=c['forced_zero_lower_bound'],
                  max_required_zeros=min(r,n-w),other_bits_granted_one=g['other_bits'],optimistic_target_AND=int(not c['target_and_zero']),
                  individually_fixed_zero_required=False)
    _need(all(ac[k]==v for k,v in wanted.items()), 'Independent capacity comparison')
    best=ac['synthetic_best_word']
    _need(set(best)<=set('01') and len(best)==n and best.count('1')==w and best[:r].count('0')==c['forced_zero_lower_bound'], 'Sharp witness')
    wanted = dict(physical_bank_size=d['physical_records'],compatible_physical_records=d['exact_mask_records'],distinct_texts=d['unique_texts'],
                  selected=d['selected'],max_full_ones=d['max_ones'],min_required_prefix_zeros=d['min_prefix_zeros'],
                  capacity_zero_lower_bound=max(0,r-d['max_ones']),any_text_all_required_ones=not d['all_prefix_and_zero'],
                  copy_eligibility_filter=False,ones_filter=False,full_source_census=False)
    _need(all(ad[k]==v for k,v in wanted.items()), 'Independent unfiltered donor selection')
    texts=[dict(word=t['word'],physical_multiplicity=t['physical_multiplicity'],total_ones=t['ones'],required_prefix_zeros=t['prefix_zeros']) for t in d['texts']]
    _need(ad['texts']==texts, 'All donor texts and multiplicities')
    _need(ad['target_activation']==('excluded-in-saved-donor-envelope' if d['min_prefix_zeros']>0 else 'individual-text-eligible-joint-feasibility-unresolved'), 'Donor conclusion')
    _need(actual['scope']==dict(target_AND_only=True,whole_H2_equality_claim=False,new_source_reads=0,new_H_passes=0,
                               global_historical_existence='unresolved outside declared envelopes',probability_measure=None), 'Restricted conclusion')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--validation',required=True)
    parser.add_argument('--run',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root,run=Path(args.root),Path(args.run)
    start=time.monotonic()
    def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()
    config=read(args.validation); manifest=read(run/'manifest.json')
    _need(config['status']=='approved' and manifest['status']=='completed','Approved completed run')
    _need(datetime.now().astimezone()<datetime.fromisoformat(config['main_cutoff']),'Main cutoff')
    _need(manifest['validation_sha256']==digest(args.validation) and manifest['inputs']==config['inputs'],'Frozen input binding')
    entries=[(root/e['path'],e) for e in config['inputs']]+[(run/name,e) for name,e in manifest['artifacts'].items()]
    for path,entry in entries:
        _need(path.suffix.lower()!='.bin','No source payload')
        _need(path.stat().st_size==entry['bytes'] and digest(path)==entry['sha256'].upper(),'Artifact identity')
    # Check previous saved artifacts against both old run manifests and package receipts.
    _need([s['run'] for s in config['sources']]==[
        'hsi_agents_project/results/hsi_v2/historical_frame_responses/B23_actual_frame_20261110',
        'hsi_agents_project/results/hsi_v2/second_pass_response/B23_case2_second_H_20261111',
        'hsi_agents_project/results/hsi_v2/cut_control_support/B23_fixed_bank_20261110'], 'Expected saved sources')
    for source in config['sources']:
        directory=Path(source['run']); old=read(root/directory/'manifest.json')
        packaged={e['path']:e for e in read(root/source['package'])['entries']}
        _need(old['status']=='completed','Prior completed run')
        for name in ['manifest.json',*source['files']]:
            rel=(directory/name).as_posix(); sha=digest(root/rel)
            _need(sha==packaged[rel]['sha256'].upper(),'Prior package binding')
            if name!='manifest.json': _need(sha==old['artifacts'][name]['sha256'].upper(),'Prior manifest binding')
        rec=read(root/source['receipt'])
        _need(digest(root/source['receipt'])==packaged[source['receipt']]['sha256'].upper(),'Prior receipt identity')
        _need(rec['status']=='passed' and rec['run_manifest_sha256']==digest(root/directory/'manifest.json'),'Prior validation receipt')
    expected=reconstruct(root); compare(read(run/'certificate.json'),expected)
    cap,donor=expected['capacity'],expected['donor_screen']
    _need(read(run/'summary.json')==dict(status='completed',required_distinct_bits=expected['geometry']['source_prefix_bits'],
        fixed_weight_min_zeros=cap['forced_zero_lower_bound'],compatible_saved_records=donor['exact_mask_records'],distinct_saved_texts=donor['unique_texts'],
        saved_max_ones=donor['max_ones'],saved_min_prefix_zeros=donor['min_prefix_zeros'],
        saved_target_activation='excluded-in-saved-donor-envelope' if donor['min_prefix_zeros']>0 else 'individual-text-eligible-joint-feasibility-unresolved',
        target_AND_only=True,whole_H2_equality_claim=False,new_source_reads=0,new_H_passes=0), 'Summary agreement')
    tests=fixtures()
    peak=psutil.Process().memory_info().peak_wset
    _need(peak<4<<30 and sum(p.stat().st_size for p in run.parent.rglob('*') if p.is_file())<127<<20,'Resource bounds')
    _need(datetime.now().astimezone()<datetime.fromisoformat(config['main_cutoff']),'Completed before cutoff')
    result=dict(status='passed',reconstructed=expected,fixtures=tests,checked_identities=len(entries),
                run_manifest_sha256=digest(run/'manifest.json'),elapsed_seconds=time.monotonic()-start,rss_peak_bytes=peak,
                checked_at=datetime.now().astimezone().isoformat(),independence='No producer imports; saved JSON, complete literal suffix, distinct positions and direct donor scan')
    output=Path(args.output); _need(not output.exists(),'Immutable checker receipt')
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('B6ev independent check passed: full span, capacity and complete saved donor envelope.')


if __name__=='__main__':
    main()
