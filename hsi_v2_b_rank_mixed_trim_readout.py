"""B6ba: separate saved-word algebra and full record reconciliation; no H replay."""
import gc
import json
import time
import xml.etree.ElementTree as ET

import hsi_v2_b_rank_mixed_trim as p


def read(f):return json.loads(f.read_text(encoding='utf-8'))


def verify_words(b,run,contrast,insertions,mixed,ck):
    factual=(run/'factual_F3.bin').read_bytes()
    for name,rows in insertions.items():
        b.event('Independent saved-word equality / '+name,0)
        raw=(run/(name+'_F3.bin')).read_bytes()
        proof,arena,fr,cr=p.study.strict.verify_saved_insertions(factual,raw,rows,p.LIMITS['payload_bytes'],b.guard)
        ck(True,'Full factual plus three insertions equals '+name)
        for root,pair,label in ((fr,contrast['factual_pair'],'factual'),(cr,contrast['policies'][name]['pair'],name)):
            a,z=pair['start'],pair['stop'];whole=arena.sums[arena.sub(root,a,z)];middle=arena.sums[arena.sub(root,a+1,z-1)]
            ck(arena.sums[arena.sub(root,a,a+1)][3]==1 and arena.sums[arena.sub(root,z-1,z)][3]==-1,'Original endpoint symbols '+label)
            ck(pair['interval_summary']==dict(zip(('chars','bits','ones','delta','low','high'),whole[:6])), 'Independent interval summary '+label)
            ck((pair['interior_delta'],pair['interior_low'])==(middle[3],middle[4]) and
               pair['matched']==(middle[3]==0 and middle[4]>=0),'Independent matching '+label)
        b.save(name+'_word_verification.json',proof);del arena;gc.collect();b.guard()
    b.event('Independent policy difference / exactly one mixed bit',0)
    remove=read(run/'remove_mixed_H.json');pos=remove['chunks'][mixed['chunk']]['output'][0]
    row=dict(insertion_at_factual_output=pos,inserted_text=mixed['mixed_bit'],
             inserted_sha256=p.study.strict.digest(mixed['mixed_bit']))
    proof,arena,_,_=p.study.strict.verify_saved_insertions((run/'remove_mixed_F3.bin').read_bytes(),
        (run/'keep_mixed_F3.bin').read_bytes(),[row],p.LIMITS['payload_bytes'],b.guard)
    ck(True,'Complete keep word equals remove word plus exactly the mixed bit')
    b.save('one_bit_difference_verification.json',dict(proof,position=pos,bit=mixed['mixed_bit']))
    del arena;gc.collect();b.guard()


def main():
    run=p.BASE/'F2_keep_remove_mixed_20261101';out=p.BASE/'readout_20261101'
    out.mkdir(exist_ok=False);b=p.Budget(out);checks=[];status='stopped-invalid'
    def ck(ok,label):
        if not ok:raise AssertionError(label)
        checks.append(label);b.guard()
    print('B6ba saved-word verification | 2 policies + 1 bit difference | one worker\n'
          '900 s | 4 GiB | 8M nodes/store | 128 MiB output | no H/P replay or resume.',flush=True)
    try:
        m,s=read(run/'manifest.json'),read(run/'summary.json');c=read(run/'contrast.json')
        rows=read(run/'insertions.json');mixed=read(run/'mixed_certificate.json');factual=read(run/'factual_H.json')
        ck(m['status']==s['status']==c['status']=='completed','Completed producer')
        ck(m['code']==p.code(),'Frozen producer code')
        ck(p.sha(p.PACKAGE)==p.PACKAGE_SHA,'Prior delivery identity')
        for r in read(p.PACKAGE)['entries']:
            f=p.ROOT/r['path'];ck(f.stat().st_size==r['bytes'] and p.sha(f)==r['sha256'],'prior '+r['path'])
        for name,h in m['artifacts'].items():ck(p.sha(run/name)==h,'artifact '+name)
        for name,v in m['inputs'].items():
            f=p.Path(name);ck(f.stat().st_size==v['bytes'] and p.sha(f)==v['sha256'],'input '+name)
        suites=list(ET.parse(p.BASE/'tests_final_20261101.xml').getroot())
        ck(sum(int(x.get('tests',0)) for x in suites)==31 and
           all(int(x.get(k,0))==0 for x in suites for k in ('errors','failures','skipped')),'31 final tests')
        ck(factual==read(p.prior.OLD/'F2_F3_H.json'),'Entire factual H report unchanged')
        ck(read(run/'factual_word_binding.json')['method'] in ('byte-identical','separate-exact-word-equality'), 'Full factual word binding')
        target=read(p.prior.TARGETS);expectation=read(run/'conditional_expectation.json')
        ck(expectation['expected_interior_delta']==4 and not expectation['expected_matched'],'Frozen retrospective expectation')
        for name,insertions in rows.items():
            modified=read(run/(name+'_H.json'));policy=c['policies'][name];replacement={r['chunk']:r for r in insertions}
            ck([r['new_drop'] for r in insertions]==([4420,4372,4522] if name=='keep_mixed' else [4420,4372,4523]),'Fixed trim policy '+name)
            for r in insertions:
                text=r['inserted_text'];depth=low=high=0
                for ch in text:depth+=(ch=='(')-(ch==')');low=min(low,depth);high=max(high,depth)
                ck(r['inserted_sha256']==p.study.strict.digest(text) and r['inserted_summary']==dict(
                    chars=len(text),bits=text.count('0')+text.count('1'),ones=text.count('1'),delta=depth,low=low,high=high),
                    'Literal insertion summary '+name+' '+str(r['chunk']))
                ck(r['restored_source_summary']['delta']==depth and len(text)==r['old_drop']-r['new_drop'],'Source/insertion balance '+name+' '+str(r['chunk']))
            offset=0
            for old,new in zip(factual['chunks'],modified['chunks']):
                i=old['id'];change=replacement.get(i);drop=change['new_drop'] if change else old['drop']
                ck(all(old[k]==new[k] for k in ('id','input','nonfirst','pruned_chars','input_counts','pruned_counts','had_changes')),'Fixed pretrim '+name+' '+str(i))
                ck(new['drop']==drop and new['output']==[offset,offset+new['pruned_chars']-drop],'Declared trim/shift '+name+' '+str(i));offset=new['output'][1]
                delta=change['inserted_summary'] if change else dict(chars=0,bits=0,ones=0)
                ck(all(new['retained_counts'][k]==old['retained_counts'][k]+delta[k] and new['removed_counts'][k]==old['removed_counts'][k]-delta[k]
                       for k in p.study.lineage.profile.FIELDS),'Chunk balance '+name+' '+str(i))
            ck(modified['schedule']==factual['schedule'] and modified['input_counts']==factual['input_counts'] and
               len(modified['chunks'])==len(factual['chunks']),'Same full input/cut domain '+name)
            ck(modified['output_counts']=={k:sum(r['retained_counts'][k] for r in modified['chunks']) for k in p.study.lineage.profile.FIELDS},'Whole output accounting '+name)
            pair=policy['pair'];a,z=target['target_factual_F3']
            ck([pair['start'],pair['stop']]==[p.study.strict.shifted(a,dict(rows=insertions)),p.study.strict.shifted(z-1,dict(rows=insertions))+1],'Original endpoint coordinate shifts '+name)
            ck([v[0]['source'] for v in policy['endpoint_images']]==target['source_endpoints'] and
               all(len(v)==1 and v[0]['status']=='copied-retained' for v in policy['endpoint_images']),'Same unique source parentheses '+name)
            ck(policy['conditional_expectation_agrees']==(pair['interior_delta']==4 and not pair['matched']),'Expectation agreement as outcome '+name)
            if not pair['matched']:ck(pair['rank'] is None,'No group rank for unmatched interval '+name)
            ck(policy['accounting']['inserted_totals']=={k:sum(r['inserted_summary'][k] for r in insertions) for k in ('chars','bits','ones','delta')},'Joint insertion totals '+name)
        verify_words(b,run,c,rows,mixed,ck)
        a,z=[c['policies'][name]['pair'] for name in ('keep_mixed','remove_mixed')]
        ck((a['interior_delta'],a['interior_low'],a['matched'])==(z['interior_delta'],z['interior_low'],z['matched']),'Matching independent of mixed-bit policy')
        ck(c['additional_global_P_calls']<=64 and c['graph_nodes']<=8000000 and c['rope_nodes']<=8000000,'Node/pass ceilings')
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['workers']==1,'Producer time/RSS/workers')
        output_bytes=sum(f.stat().st_size for f in run.iterdir() if f.is_file());ck(output_bytes<=128<<20,'Producer output ceiling')
        b.save('analysis.json',dict(status='completed',contrast=c,mixed_certificate=mixed,
            producer_elapsed_seconds=s['elapsed_seconds'],producer_sampled_peak_rss_bytes=s['sampled_peak_rss_bytes'],
            producer_output_bytes=output_bytes,readout_elapsed_seconds=time.monotonic()-b.start,
            readout_sampled_peak_rss_bytes=b.peak,external_review=False))
        b.save('verification.json',dict(status='verified-saved-words-and-records',checks=len(checks),labels=checks,external_review=False))
        status='completed'
        print(f'Verified {len(checks)} checks and 3 complete-word equalities.\n'
              f'Keep/remove matching: {a["matched"]}/{z["matched"]}; interior balances: {a["interior_delta"]}/{z["interior_delta"]}.\n'
              f'Readout: {out}\nSTOP: no subsequent evolution.',flush=True)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));raise
    finally:
        b.save('manifest.json',dict(schema='b6ba-saved-readout-v1',status=status,
            checker_sha256=p.sha(p.Path(__file__)),run_manifest_sha256=p.sha(run/'manifest.json'),limits=p.LIMITS,
            artifacts={f.name:p.sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
