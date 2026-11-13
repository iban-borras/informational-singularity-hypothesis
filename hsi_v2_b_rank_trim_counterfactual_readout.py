"""B6az saved-word and record verification; no historical source decoding or H replay."""
import json
import xml.etree.ElementTree as ET

import hsi_v2_b_rank_trim_counterfactual as p


def main():
    run=p.BASE/'F2_three_trims_joint_20261101';out=p.BASE/'readout_20261101'
    out.mkdir(exist_ok=False);checks=[]
    def read(f):return json.loads(f.read_text(encoding='utf-8'))
    def ck(value,label):
        if not value:raise AssertionError(label)
        checks.append(label)
    def save(name,x):
        with (out/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')
    m,s=read(run/'manifest.json'),read(run/'summary.json');admitted=read(run/'admission.json')
    ck(m['status']==s['status'] and s['status'] in ('completed','stopped-ineligible'),'auditable producer outcome')
    ck(m['code']==p.code(),'frozen producer code unchanged')
    for name,h in m['artifacts'].items():ck(p.sha(run/name)==h,'artifact '+name)
    for name,v in m['inputs'].items():
        f=p.Path(name);ck(f.stat().st_size==v['bytes'] and p.sha(f)==v['sha256'],'input '+name)
    for row in read(p.PACKAGE)['entries']:
        f=p.ROOT/row['path'];ck(f.stat().st_size==row['bytes'] and p.sha(f)==row['sha256'],'prior '+row['path'])
    suites=list(ET.parse(p.BASE/'tests_final_20261101.xml').getroot())
    ck(sum(int(x.get('tests',0)) for x in suites)==23 and all(int(x.get(k,0))==0 for x in suites for k in ('errors','failures','skipped')),'23 final tests passed')
    factual=read(run/'factual_H.json')
    ck(factual==read(p.OLD/'F2_F3_H.json'),'entire frozen factual H report')
    binding=read(run/'factual_word_binding.json')
    ck(binding['method'] in ('byte-identical','separate-exact-word-equality'),'complete factual word binding recorded')
    ck([r['chunk'] for r in admitted['rows']]==[63,64,65],'exact fixed target set')
    target=read(p.TARGETS)
    for row in admitted['rows']:
        index=row['chunk'];old=factual['chunks'][index];previous=factual['chunks'][index-1]
        ck(row['overlap']==[old['input'][0],previous['input'][1]] and row['overlap'][1]-row['overlap'][0]==10000,'exact overlap '+str(index))
        ck(row['old_drop']==old['drop']==10000 and row['graph_seams_agree'],'historical trim and independent seam summaries '+str(index))
        ck(row['eligible']==all(row['conditions'].values()) and row['failure_reasons']==[k for k,v in row['conditions'].items() if not v],'eligibility outcome '+str(index))
        ck(row['conditions']['left_factorizes']==(not row['left_seam']['crosses']) and row['conditions']['right_factorizes']==(not row['right_seam']['crosses']),'seam factorization '+str(index))
    analysis=dict(status=s['status'],producer_summary=s,source_decoded_again=False,new_H_execution=False)
    if s['status']=='completed':
        ck(admitted['status']=='eligible' and all(r['eligible'] for r in admitted['rows']),'all three trims eligible')
        c=read(run/'contrast.json');modified=read(run/'counterfactual_H.json')
        ck(modified['schedule']==factual['schedule'] and modified['input_counts']==factual['input_counts'],'same source and full cut schedule')
        replacements={r['chunk']:r for r in admitted['rows']}
        for row,meta in zip(admitted['rows'],target['selected_trims']):
            text=row['inserted_text'];summary=row['inserted_summary'];index=row['chunk']
            ck(p.study.digest(text)==row['inserted_sha256'] and len(text)==summary['chars']==row['old_drop']-row['certified_drop'],'literal insertion identity '+str(index))
            depth=0;low=high=0
            for char in text:
                depth+=(char=='(')-(char==')');low=min(low,depth);high=max(high,depth)
            ck(summary==dict(chars=len(text),bits=text.count('0')+text.count('1'),ones=text.count('1'),delta=depth,low=low,high=high),'independent literal insertion summary '+str(index))
            ck(row['restored_source']==meta['previously_certified_gap'] and row['restored_source_summary']['chars']==meta['gap_chars'],'exact B6ay source gap '+str(index))
            ck(row['restored_source_summary']['delta']==depth and row['graph_restored_summary_agrees'],'source/insertion balance '+str(index))
            ck(row['duplicate_image_literal_verified'] and row['certified_drop']==row['overlap_image_chars']<=row['old_drop'],'certified reduced trim '+str(index))
        offset=0
        for old,new in zip(factual['chunks'],modified['chunks']):
            i=old['id'];change=replacements.get(i);drop=change['certified_drop'] if change else old['drop']
            ck(all(old[k]==new[k] for k in ('id','input','nonfirst','pruned_chars','input_counts','pruned_counts','had_changes')),'unchanged pretrim operation '+str(i))
            ck(new['drop']==drop and new['output']==[offset,offset+new['pruned_chars']-drop],'only certified trim/output shift '+str(i));offset=new['output'][1]
            delta=change['inserted_summary'] if change else dict(chars=0,bits=0,ones=0)
            ck(all(new['retained_counts'][k]==old['retained_counts'][k]+delta[k] and new['removed_counts'][k]==old['removed_counts'][k]-delta[k] for k in p.study.lineage.profile.FIELDS),'chunk insertion balance '+str(i))
        ck(modified['output_counts']=={k:sum(r['retained_counts'][k] for r in modified['chunks']) for k in p.study.lineage.profile.FIELDS},'whole modified output accounting')
        factual_raw=(run/'factual_F3.bin').read_bytes();adjusted_raw=(run/'counterfactual_F3.bin').read_bytes()
        proof,arena,fr,cr=p.study.verify_saved_insertions(factual_raw,adjusted_raw,admitted['rows'],128<<20)
        ck(True,'separate exact full-word equality from three literal insertions')
        save('insertion_word_verification.json',proof)
        for root,pair,label in ((fr,c['factual_pair'],'factual'),(cr,c['counterfactual_pair'],'counterfactual')):
            start,stop=pair['start'],pair['stop']
            whole=arena.sums[arena.sub(root,start,stop)]
            middle=arena.sums[arena.sub(root,start+1,stop-1)]
            ck(arena.sums[arena.sub(root,start,start+1)][3]==1 and arena.sums[arena.sub(root,stop-1,stop)][3]==-1,'independent endpoint symbols '+label)
            ck(pair['interval_summary']==dict(zip(('chars','bits','ones','delta','low','high'),whole[:6])),'independent full interval summary '+label)
            ck((pair['interior_delta'],pair['interior_low'])==(middle[3],middle[4]) and pair['matched']==(middle[3]==0 and middle[4]>=0),'independent matching criterion '+label)
        ck(c['factual_pair']['rank']==32,'certified historical target rank')
        if not c['counterfactual_pair']['matched']:ck(c['counterfactual_pair']['rank'] is None and c['additional_global_P_calls']==0,'unmatched interval has no group rank')
        oldspan=[c['factual_pair'][k] for k in ('start','stop')]
        expected=[p.study.shifted(oldspan[0],admitted),p.study.shifted(oldspan[1]-1,admitted)+1]
        ck([c['counterfactual_pair'][k] for k in ('start','stop')]==expected,'tracked endpoint coordinate shifts')
        for images in (c['factual_endpoint_images'],c['counterfactual_endpoint_images']):
            ck([r[0]['source'] for r in images]==target['source_endpoints'] and all(len(r)==1 and r[0]['status']=='copied-retained' for r in images),'same unique original parentheses')
        prediction=read(run/'conditional_expectation.json')
        ck(prediction['expected_interior_delta']==target['source_endpoint_hull_delta']==3,'retrospective expectation bound to prior source balance')
        ck(c['conditional_expectation_agrees']==(c['counterfactual_pair']['interior_delta']==3 and not c['counterfactual_pair']['matched']),'expectation agreement reported as outcome')
        ck(c['accounting']['inserted_totals']=={k:sum(r['inserted_summary'][k] for r in admitted['rows']) for k in ('chars','bits','ones','delta')},'all insertion totals')
        ck(c['graph_nodes']<=8000000 and c['rope_nodes']<=8000000 and c['additional_global_P_calls']<=64,'node/pass ceilings')
        analysis.update(contrast=c,insertions=[{k:v for k,v in r.items() if k!='inserted_text'} for r in admitted['rows']],
                        independent_saved_word_verification=proof)
    else:
        ck(admitted['status']=='ineligible' and not s['counterfactual_produced'],'explicitly ineligible joint contrast')
        ck(not (run/'counterfactual_F3.bin').exists(),'no partial counterfactual silently emitted')
        analysis['eligibility']=admitted
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['workers']==1,'time memory worker limits')
    output_bytes=sum(f.stat().st_size for f in run.iterdir() if f.is_file());ck(output_bytes<=128<<20,'output byte ceiling')
    analysis['producer_output_bytes']=output_bytes
    save('analysis.json',analysis);save('verification.json',dict(status='verified-saved-records',checks=len(checks),labels=checks,external_review=False))
    save('manifest.json',dict(schema='b6az-saved-readout-v1',status='completed',checker_sha256=p.sha(p.Path(__file__)),
         run_manifest_sha256=p.sha(run/'manifest.json'),artifacts={f.name:p.sha(f) for f in out.iterdir() if f.is_file()}))
    compact=dict(status=s['status'],checks=len(checks),producer_output_bytes=output_bytes,
                 elapsed_seconds=s['elapsed_seconds'],sampled_peak_rss_bytes=s['sampled_peak_rss_bytes'])
    if s['status']=='completed':compact.update(factual=c['factual_pair'],counterfactual=c['counterfactual_pair'],accounting=c['accounting'],
        trims=[dict(chunk=r['chunk'],old_drop=r['old_drop'],new_drop=r['certified_drop'],inserted_summary=r['inserted_summary']) for r in admitted['rows']],word_proof=proof)
    else:compact['failed']=s['failed_trims']
    print(json.dumps(compact,indent=2))


if __name__=='__main__':main()
