"""B6ay saved-record reconciliation; hashes source bytes but does not decode or evolve."""
import json
import xml.etree.ElementTree as ET

import hsi_v2_b_rank_group_lineage as p


def main():
    run=p.BASE/'F2_F3_F4_one_group_20261101';out=p.BASE/'readout_20261101'
    out.mkdir(exist_ok=False);checks=[]
    def read(f):return json.loads(f.read_text(encoding='utf-8'))
    def ck(value,label):
        if not value:raise AssertionError(label)
        checks.append(label)
    def save(name,value):
        with (out/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
    m=read(run/'manifest.json');s=read(run/'summary.json');c=read(run/'certificate.json')
    ck(m['status']==s['status']=='completed','producer completed')
    ck(m['code']==p.code(),'all frozen producer code unchanged')
    for name,h in m['artifacts'].items():ck(p.sha(run/name)==h,'artifact '+name)
    for name,v in m['inputs'].items():
        f=p.Path(name);ck(f.stat().st_size==v['bytes'] and p.sha(f)==v['sha256'],'input '+name)
    for row in read(p.PACKAGE)['entries']:
        f=p.ROOT/row['path'];ck(f.stat().st_size==row['bytes'] and p.sha(f)==row['sha256'],'prior '+row['path'])
    suites=list(ET.parse(p.BASE/'tests_validation_20261101.xml').getroot())
    ck(sum(int(x.get('tests',0)) for x in suites)==20 and all(int(x.get(k,0))==0 for x in suites for k in ('errors','failures','skipped')),'20 tests passed')
    target=read(p.TARGET);frames={r['historical_H_power']:r for r in target['frames']}
    a,b=target['F3_local_interval'];ck(c['target_F3']==[a,b] and c['target_counts']['chars']==b-a,'fixed selected case')
    reports={i:read(run/f'F{i}_F{i+1}_H.json') for i in (2,3)}
    for i,r in reports.items():
        schedule=r['schedule'];size=frames[i]['chars'];end=0
        ck(schedule['input_chars']==size and schedule['geometry']==list(p.GEOMETRY),'fixed dispatch domain '+str(i))
        ck(r['input_counts']['chars']==size and r['output_counts']['chars']==frames[i+1]['chars'],'stored frame lengths '+str(i))
        ck(len(r['chunks'])==len(schedule['inner'])<=4096 and len(schedule['outer'])<=128,'chunk ceiling '+str(i))
        for number,(row,part) in enumerate(zip(r['chunks'],schedule['inner'])):
            ck(row['id']==number and row['input']+[row['nonfirst']]==part,'chunk identity '+str(i)+' '+str(number))
            drop=p.GEOMETRY[2] if part[2] and row['pruned_chars']>p.GEOMETRY[2] else 0
            ck(row['drop']==drop and row['output']==[end,end+row['pruned_chars']-drop],'trim and output offset '+str(i)+' '+str(number))
            ck(row['removed_counts']['chars']==drop and row['pruned_counts']['chars']==row['pruned_chars'],'trim counts '+str(i)+' '+str(number))
            ck(all(row['pruned_counts'][k]-row['removed_counts'][k]==row['retained_counts'][k] for k in p.study.profile.FIELDS),'retained balance '+str(i)+' '+str(number))
            end=row['output'][1]
        ck(end==r['output_counts']['chars'] and all(sum(row['retained_counts'][k] for row in r['chunks'])==r['output_counts'][k] for k in p.study.profile.FIELDS),'whole H output '+str(i))
        proof=read(run/f'F{i+1}_word_binding.json')
        ck(proof==c['word_bindings'][str(i+1)] and proof['method'] in ('byte-identical','separate-exact-word-equality'),'full word oracle receipt '+str(i))
    def support(row,label):
        before,after=row['input_counts'],row['output_counts']
        ck(p.prior.prior.study.coefficients(before,after)=={k:row[k] for k in ('L','W','Z')},'P coefficient balance '+label)
        ck(before['chars']==row['input'][1]-row['input'][0] and after['chars']==row['output'][1]-row['output'][0],'P support lengths '+label)
        ck(row['copied_input_chars']==after['chars']-row['L'] and row['collapsed_input_chars']==row['W']+2*row['L'] and row['copied_input_chars']+row['collapsed_input_chars']==before['chars'],'copied/collapsed balance '+label)
    cursor=a
    for row in c['backward']:
        label='back '+str(row['chunk']);part=reports[2]['chunks'][row['chunk']];q=row['local_support'];support(q,label)
        ck(row['target'][0]==cursor and row['target'][1]>cursor,'backward target coverage '+label);cursor=row['target'][1]
        ck(row['source']==[part['input'][0]+x for x in q['input']],'backward source offset '+label)
        ck(row['target']==[part['output'][0]+x-part['drop'] for x in q['output']],'backward output offset '+label)
    ck(cursor==b,'complete backward target')
    ck(c['backward_origin_union']==p.study.merge([r['source'] for r in c['backward']]),'backward unique support')
    ck(c['backward_input_occurrence_chars']==sum(r['local_support']['input_counts']['chars'] for r in c['backward']),'backward occurrence count')
    ck(c['backward_unique_input_chars']==sum(y-x for x,y in c['backward_origin_union']),'backward union count')
    ck(c['backward_totals']=={k:sum(r['local_support'][k] for r in c['backward']) for k in ('L','W','Z','copied_input_chars','collapsed_input_chars')},'backward totals')
    for row in c['forward']:
        label='forward '+str(row['chunk'])+' '+str(row['pretrim']);q=row['local_support'];support(q,label)
        part=reports[3]['chunks'][row['chunk']];u,v=row['whole_parent_support'];x,y=row['query_parent_support']
        ck(row['whole_parent_support']==[part['input'][0]+i for i in q['input']] and row['pretrim']==q['output'],'forward local/global source '+label)
        ck([x,y]==[max(a,u),min(b,v)] and x<y and row['query_parent_counts']['chars']==y-x,'forward query support '+label)
        inside=a<=u and v<=b
        ck(row['kind']==('inside' if inside else 'mixed') and (inside or q['L']==1 and q['output_counts']['chars']==1),'mixed edge '+label)
        ck(row['query_copied_chars']==(q['copied_input_chars'] if inside else 0) and row['query_collapsed_chars']==(q['collapsed_input_chars'] if inside else y-x),'query copy/collapse '+label)
        ck(row['retained']==(row['pretrim'][0]>=part['drop']) and (row['retained'] or row['pretrim'][1]<=part['drop']),'forward trim split '+label)
        ck(row['output']==([part['output'][0]+i-part['drop'] for i in row['pretrim']] if row['retained'] else None),'forward output offset '+label)
    surv=c['survival'];kept=p.study.merge([r['query_parent_support'] for r in c['forward'] if r['retained']])
    removed=p.study.merge([r['query_parent_support'] for r in c['forward'] if not r['retained']])
    ck(kept==surv['retained_origin_intervals'] and removed==surv['trimmed_origin_intervals'],'saved unique support sets')
    ck(p.study.merge(kept+removed)==[[a,b]],'whole input covered')
    lost=[];cursor=a
    for x,y in kept:
        if x>cursor:lost.append([cursor,x])
        cursor=y
    if cursor<b:lost.append([cursor,b])
    ck(lost==surv['lost_all_occurrences_intervals'],'lost means all copies lost')
    ck(surv['unique_retained_origin_counts']['chars']==sum(y-x for x,y in kept) and surv['unique_lost_origin_counts']['chars']==sum(y-x for x,y in lost),'unique support cardinalities')
    ck(all(surv['unique_retained_origin_counts'][k]+surv['unique_lost_origin_counts'][k]==c['target_counts'][k] for k in p.study.profile.FIELDS),'unique survival mass balance')
    for retained,name in ((True,'retained'),(False,'trimmed')):
        rr=[r for r in c['forward'] if r['retained']==retained]
        ck(surv['occurrence_accounting'][name]==dict(query_copied_chars=sum(r['query_copied_chars'] for r in rr),query_collapsed_chars=sum(r['query_collapsed_chars'] for r in rr),output_chars=sum(r['pretrim'][1]-r['pretrim'][0] for r in rr),mixed_output_chars=sum(r['pretrim'][1]-r['pretrim'][0] for r in rr if r['kind']=='mixed')),'occurrence summary '+name)
    occurrence=sum(max(0,min(b,r['input'][1])-max(a,r['input'][0])) for r in reports[3]['chunks'])
    ck(occurrence==surv['input_occurrence_chars']==sum(r['query_parent_counts']['chars'] for r in c['forward']) and occurrence-(b-a)==surv['duplicated_input_chars'],'input overlap multiplicity')
    known=[json.loads(x) for x in (p.prior.BASE/'B24_stage_locations_20261101/occurrences.jsonl').read_text().splitlines()]
    for power,pairs in ((2,[c['ancestor_pair']]),(4,c['descendant_pairs'])):
        for pair in pairs:
            if pair.get('rank_evidence')=='B6ax exact original interval':
                old=next(r for r in known if r['id']==pair['saved_occurrence_id'])
                ck(pair['matched'] and pair['rank']==old['rank'] and [frames[power]['start']+pair[k] for k in ('start','stop')]==[old['original_start'],old['original_stop']],'known group binding '+old['id'])
            elif 'profile' in pair:ck(p.prior.prior.study.verify(pair['profile']),'new bounded candidate profile')
    ck(s['ancestor_pair']==c['ancestor_pair'] and s['descendant_pairs']==c['descendant_pairs'] and s['survival']==surv,'summary binding')
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['H_transitions']==2 and c['additional_global_P_calls']<=64,'resource and evolution bounds')
    ck(c['graph_nodes']<=8000000 and c['rope_nodes']<=8000000 and len(c['backward'])+len(c['forward'])<=250000,'node/row bounds')
    output_bytes=sum(f.stat().st_size for f in run.iterdir() if f.is_file());ck(output_bytes<=128<<20,'output ceiling')
    analysis=dict(status='reconciled',summary=s,target_counts=c['target_counts'],backward_origin_union=c['backward_origin_union'],
        backward_input_occurrence_chars=c['backward_input_occurrence_chars'],backward_unique_input_chars=c['backward_unique_input_chars'],
        backward_endpoints=c['backward_endpoints'],forward_endpoints=c['forward_endpoints'],
        chunks={str(i):len(r['chunks']) for i,r in reports.items()},word_bindings=c['word_bindings'],
        graph_nodes=c['graph_nodes'],rope_nodes=c['rope_nodes'],producer_output_bytes=output_bytes,
        source_decoded_again=False,provenance_reexecuted_independently=False)
    save('analysis.json',analysis);save('verification.json',dict(status='verified-saved-records',checks=len(checks),labels=checks,external_review=False))
    save('manifest.json',dict(status='completed',schema='b6ay-saved-readout-v1',checker_sha256=p.sha(p.Path(__file__)),run_manifest_sha256=p.sha(run/'manifest.json'),artifacts={f.name:p.sha(f) for f in out.iterdir() if f.is_file()}))
    print(json.dumps(dict(checks=len(checks),**analysis),indent=2))


if __name__=='__main__':main()
