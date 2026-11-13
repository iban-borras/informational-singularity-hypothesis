"""B6ax: reconcile saved records only, without decoding the historical payload."""
from collections import Counter
import json
import re
import xml.etree.ElementTree as ET

import hsi_v2_b_rank_provenance as p


def main():
    run = p.BASE/'B24_stage_locations_20261101'
    out = p.BASE/'readout_20261101'
    out.mkdir(exist_ok=False)
    checks = []
    def ck(value,label):
        if not value:
            raise AssertionError(label)
        checks.append(label)
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    def lines(path):
        return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    def save(name,value):
        with (out/name).open('x',encoding='utf-8',newline='\n') as f:
            json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
    m,s = read(run/'manifest.json'),read(run/'summary.json')
    ck(m['status']==s['status']=='completed','producer completed')
    ck(m['code']==p.code(),'frozen producer code unchanged')
    for name,h in m['artifacts'].items():
        ck(p.sha(run/name)==h,'artifact '+name)
    for name,v in m['inputs'].items():
        path=p.Path(name)
        # Identity check hashes the input; this checker does not decode it.
        ck(path.stat().st_size==v['bytes'] and p.sha(path)==v['sha256'],'input '+name)
    for row in read(p.PACKAGE)['entries']:
        f=p.ROOT/row['path']
        ck(f.stat().st_size==row['bytes'] and p.sha(f)==row['sha256'],'prior '+row['path'])
    suites=list(ET.parse(p.BASE/'tests_validation_20261101.xml').getroot())
    ck(sum(int(x.get('tests',0)) for x in suites)==33 and
       all(int(x.get(k,0))==0 for x in suites for k in ('errors','failures','skipped')),'33 tests passed')
    profile=read(run/'profile.json')
    ck(profile==read(p.OLD/'B24_Graph_profile.json')==read(p.OLD/'B24_Rope_profile.json'),'full frozen profile equality')
    ck(p.prior.study.verify(profile),'full arithmetic profile verification')
    passes=lines(run/'passes.jsonl')
    ck([r['profile'] for r in passes[:-1]]==profile['ranks'] and len(passes)==33,'all persisted passes')
    ck(passes[-1]['profile']['L']==0 and passes[-1]['profile']['before']==passes[-1]['profile']['after']==profile['terminal'],'unchanged fixed-point probe')
    rows=lines(run/'occurrences.jsonl');stages=read(run/'stage_partition.json')
    forest=read(run/'inclusion.json');part=read(p.PARTITION)
    ck(stages==part['rows'] and stages[-1]['stop']==profile['initial']['chars'],'whole historical stage partition')
    ck(stages[0]['start']==0 and all(a['stop']==b['start'] for a,b in zip(stages,stages[1:])),'stage partition contiguity')
    ck(len(rows)==37 and len({r['id'] for r in rows})==37,'all 37 distinct occurrence ids')
    pairs={(r['original_start'],r['original_stop']) for r in rows}
    ck(len(pairs)==37,'all 37 distinct original intervals')
    groups=[]
    for rank in range(28,33):
        rr=[r for r in rows if r['rank']==rank];old=profile['ranks'][rank-1]
        ck(len(rr)==old['L'] and all(sum(r['leaf'][k] for r in rr)==old[k] for k in ('W','Z')),'complete tail inventory '+str(rank))
        ck([r['id'] for r in rr]==[f'r{rank:02d}_{i:02d}' for i in range(1,len(rr)+1)],'deterministic ids '+str(rank))
        groups.append(dict(rank=rank,L=len(rr),W=sum(r['leaf']['W'] for r in rr),Z=sum(r['leaf']['Z'] for r in rr)))
    for r in rows:
        key=r['id'];a,b=r['original_start'],r['original_stop'];leaf=r['leaf']
        ck(0<=a<b<=profile['initial']['chars'],'domain '+key)
        text=r['literal_leaf'];bit=int('0' not in text)
        ck(re.fullmatch(r'\([01]+\)',text) is not None and len(text)<=65536,'bounded late literal '+key)
        ck((len(text)-2,text.count('1'),text.count('1')-bit,bit)==
           tuple(leaf[k] for k in ('W','ones','Z','result_bit')),'literal coefficients '+key)
        path=r['inverse_path'];x,y=leaf['start'],leaf['stop']
        ck(len(path)==r['rank']-1,'complete endpoint path length '+key)
        for n,event in zip(range(r['rank']-1,0,-1),path):
            ck(event['pass_number']==n and (event['output_start'],event['output_stop'])==(x,y),'path chain '+key+' '+str(n))
            x,y=event['input_start'],event['input_stop']
            ck(0<=x<y<=profile['ranks'][n-1]['before']['chars'],'path input domain '+key+' '+str(n))
        ck((x,y)==(a,b),'path reaches original '+key)
        cert=r['graph_boundary_check']
        ck((cert['open_delta'],cert['close_delta'],cert['interior_delta'],cert['interior_low'])==(1,-1,0,0)
           and cert['interior_chars']==b-a-2,'original Graph structural certificate '+key)
        intersections=[dict(stage=t['stage'],start=max(a,t['start']),stop=min(b,t['stop']),
                            chars=min(b,t['stop'])-max(a,t['start'])) for t in stages if a<t['stop'] and t['start']<b]
        joins=[t['start'] for t in stages[1:] if a<t['start']<b]
        ck(r['attribution']==dict(kind='within-stage' if len(intersections)==1 else 'crosses-stage-join',
              intersections=intersections,interior_joins=joins),'saved stage attribution '+key)
        ck(sum(t['chars'] for t in intersections)==b-a,'span coverage '+key)
    calculated=[]
    for r in rows:
        a,b=r['original_start'],r['original_stop']
        parents=[q for q in rows if q['original_start']<a and b<q['original_stop']]
        for q in rows:
            c,d=q['original_start'],q['original_stop']
            ck(r['id']==q['id'] or b<=c or d<=a or (a<c and d<b) or (c<a and b<d),'laminar '+r['id']+' '+q['id'])
        parent=min(parents,key=lambda q:q['original_stop']-q['original_start'])['id'] if parents else None
        calculated.append(dict(id=r['id'],parent=parent,selected_ancestor_count=len(parents)))
    ck(forest==calculated,'complete nearest-selected-ancestor forest')
    top={v['id'] for v in forest if v['parent'] is None}
    union_chars=sum(r['original_stop']-r['original_start'] for r in rows if r['id'] in top)
    matrix=[dict(stage=t['stage'],counts={str(rank):sum(r['rank']==rank and r['attribution']['kind']=='within-stage'
                  and r['attribution']['intersections'][0]['stage']==t['stage'] for r in rows) for rank in range(28,33)}) for t in stages]
    by_kind=dict(Counter(r['attribution']['kind'] for r in rows))
    ck(s['occurrences']==37 and s['top_level_selected_intervals']==len(top) and s['by_kind']==by_kind,'summary agrees with records')
    cost=read(run/'cost.json')
    ck(cost['graph_nodes']<=8000000 and cost['rope_nodes']<=8000000 and cost['retained_roots']==34,'node/root ceilings')
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['global_P_calls']==33 and s['H_passes_executed']==0,'time memory and evolution bounds')
    output_bytes=sum(f.stat().st_size for f in run.iterdir() if f.is_file())
    ck(output_bytes<=128<<20,'producer output ceiling')
    analysis=dict(status='reconciled',groups=groups,by_kind=by_kind,stage_rank_matrix=matrix,
        top_level_selected_ids=sorted(top),original_union_chars=union_chars,
        sum_original_span_chars=sum(b-a for a,b in pairs),
        largest_selected_ancestor_count=max(v['selected_ancestor_count'] for v in forest),
        producer_output_bytes=output_bytes,producer_summary=s,cost=cost,
        positional_records_reconciled_not_independently_reexecuted=True,
        original_intervals=[dict(id=r['id'],rank=r['rank'],start=r['original_start'],stop=r['original_stop'],
             span=r['original_stop']-r['original_start'],attribution=r['attribution']) for r in rows])
    save('analysis.json',analysis)
    save('verification.json',dict(status='verified-saved-records',checks=len(checks),labels=checks,
         new_source_decoding=False,new_evolution=False,external_review=False))
    save('manifest.json',dict(schema='b6ax-saved-readout-v1',status='completed',checker_sha256=p.sha(p.Path(__file__)),
        run_manifest_sha256=p.sha(run/'manifest.json'),artifacts={f.name:p.sha(f) for f in out.iterdir() if f.is_file()}))
    print(json.dumps(dict(checks=len(checks),groups=groups,by_kind=by_kind,occupied_stages=[r for r in matrix if any(r['counts'].values())],
        top_level_selected_ids=sorted(top),union_chars=union_chars,output_bytes=output_bytes,summary=s),indent=2))


if __name__=='__main__':
    main()
