"""B6aw saved-record reconciliation only: no source decoding or evolution."""
import json
import math
from fractions import Fraction
from pathlib import Path
import xml.etree.ElementTree as ET
import hsi_v2_b_reduction_profile_compact as p


def main():
    run=p.BASE/'B24_exact_collection_20261101';out=p.BASE/'readout_20261101'
    out.mkdir(exist_ok=True);checks=[]
    def ck(value,label):
        if not value:raise AssertionError(label)
        checks.append(label)
    def read(f):return json.loads(f.read_text(encoding='utf-8'))
    def lines(f):return [json.loads(x) for x in f.read_text(encoding='utf-8').splitlines()]
    def save(name,x):
        with (out/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')
    def frac(x):return Fraction(int(x['numerator']),int(x['denominator']))
    def rational(x):return dict(numerator=str(x.numerator),denominator=str(x.denominator),decimal=float(x))
    def tv(a,b):return sum((abs(Fraction(a.get(k,0),sum(a.values()))-Fraction(b.get(k,0),sum(b.values()))) for k in a.keys()|b.keys()),Fraction(0))/2
    m=read(run/'manifest.json');s=read(run/'summary.json')
    ck(m['status']==s['status']=='completed' and s['verified_depths']==[22,23,24],'complete run')
    ck(m['code']==p.code(),'all frozen code unchanged')
    for f,h in m['artifacts'].items():ck(p.sha(run/f)==h,'artifact '+f)
    for f,v in m['inputs'].items():ck(p.sha(Path(f))==v['sha256'] and Path(f).stat().st_size==v['bytes'],'input '+f)
    for e in read(p.PACKAGE)['entries']:
        f=p.ROOT/e['path'];ck(p.sha(f)==e['sha256'] and f.stat().st_size==e['bytes'],'prior '+e['path'])
    suites=list(ET.parse(p.BASE/'tests_initial_20261101.xml').getroot())
    ck(sum(int(x.get('tests',0)) for x in suites)==33 and all(int(x.get(k,0))==0 for x in suites for k in ('errors','failures','skipped')),'33 tests passed')
    ps={22:read(p.prior.BASE/'B22_global_cost_20261101/B22_Graph_profile.json'),23:read(p.OLD/'B23_Graph_profile.json'),24:read(run/'B24_Graph_profile.json')}
    ck(ps[24]==read(run/'B24_Rope_profile.json'),'B24 full Graph Rope equality')
    for kind in ('profile','compact'):
        ck((run/f'B23_regression_Graph_{kind}.json').read_bytes()==(p.OLD/f'B23_Graph_{kind}.json').read_bytes(),'B23 byte identity '+kind)
    for d,q in ps.items():
        ck(q['status']=='complete' and q['fixed_point_certified'] and q['tail']=='zero-certified','complete '+str(d))
        ck(q['passes_executed']==len(q['ranks'])+1==q['fixed_point_probe_rank'],'probe '+str(d))
        running=q['initial']
        for i,r in enumerate(q['ranks'],1):
            l,w,z=(r[k] for k in ('L','W','Z'))
            ck(r['rank']==i and r['before']==running,f'chain {d} {i}')
            ck(0<l<=w and 0<=z<=w-l,f'coefficients {d} {i}')
            after=dict(chars=running['chars']-w-l,bits=running['bits']-w+l,ones=running['ones']-z)
            ck(r['after']==after and 0<=after['ones']<=after['bits']<=after['chars'],f'counts {d} {i}')
            running=after
        ck(running==q['terminal'],'terminal '+str(d))
    costs=[];collections={}
    for label,engine in (('B23_regression','Graph'),('B24','Graph'),('B24','Rope')):
        q=read(run/f'{label}_{engine}_profile.json');cost=read(run/f'{label}_{engine}_cost.json');records=lines(run/f'{label}_{engine}_passes.jsonl')
        ck([x['profile'] for x in records[:-1]]==q['ranks'] and len(records)==q['passes_executed'],f'persisted profile {label} {engine}')
        ck([x['cost'] for x in records]==cost['per_pass'],f'persisted cost {label} {engine}')
        ck(records[-1]['profile']['before']==records[-1]['profile']['after']==q['terminal'] and records[-1]['profile']['L']==0,f'zero probe {label} {engine}')
        ck(cost['compact_profile_bytes']==(run/f'{label}_{engine}_compact.json').stat().st_size,f'compact bytes {label} {engine}')
        if engine=='Graph':
            raw=lines(run/f'{label}_Graph_raw_passes.jsonl');cs=lines(run/f'{label}_Graph_collections.jsonl')
            ck(len(raw)==len(records) and len(cs)==len(q['ranks']),'collection cardinality '+label)
            arena=cost['imported_nodes']
            for rr,event in zip(raw,records):
                c=event['cost'];rank=event['profile']['rank']
                ck(rr['profile']==event['profile'],f'raw profile {label} {rank}')
                ck(c['nodes_before']==rr['nodes_before']==arena and c['allocated_nodes']==rr['allocated_nodes']==rr['nodes_after_prune']-arena,f'allocations {label} {rank}')
                ck(c['net_nodes_change']==c['nodes_after']-arena,f'net change {label} {rank}')
                if c['collection']:
                    cert=cs[rank-1];ck({k:v for k,v in cert.items() if k!='rank'}==c['collection'],f'certificate binding {label} {rank}')
                    ck(cert['nodes_before']==rr['nodes_after_prune'] and cert['nodes_after']==c['nodes_after'] and cert['nodes_removed']==cert['nodes_before']-cert['nodes_after'],f'collection balance {label} {rank}')
                    ck(cert['checked_nodes']==cert['nodes_after'] and cert['full_summary_preserved'] and len(cert['relabeled_record_sha256'])==64,f'certificate metadata {label} {rank}')
                    ck(cert['nodes_before']<=8000000 and cert['nodes_after']<=cert['nodes_before'],f'node ceiling {label} {rank}')
                else:ck(event['profile']['L']==0,'only fixed point skips collection '+label)
                arena=c['nodes_after']
            removed=sum(x['nodes_removed'] for x in cs)
            ck(cost['imported_nodes']+cost['allocated_nodes']-removed==cost['final_arena_nodes']==arena,'total node balance '+label)
            ck(cost['largest_arena_nodes']==max(x['nodes_after_prune'] for x in raw),'max arena '+label)
            ck(math.isclose(cost['collection_seconds'],sum(x['seconds'] for x in cs)) and math.isclose(cost['raw_prune_seconds'],sum(x['raw_prune_seconds'] for x in raw)),'timings '+label)
            collections[label]=dict(collections=len(cs),removed_nodes=removed,first=cs[0],last=cs[-1])
        else:ck(math.isclose(cost['reduction_seconds'],sum(x['cost']['seconds'] for x in records)),'Rope timing')
        costs.append({k:v for k,v in cost.items() if k!='per_pass'})
    c=read(run/'comparison.json');ck(c['status']=='complete-comparison','full comparison')
    rs={d:{r['rank']:r for r in q['ranks']} for d,q in ps.items()}
    for pair in c['distances']:
        a,b=pair['depths'];ck(frac(pair['groups_tv'])==tv({k:v['L'] for k,v in rs[a].items()},{k:v['L'] for k,v in rs[b].items()}),f'TV {a} {b}')
    for key,t in c['transitions'].items():
        a,b=map(int,key.split('_'));ck(len(t['rows'])==max(len(rs[a]),len(rs[b])),'full support '+key)
        for row in t['rows']:
            for k in ('L','W','Z'):
                before=rs[a].get(row['rank'],{}).get(k,0);after=rs[b].get(row['rank'],{}).get(k,0)
                ck(row['inherited'][k]==2*before and row['total'][k]==after and row['remainder'][k]==after-2*before,f'subtraction {key} {row["rank"]} {k}')
        for part in ('inherited','total','remainder'):
            for k in ('L','W','Z'):ck(t['totals'][part][k]==sum(x[part][k] for x in t['rows']),f'totals {key} {part} {k}')
        for k in ('L','W','Z'):ck(frac(t['inherited_fractions'][k])==Fraction(t['totals']['inherited'][k],t['totals']['total'][k]),f'fraction {key} {k}')
        ck(frac(t['inherited_fractions']['initial_bits'])==Fraction(2*ps[a]['initial']['bits'],ps[b]['initial']['bits']),'initial fraction '+key)
        ck(frac(t['inherited_fractions']['bit_loss'])==Fraction(t['totals']['inherited']['W']-t['totals']['inherited']['L'],t['totals']['total']['W']-t['totals']['total']['L']),'bit loss fraction '+key)
    for d,q in ps.items():
        for row,n in zip(q['ranks'],c['normalised'][str(d)]):
            ck(frac(n['groups_per_initial_bit'])==Fraction(row['L'],q['initial']['bits']) and frac(n['group_share'])==Fraction(row['L'],sum(x['L'] for x in q['ranks'])),f'normalization {d} {row["rank"]}')
    rem=[{r['rank']:r['remainder']['L'] for r in c['transitions'][k]['rows']} for k in ('22_23','23_24')]
    ck(frac(c['remainder_groups_tv'])==tv(*rem),'remainder TV')
    ck(c['transitions']['22_23']==read(p.OLD/'comparison_through_B23.json')['transitions']['22_23'],'old accounting unchanged')
    a=read(run/'B24_copy_certificate.json');b=read(p.OLD/'B24_copy_certificate.json')
    ck(all(a[k]==b[k] for k in ('copies','predecessor_sha256','source_sha256')),'same exact copies')
    ck(s['elapsed_seconds']<900 and s['sampled_peak_rss_bytes']<(4<<30),'time RSS ceilings')
    totals={str(d):{k:sum(r[k] for r in q['ranks']) for k in ('L','W','Z')} for d,q in ps.items()}
    density={str(d):Fraction(totals[str(d)]['L'],q['initial']['bits']) for d,q in ps.items()}
    tail=[r for r in ps[24]['ranks'] if r['rank']>ps[23]['last_reducing_rank']]
    analysis=dict(status='verified',summary=s,initials={str(d):q['initial'] for d,q in ps.items()},terminals={str(d):q['terminal'] for d,q in ps.items()},totals=totals,costs=costs,collections=collections,
        group_density={k:rational(v) for k,v in density.items()},density_relative_changes={f'{a}_{b}':rational(density[str(b)]/density[str(a)]-1) for a,b in ((22,23),(23,24))},
        additional_rank_support=dict(ranks=[r['rank'] for r in tail],groups=sum(r['L'] for r in tail),fraction_of_B24_groups=rational(Fraction(sum(r['L'] for r in tail),totals['24']['L'])),rows=tail),
        comparison_sha256=p.sha(run/'comparison.json'),production_output_bytes=sum(f.stat().st_size for f in run.iterdir() if f.is_file()),new_source_evolution=False,external_review=False,
        cost_caveat='Single ordered run; new Graph starts from decoded store with cold cats cache, prior from prefilled cats. Collections rebuild cats. Import/certificate paths also differ; not an isolated benchmark.')
    save('analysis.json',analysis)
    save('verification.json',dict(status='passed',checks_count=len(checks),checks=checks,scope='Saved records and exact arithmetic only; no independent historical census or new evolution',readout_code_sha256=p.sha(Path(__file__)),production_manifest_sha256=p.sha(run/'manifest.json')))
    print('Passed',len(checks),'saved-record checks. Density:',analysis['group_density'],'Changes:',analysis['density_relative_changes'])


if __name__=='__main__':main()
