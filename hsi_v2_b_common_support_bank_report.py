"""B6bz postrun evidence ledger and descriptive coverage figure; no score."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_common_support_bank as r


def main():
    root=r.BASE/'B22_B23_B24_fixed_bank_20261102';out=r.BASE/'readout_20261102';out.mkdir(exist_ok=False);inputs={};summaries={}
    def read(path):inputs[path.relative_to(r.ROOT).as_posix()]=r.sha(path);return json.loads(path.read_text(encoding='utf-8'))
    for phase in r.PHASES:
        m=read(root/phase/'manifest.json');r.require(m['status']=='completed' and m['code']==r.code(),'Completed frozen phase')
        for name,h in m['artifacts'].items():r.require(r.sha(root/phase/name)==h,'Phase artifact')
        summaries[phase]=read(root/phase/'summary.json')
    banks={d:read(root/('bank'+d)/'bank.json') for d in r.study.DEPTHS};m=read(root/'match/matching.json')
    families=defaultdict(list);coverage={}
    for d,bank in banks.items():
        rows=bank['rows'];sites=set();anchors=set()
        for x in rows:
            a=x['ancestry'];key=(a['anchor_depth'],tuple(a['target']),tuple(a['parent']));anchors.add(key);sites.add((x['source']['start'],x['source']['stop']))
            families[key].append(dict(depth=d,id=x['id'],selected=x['id'] in {p['id'] for p in m['selected'][d]}))
        coverage[d]=dict(**bank['coverage'],distinct_words=len({x['word'] for x in rows}),distinct_paths=len({r.study.path(x) for x in rows}),
            distinct_source_sites=len(sites),direct_copy_anchors=len(anchors),protected=sum(x['provenance']['protected'] for x in rows),
            regions=dict(Counter(x['provenance']['region'] for x in rows)),reach_counts=dict(Counter(str(x['context']['reach']) for x in rows)),
            selected_witnesses=len(m['selected'][d]),local_compatible_count_is_not_eligible_population=True)
        selected=m['selected'][d]
        coverage[d]['selected_parent_overlap_pairs']=sum(not r.study.disjoint(a,z) for i,a in enumerate(selected) for z in selected[i+1:])
    ledger=[dict(anchor_depth=k[0],target=list(k[1]),parent=list(k[2]),occurrences=v) for k,v in sorted(families.items())]
    blocks=[dict(quarter=b['quarter'],region=b['region'],common_signatures=len(b['common_signatures']),coverage=b['coverage'],representatives=b['representatives']) for b in m['blocks']]
    selected_families=[f for f in ledger if any(o['selected'] for o in f['occurrences'])]
    notes=dict(status=m['status'],coverage=coverage,blocks=blocks,examined_pairs=m['examined_pairs'],informative_blocks=m['informative_blocks'],
        total_common_pair_signatures=sum(b['common_signatures'] for b in blocks),selected_direct_copy_families=len(selected_families),
        selected_families_shared_across_depths=sum(len({o['depth'] for o in f['occurrences'] if o['selected']})>1 for f in selected_families),
        all_bank_families_shared_across_depths=sum(len({o['depth'] for o in f['occurrences']})>1 for f in ledger),
        cost=dict(seconds=sum(s['elapsed_seconds'] for s in summaries.values()),sampled_peak_rss_bytes=max(s['sampled_peak_rss_bytes'] for s in summaries.values()),
            literal_P_calls=sum(summaries['cert'+d]['literal_P_calls'] for d in r.study.DEPTHS),
            literal_context_bytes=sum(summaries['cert'+d]['literal_context_bytes'] for d in r.study.DEPTHS),
            checked_source_queries=sum(summaries['cert'+d]['checked_source_queries'] for d in r.study.DEPTHS)),
        phase_summaries=summaries,association_scores_computed=False,independence_claim=False,larger_subsets_searched=False,
        whole_copy_certificates_reused=True,external_review=False)
    for name,value in [('readout_notes.json',notes),('direct_copy_families.json',ledger)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1,1.25]})
    values=[coverage[d]['admitted'] for d in r.study.DEPTHS];ax.bar(['B22','B23','B24'],values,color=['#177e89','#5b6ca8','#c77733'])
    ax.set_ylim(0,1100);ax.axhline(1024,color='#888888',linestyle='--',linewidth=1);ax.text(2.45,1035,'1.024 intents',ha='right',fontsize=9)
    for i,value in enumerate(values):ax.text(i,value+15,str(value),ha='center',weight='bold')
    ax.set_ylabel('Grups admesos al banc');ax.set_title('Cobertura de la cerca fixada',pad=15)
    grid=[[blocks[3*q+j]['common_signatures'] for j in range(3)] for q in range(4)]
    bx.imshow(grid,cmap='Blues',aspect='auto',vmin=0,vmax=max(1,max(map(max,grid))))
    for q in range(4):
        for j in range(3):bx.text(j,q,str(grid[q][j]),ha='center',va='center',color='white' if grid[q][j]>max(map(max,grid))/2 else '#243346',weight='bold')
    bx.set_xticks(range(3),['Còpia 1','Còpia 2','Fora de les dues\ncòpies directes']);bx.set_yticks(range(4),[f'Quart {q+1}' for q in range(4)])
    bx.set_title('Firmes de parell comunes a B22/B23/B24',pad=15)
    fig.suptitle('B6bz · Viabilitat del suport comú amb variació de pes i abast',fontsize=15,weight='bold')
    fig.text(.5,.025,'Inventaris de contingut i context igualats per separat. Firmes ≠ observacions independents. Cap associació calculada.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.92]);fig.savefig(out/'common_support_coverage.png',dpi=160);plt.close(fig)
    manifest=dict(status='completed',script_sha256=r.sha(Path(__file__)),inputs=inputs,artifacts={p.name:r.sha(p) for p in out.iterdir() if p.is_file()})
    (out/'report_manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:notes[k] for k in ('status','informative_blocks','total_common_pair_signatures','examined_pairs','selected_direct_copy_families','selected_families_shared_across_depths','cost')},indent=2))
    print('Report:',out)


if __name__=='__main__':main()
