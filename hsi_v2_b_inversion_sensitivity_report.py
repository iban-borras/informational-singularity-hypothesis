"""B6cd: verified representative ranges, inversion contrasts and exact witnesses."""
import json
from pathlib import Path
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_inversion_sensitivity as r


def main():
    run=r.BASE/'B22_B23_B24_panel7_all_representatives_20261103';out=r.BASE/'readout_20261103';out.mkdir(exist_ok=False);inputs={};phases={}
    def read(p):inputs[p.relative_to(r.ROOT).as_posix()]=r.sha(p);return json.loads(p.read_text(encoding='utf-8'))
    for phase in r.PHASES:
        m=read(run/phase/'manifest.json');r.require(m['status']=='completed' and m['code']==r.code(),'Completed frozen phase')
        for name,h in m['artifacts'].items():r.require(r.sha(run/phase/name)==h,'Frozen artifact '+name)
        phases[phase]=read(run/phase/'summary.json')
    a=read(run/'enumerate/analysis.json');reference=read(run/'prepare/reference.json');catalog=read(run/'prepare/catalog.json');coverage={};results={};examples={}
    for d,c in catalog.items():
        result=read(run/'enumerate'/f'B{d}_cohorts.json');results[d]=result
        anchors={(x['ancestry']['anchor_depth'],tuple(x['ancestry']['target']),tuple(x['ancestry']['parent'])) for x in c['rows']}
        coverage[d]=dict(groups=len(c['rows']),pairs=c['physical_pairs'],attempted=result['attempted'],compatible=result['compatible'],incompatible=result['incompatible'],
            realizable_masks=a['by_depth'][d]['realizable_masks'],direct_copy_anchors=len(anchors),cohorts_with_repeated_direct_anchor=result['cohorts_with_repeated_direct_anchor'],
            original_exact_cohort_count=result['original_exact_cohort_count'])
        examples[d]={}
        for row in result['records']:
            if row['status']=='compatible':examples[d].setdefault(row['mask'],row['pair_indices'])
    witnesses={}
    for c in a['comparisons']:
        if c['after']!='24':continue
        before=c['before'];witnesses[before]={}
        for k in ('W','Z'):
            candidates=sorted((reference['orbits']['24']['assignments'][z]['scores'][k]-reference['orbits'][before]['assignments'][x]['scores'][k],x,z)
                for x in examples[before] for z in examples['24'])
            witnesses[before][k]={}
            for label,choice,bound in [('minimum',candidates[0],0),('maximum',candidates[-1],1)]:
                delta,x,z=choice;den=reference['by_depth']['24']['metrics'][k]['total_weight'];value=r.study.exact.rational(Fraction(delta,den)) if den else None
                r.require(value==c['metrics'][k]['delta_G_range'][bound],'Witness attains verified difference bound')
                masks={before:x,'24':z};pairs={d:examples[d][mask] for d,mask in masks.items()}
                ids={d:[i for block,j in zip(catalog[d]['blocks'],indices) for i in block['pairs'][j]] for d,indices in pairs.items()}
                witnesses[before][k][label]=dict(delta_S=delta,delta_residual_G=value,masks=masks,pair_indices=pairs,cohort_ids=ids)
    (out/'extreme_witnesses.json').write_text(json.dumps(witnesses,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    notes=dict(analysis=a,coverage=coverage,originals=reference['by_depth'],phase_summaries=phases,
        cost=dict(seconds=sum(s['elapsed_seconds'] for s in phases.values()),sampled_peak_rss_bytes=max(s['sampled_peak_rss_bytes'] for s in phases.values()),
            literal_P_calls=sum(phases['cert'+d]['literal_P_calls'] for d in r.study.DEPTHS),literal_context_bytes=sum(phases['cert'+d]['literal_context_bytes'] for d in r.study.DEPTHS),
            checked_source_queries=sum(phases['cert'+d]['checked_source_queries'] for d in r.study.DEPTHS)),
        unchanged_panel7_reference=True,physical_frequencies_are_not_independent_samples=True,external_review=False)
    (out/'readout_notes.json').write_text(json.dumps(notes,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.3));colors=['#177e89','#b66343','#765da3']
    for i,(d,color) in enumerate(zip(r.study.DEPTHS,colors)):
        m=a['by_depth'][d]['metrics']['W'];g=m['residual_G'];old=reference['by_depth'][d]['metrics']['W']['residual_G']['decimal'];y=2-i
        ax.plot([g['minimum']['decimal'],g['maximum']['decimal']],[y,y],color=color,linewidth=5,alpha=.55)
        ax.scatter(g['mean']['decimal'],y,color=color,s=65,label='Mitjana física' if i==0 else None,zorder=4)
        ax.scatter(old,y,color='#172a3d',s=65,marker='D',label='Original del cas 7' if i==0 else None,zorder=5)
    for i,before in enumerate(('22','23')):
        c=next(c for c in a['comparisons'] if c['before']==before and c['after']=='24');lo,hi=[v['decimal'] for v in c['metrics']['W']['delta_G_range']]
        old=reference['by_depth']['24']['metrics']['W']['residual_G']['decimal']-reference['by_depth'][before]['metrics']['W']['residual_G']['decimal']
        bx.plot([lo,hi],[1-i,1-i],color=colors[i],linewidth=5,alpha=.55);bx.scatter([lo,hi],[1-i,1-i],color=colors[i],s=45)
        bx.scatter(old,1-i,color='#172a3d',s=65,marker='D')
    for axis in (ax,bx):axis.axvline(0,color='#444',linestyle='--',linewidth=1);axis.grid(axis='y',alpha=.15)
    ax.set_yticks([2,1,0],['B22','B23','B24']);ax.set_ylim(-.6,2.6);ax.legend(loc='best',fontsize=9)
    ax.set_title('Residus en totes les cohorts compatibles',pad=15);ax.set_xlabel('Residu de G_W, referència fixa del cas 7')
    bx.set_yticks([1,0],['B24 − B22','B24 − B23']);bx.set_ylim(-.6,1.6);bx.set_title('Rang exacte de les diferències',pad=15);bx.set_xlabel('Diferència de residus W')
    fig.suptitle('B6cd · Robustesa de la inversió del cas 7',fontsize=16,weight='bold')
    fig.text(.5,.025,'Rangs exhaustius del banc fix, no intervals de confiança. Les cohorts comparteixen grups; no són rèpliques independents.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(out/'inversion_sensitivity.png',dpi=160);plt.close(fig)
    (out/'report_manifest.json').write_text(json.dumps(dict(status='completed',script_sha256=r.sha(Path(__file__)),inputs=inputs,artifacts={p.name:r.sha(p) for p in out.iterdir() if p.is_file()}),sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print('Strict inversion for all compatible representatives:',a['strict_inversion'])
    for d in r.study.DEPTHS:print('B'+d,coverage[d],a['by_depth'][d]['metrics']['W']['residual_G'])
    print('Cost:',notes['cost']);print('Report:',out)


if __name__=='__main__':main()
