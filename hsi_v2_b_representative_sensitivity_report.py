"""B6cb: exact physical-representative coverage and sensitivity figure."""
import json
from pathlib import Path
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_representative_sensitivity as r


def main():
    run=r.BASE/'B22_B23_B24_all_representatives_20261102';out=r.BASE/'readout_20261102';out.mkdir(exist_ok=False);inputs={};phases={}
    def read(p):inputs[p.relative_to(r.ROOT).as_posix()]=r.sha(p);return json.loads(p.read_text(encoding='utf-8'))
    for phase in r.PHASES:
        m=read(run/phase/'manifest.json');r.require(m['status']=='completed' and m['code']==r.code(),'Completed frozen phase')
        for name,h in m['artifacts'].items():r.require(r.sha(run/phase/name)==h,'Frozen artifact '+name)
        phases[phase]=read(run/phase/'summary.json')
    a=read(run/'enumerate/analysis.json');reference=read(run/'prepare/reference.json');catalog=read(run/'prepare/catalog.json');coverage={}
    for d,c in catalog.items():
        result=read(run/'enumerate'/f'B{d}_cohorts.json');anchors={(x['ancestry']['anchor_depth'],tuple(x['ancestry']['target']),tuple(x['ancestry']['parent'])) for x in c['rows']}
        coverage[d]=dict(groups=len(c['rows']),pairs=c['physical_pairs'],attempted=result['attempted'],compatible=result['compatible'],incompatible=result['incompatible'],
            realizable_masks=a['by_depth'][d]['realizable_masks'],direct_copy_anchors=len(anchors),cohorts_with_repeated_direct_anchor=result['cohorts_with_repeated_direct_anchor'],
            original_exact_cohort_count=result['original_exact_cohort_count'])
    notes=dict(analysis=a,coverage=coverage,originals=reference['by_depth'],phase_summaries=phases,
        cost=dict(seconds=sum(s['elapsed_seconds'] for s in phases.values()),sampled_peak_rss_bytes=max(s['sampled_peak_rss_bytes'] for s in phases.values()),
            literal_P_calls=sum(phases['cert'+d]['literal_P_calls'] for d in r.study.DEPTHS),literal_context_bytes=sum(phases['cert'+d]['literal_context_bytes'] for d in r.study.DEPTHS),
            checked_source_queries=sum(phases['cert'+d]['checked_source_queries'] for d in r.study.DEPTHS)),
        unchanged_uniform_reference=True,physical_frequencies_are_not_independent_samples=True,external_review=False)
    (out/'readout_notes.json').write_text(json.dumps(notes,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.8,5),gridspec_kw={'width_ratios':[1.25,1]});colors=['#177e89','#b66343','#765da3']
    for i,(d,color) in enumerate(zip(r.study.DEPTHS,colors)):
        m=a['by_depth'][d]['metrics']['W'];g=m['residual_G'];old=reference['by_depth'][d]['metrics']['W']['residual_G']['decimal'];y=2-i
        ax.plot([g['minimum']['decimal'],g['maximum']['decimal']],[y,y],color=color,linewidth=5,alpha=.55)
        ax.scatter([g['mean']['decimal']],[y],color=color,s=65,marker='o',label='Mitjana dels representants' if i==0 else None,zorder=4)
        ax.scatter([old],[y],color='#172a3d',s=65,marker='D',label='Representant original B6ca' if i==0 else None,zorder=5)
        start=0
        for kind,c in [('negative','#5c90b7'),('zero','#d3d6db'),('positive','#cd7458')]:
            fraction=m['residual_sign_fractions'][kind]['decimal'];bx.barh(y,fraction,left=start,color=c,height=.55,label=dict(negative='Negatiu',zero='Zero',positive='Positiu')[kind] if i==0 else None)
            if fraction>.08:bx.text(start+fraction/2,y,f'{100*fraction:.1f}%',ha='center',va='center',fontsize=10)
            start+=fraction
        bx.text(1.015,y,f"n={coverage[d]['compatible']:,}",va='center',fontsize=9)
    ax.axvline(0,color='#444',linestyle='--',linewidth=1);ax.set_yticks([2,1,0],['B22','B23','B24']);ax.set_ylim(-.6,2.6)
    ax.set_title('Rang exacte entre cohorts compatibles',pad=15);ax.set_xlabel('Residu de G_W respecte de la referència B6ca');ax.legend(loc='best',fontsize=9)
    bx.set_xlim(0,1.25);bx.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);bx.set_yticks([2,1,0],['B22','B23','B24']);bx.set_ylim(-.6,2.6)
    bx.set_title('Freqüència dels signes dins del banc',pad=15);bx.legend(loc='upper center',bbox_to_anchor=(.45,-.13),ncol=3,fontsize=9)
    fig.suptitle('B6cb · Sensibilitat als representants dels mateixos sis inventaris',fontsize=15,weight='bold')
    fig.text(.5,.02,'Enumeració exhaustiva del banc fix. Els rangs no són intervals de confiança; les cohorts comparteixen grups i no són independents.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.92]);fig.savefig(out/'representative_sensitivity.png',dpi=160);plt.close(fig)
    (out/'report_manifest.json').write_text(json.dumps(dict(status='completed',script_sha256=r.sha(Path(__file__)),inputs=inputs,artifacts={p.name:r.sha(p) for p in out.iterdir() if p.is_file()}),sort_keys=True,indent=2)+'\n',encoding='utf-8')
    for d in r.study.DEPTHS:
        m=a['by_depth'][d]['metrics']['W'];print('B'+d,coverage[d],'range',m['residual_G'],'signs',m['residual_sign_counts'],'invariant',m['original_sign_invariant'])
    print('Cost:',notes['cost']);print('Report:',out)


if __name__=='__main__':main()
