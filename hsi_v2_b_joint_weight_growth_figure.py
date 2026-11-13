"""B6bm saved-only comparison figure and complete descriptive sign accounting."""
import json
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_joint_weight_growth as r


def frac(v):return Fraction(v['numerator'],v['denominator'])


def main():
    out=r.BASE/'readout_20261102';folder=out/'figure';folder.mkdir(exist_ok=False)
    a=json.loads((out/'analysis.json').read_text());old=json.loads((r.previous.BASE/'readout_20261102/analysis.json').read_text())
    r.require(a['method_agreement'],'Verified new joint cells');c=a['comparison'];new=a['B23']
    signs={};within_shares={};support={}
    for name,d in c['domains'].items():
        delta=frac(d['mean_changes']['W']['delta']);within=frac(d['mean_changes']['W']['within_common'])
        within_shares[name]=r.study.rational(within/delta) if delta else None
        support[name]={}
        for field in ('W','Z'):
            counts={s:dict(cells=0,successor_groups=0) for s in ('negative','equal','positive','gained','lost')}
            for row in d['cells']:
                v=row['delta_mean_'+field]
                s=row['support'] if row['support']!='common' else 'positive' if v['numerator']>0 else 'negative' if v['numerator']<0 else 'equal'
                counts[s]['cells']+=1;counts[s]['successor_groups']+=row['after']['L'] if row['after'] else 0
            support[name][field]=counts
    rest=c['protected_copies']['analysis']
    for label,analysis in (('B22',old),('B23',new),('protected_remainder',rest)):
        signs[label]={}
        for name,d in analysis['domains'].items():
            if not d['L']:continue
            signs[label][name]={}
            for metric in ('mean_R','mean_span'):
                result={s:[] for s in ('negative','equal','positive')}
                for row in d['ranks']:
                    diff=frac(row[metric+'_W'])-frac(row[metric]);result['positive' if diff>0 else 'negative' if diff<0 else 'equal'].append(row['rank'])
                signs[label][name][metric]=result
    x,y,z=(old['domains']['intrinsic'],new['domains']['intrinsic'],rest['domains']['intrinsic'])
    for field in ('L','W','Z'):r.require(y[field]==2*x[field]+z[field],'Protected target mixture identity')
    notes=dict(analysis_sha256=r.sha(out/'analysis.json'),old_analysis_sha256=r.sha(r.previous.BASE/'readout_20261102/analysis.json'),
        within_common_fraction_of_W_mean_change=within_shares,complete_cell_signs_and_support=support,complete_rank_signs=signs,
        protected_rank2plus_mixture_verified=True,causal_attribution=False,independent_remainder=False)
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,indent=2,ensure_ascii=False);f.write('\n')
    fig,axes=plt.subplots(1,3,figsize=(15,5.5));fig.subplots_adjust(left=.06,right=.98,bottom=.25,top=.75,wspace=.35)
    for label,data,color,style in (('B22',old,'#246b91','o-'),('B23',new,'#d0923a','s--')):
        row=next(v for v in data['domains']['full']['ranks'] if v['rank']==2)
        axes[0].plot([v['reach'] for v in row['by_reach']],[v['mean_W']['decimal'] if v['mean_W'] else float('nan') for v in row['by_reach']],
                     style,color=color,label=label,markersize=3,linewidth=1.3)
    axes[0].set(title='Rang 2 · perfil complet de W segons R',xlabel='R · abast superior',ylabel='Operands propis per grup',xticks=range(0,26,5))
    axes[0].legend(fontsize=9)
    change=c['domains']['full']['mean_changes']['W'];keys=('within_common','composition_common','gained_support')
    values=[change[k]['decimal'] for k in keys];axes[1].bar(range(3),values,color=['#246b91','#d0923a','#31865b'],width=.65)
    axes[1].set(title='Augment del W mitjà · rang ≥ 2',ylabel='Contribució al canvi de W/L',xticks=range(3),
        xticklabels=['Dins de\ncategories','Canvi de\nproporcions','Categories\nafigides'],ylim=(0,6.6))
    for i,v in enumerate(values):axes[1].text(i,v+.15,f'{v:.6f}',ha='center',fontsize=9)
    vals=[v['mean_W']['decimal'] for v in (x,y,z)];axes[2].bar(range(3),vals,color=['#246b91','#d0923a','#31865b'],width=.65)
    axes[2].set(title='Cadenes internes · rang ≥ 2',ylabel='Operands propis per grup',xticks=range(3),
        xticklabels=['B22','B23','Resta de\ndues còpies'],ylim=(0,135))
    for i,v in enumerate(vals):axes[2].text(i,v+3,f'{v:.3f}',ha='center',fontsize=9)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('B6bm · B23 augmenta el pes dins de categories ja presents en B22',fontsize=16,y=.96)
    fig.text(.5,.865,'Mateixes definicions i límits · totes les cel·les verificades · comparació descriptiva de dos estats relacionats',ha='center',fontsize=10.5)
    fig.text(.06,.10,'Categories = extrem inferior, rang, abast i aturada. Descomposició amb la referència fixada en el protocol; no és causal.\nLes cues de l’esquerra tenen poques ocurrències. La resta de la dreta només cobreix cadenes internes i pot contindre més còpies.\nW és el pes del grup, no el dels ascendents afectats. No s’ha executat B24 ni una nova intervenció.',fontsize=10)
    for ext in ('png','svg'):fig.savefig(folder/('B22_B23_joint.'+ext),dpi=160)
    plt.close(fig)
    with (folder/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out/'analysis.json'),notes_sha256=r.sha(out/'readout_notes.json'),
            artifacts={p.name:r.sha(p) for p in folder.iterdir() if p.is_file()},scope='Saved joint totals, all support signs and exact copy mixture'),f,indent=2);f.write('\n')
    print(folder/'B22_B23_joint.png')


if __name__=='__main__':main()
