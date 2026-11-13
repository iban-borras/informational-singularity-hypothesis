"""B6bn saved-only three-state figure and full-domain exact descriptive notes."""
import json
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_joint_weight_growth_b24 as r


def frac(v): return Fraction(v['numerator'],v['denominator'])
def read(p): return json.loads(p.read_text(encoding='utf-8'))


def main():
    out=r.BASE/'readout_20261102';folder=out/'figure';folder.mkdir(exist_ok=False)
    old_path=r.previous.BASE/'readout_20261102/analysis.json'
    first_path=r.previous.previous.BASE/'readout_20261102/analysis.json'
    a=read(out/'analysis.json');old=read(old_path);first=read(first_path)
    r.require(a['method_agreement'] and old['method_agreement'],'Verified historical assemblies')
    c=a['comparison'];new=a['B24'];rest=c['protected_copies']['analysis']
    signs={};within_shares={};support={}
    for name,d in c['domains'].items():
        delta=frac(d['mean_changes']['W']['delta']);within=frac(d['mean_changes']['W']['within_common'])
        within_shares[name]=r.study.previous.rational(within/delta) if delta else None
        support[name]={}
        for field in ('W','Z'):
            counts={s:dict(cells=0,successor_groups=0) for s in ('negative','equal','positive','gained','lost')}
            for row in d['cells']:
                v=row['delta_mean_'+field]
                s=row['support'] if row['support']!='common' else 'positive' if v['numerator']>0 else 'negative' if v['numerator']<0 else 'equal'
                counts[s]['cells']+=1;counts[s]['successor_groups']+=row['after']['L'] if row['after'] else 0
            r.require(sum(v['successor_groups'] for v in counts.values())==d['after']['L'],'All support mass retained')
            support[name][field]=counts
    analyses={'B22':first,'B23':old['B23'],'B24':new,'remainder_22_23':old['comparison']['protected_copies']['analysis'],'remainder_23_24':rest}
    for label,analysis in analyses.items():
        signs[label]={}
        for name,d in analysis['domains'].items():
            if not d['L']:continue
            signs[label][name]={}
            for metric in ('mean_R','mean_span'):
                result={s:[] for s in ('negative','equal','positive')}
                for row in d['ranks']:
                    diff=frac(row[metric+'_W'])-frac(row[metric]);result['positive' if diff>0 else 'negative' if diff<0 else 'equal'].append(row['rank'])
                signs[label][name][metric]=result
    x,y,z=(old['B23']['domains']['intrinsic'],new['domains']['intrinsic'],rest['domains']['intrinsic'])
    for field in ('L','W','Z'):r.require(y[field]==2*x[field]+z[field],'Protected target mixture')
    notes=dict(analysis_sha256=r.sha(out/'analysis.json'),B23_analysis_sha256=r.sha(old_path),B22_analysis_sha256=r.sha(first_path),
        within_common_fraction_of_W_mean_change=within_shares,complete_cell_signs_and_support=support,complete_rank_signs=signs,
        protected_rank2plus_mixture_verified=True,causal_attribution=False,independent_remainder=False)
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,indent=2,ensure_ascii=False);f.write('\n')
    colors=['#246b91','#d0923a','#31865b'];depths=[22,23,24]
    series=[analyses['B'+str(d)]['domains']['full'] for d in depths]
    fig,axes=plt.subplots(1,3,figsize=(15,5.8));fig.subplots_adjust(left=.07,right=.98,bottom=.25,top=.75,wspace=.35)
    values=[s['mean_W']['decimal'] for s in series]
    axes[0].plot(depths,values,'o-',color=colors[0]);axes[0].set(xticks=depths,xticklabels=['B22','B23','B24'],ylim=(89,107),ylabel='Operands propis per grup',title='Augment del pes mitjà · rang ≥ 2')
    for d,v in zip(depths,values):axes[0].annotate(f'{v:.3f}',(d,v),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
    changes=[old['comparison']['domains']['full']['mean_changes']['W'],c['domains']['full']['mean_changes']['W']]
    bottom=[0.,0.]
    for key,label,color in [('within_common','Dins de categories',colors[0]),('composition_common','Canvi de proporcions',colors[1]),('gained_support','Categories afegides',colors[2])]:
        values=[v[key]['decimal'] for v in changes];axes[1].bar([0,1],values,bottom=bottom,color=color,label=label,width=.5);bottom=[a+b for a,b in zip(bottom,values)]
    r.require(all(v['lost_support']['numerator']==0 for v in changes),'No omitted lost-support contribution')
    axes[1].set(xticks=[0,1],xticklabels=['B22 → B23','B23 → B24'],ylim=(0,7.8),ylabel='Contribució al canvi de W/L',title='Descomposició amb referència fixada')
    for i,v in enumerate(changes):axes[1].text(i,v['delta']['decimal']+.12,f"{100*float(frac(v['within_common'])/frac(v['delta'])):.2f}% dins",ha='center',fontsize=10)
    axes[1].legend(loc='upper left',fontsize=8,frameon=False)
    for key,label,color in [('mean_R','Per grup',colors[1]),('mean_R_W','Ponderat pel pes W',colors[0])]:
        axes[2].plot(depths,[s[key]['decimal'] for s in series],'o-',label=label,color=color)
    axes[2].set(xticks=depths,xticklabels=['B22','B23','B24'],ylim=(.548,.637),ylabel='Ascendents de màxim únic',title='Abast mitjà · rang ≥ 2');axes[2].legend(loc='center right',fontsize=9)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('B6bn · més pes per grup, amb un abast mitjà quasi estable',fontsize=16,y=.96)
    fig.text(.5,.865,'Tres estats històrics relacionats · mateixa definició · totes les cel·les verificades pels dos recomptes',ha='center',fontsize=10.5)
    fig.text(.07,.10,'Categories = extrem inferior, rang, abast i aturada. La descomposició és descriptiva, no causal.\nLes còpies protegides mantenen el seu W/Z; canvia la composició dins de les categories. Excepcions per rang en el readout.\nW és el pes propi del grup, no el dels ascendents. Tres estats relacionats no estableixen una llei universal.',fontsize=10)
    for ext in ('png','svg'):fig.savefig(folder/('B22_B23_B24_joint.'+ext),dpi=160)
    plt.close(fig)
    with (folder/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out/'analysis.json'),B23_analysis_sha256=r.sha(old_path),B22_analysis_sha256=r.sha(first_path),notes_sha256=r.sha(out/'readout_notes.json'),
            artifacts={p.name:r.sha(p) for p in folder.iterdir() if p.is_file()},scope='Saved verified cells only; all signs and protected copy mixture'),f,indent=2);f.write('\n')
    print(folder/'B22_B23_B24_joint.png')


if __name__=='__main__':main()
