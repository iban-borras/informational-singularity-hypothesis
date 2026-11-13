"""B6bl saved-only figure and exact within-rank / rank-mixture accounting."""
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import hsi_v2_b_joint_chain_weights as r


def fraction(q): return Fraction(q['numerator'],q['denominator'])


def main():
    out=r.BASE/'readout_20261102';folder=out/'figure';folder.mkdir(exist_ok=False)
    a=json.loads((out/'analysis.json').read_text(encoding='utf-8'));require=r.require
    require(a['method_agreement'],'Verified complete joint assembly')
    decompositions={};signs={}
    for name,d in a['domains'].items():
        decompositions[name]={};signs[name]={}
        for metric in ('mean_R','mean_span'):
            within=sum(Fraction(q['W'],d['W'])*(fraction(q[metric+'_W'])-fraction(q[metric])) for q in d['ranks'])
            mixture=sum((Fraction(q['W'],d['W'])-Fraction(q['L'],d['L']))*fraction(q[metric]) for q in d['ranks'])
            delta=fraction(d[metric+'_W'])-fraction(d[metric]);require(within+mixture==delta,'Exact within/between identity')
            decompositions[name][metric]={k:r.study.ratio(v.numerator,v.denominator) for k,v in (('within',within),('rank_mixture',mixture),('total',delta))}
            sign={key:[] for key in ('negative','equal','positive')}
            for q in d['ranks']:
                diff=fraction(q[metric+'_W'])-fraction(q[metric]);sign['positive' if diff>0 else 'negative' if diff<0 else 'equal'].append(q['rank'])
            signs[name][metric]=sign
    full=a['domains']['full'];covered=sum(q['L'] for q in full['ranks'] if 2<=q['rank']<=16)
    notes=dict(analysis_sha256=r.sha(out/'analysis.json'),descriptive_post_readout_accounting=True,
        within_rank_and_rank_mixture=decompositions,complete_rank_signs=signs,
        rank2_to16_groups=covered,rank2_to16_fraction=r.study.ratio(covered,full['L']),remaining_high_rank_groups=full['L']-covered,
        scope='Exact algebra on all saved ranks; no new historical statistic selection, intervention or significance test')
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,indent=2,ensure_ascii=False);f.write('\n')
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.8));fig.subplots_adjust(left=.085,right=.97,bottom=.25,top=.75,wspace=.32)
    rank2=next(q for q in full['ranks'] if q['rank']==2)
    axes[0].plot([q['reach'] for q in rank2['by_reach']],
        [q['mean_W']['decimal'] if q['mean_W'] else float('nan') for q in rank2['by_reach']],'o-',color='#246b91',markersize=4)
    axes[0].set(title='Exemple complet: grups de rang 2',xlabel='R · ascendents únics per damunt',
        ylabel='W mitjà · operands reduïts',xticks=range(0,26,5))
    axes[0].annotate('Cua escassa:\n140 objectius amb R ≥ 15',xy=(17,33.333333),xytext=(13,58),
                     arrowprops=dict(arrowstyle='-',color='#777'),fontsize=9)
    selected=[q for q in rank2['by_reach'] if q['reach']>=15];require(sum(q['L'] for q in selected)==140,'Displayed tail count')
    d=decompositions['full']['mean_span'];vals=[d[k]['decimal'] for k in ('within','rank_mixture','total')]
    axes[1].bar(range(3),vals,color=['#246b91','#d0923a','#31865b'],width=.6)
    axes[1].axhline(0,color='#777',linewidth=.8)
    axes[1].set(title='Llargària completa: una inversió agregada',ylabel='Mitjana ponderada per W − mitjana per grup',
        xticks=range(3),xticklabels=['Dins de\ncada rang','Canvi de pes\nentre rangs','Diferència\ntotal'],ylim=(-.09,.20))
    for i,v in enumerate(vals):axes[1].text(i,v+(.008 if v>0 else -.009),f'{v:+.6f}',ha='center',va='bottom' if v>0 else 'top',fontsize=10)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('B6bl · Pes i dependència: cal separar rang i direcció',fontsize=17,y=.96)
    fig.text(.5,.865,'B22 complet · 1.181 cel·les conjuntes · dues agregacions coincidents sobre el mateix bosc comprimit',ha='center',fontsize=10.5)
    fig.text(.085,.095,'Esquerra: tots els R del rang 2; R=24 és buit i no té mitjana. Les línies uneixen valors, sense ajust.\nDreta: identitat exacta sobre tots els rangs ≥2. La llargària completa és t−b; l’abast superior és R=t−r.\nW és el pes propi del grup. No és el pes dels ascendents afectats ni una intervenció causal.',fontsize=10)
    for ext in ('png','svg'):fig.savefig(folder/('joint_weights.'+ext),dpi=160)
    plt.close(fig)
    with (folder/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out/'analysis.json'),notes_sha256=r.sha(out/'readout_notes.json'),
            artifacts={p.name:r.sha(p) for p in folder.iterdir() if p.is_file()},scope='Saved finite descriptive means and exact algebra'),f,indent=2);f.write('\n')
    print(folder/'joint_weights.png')


if __name__=='__main__':main()
