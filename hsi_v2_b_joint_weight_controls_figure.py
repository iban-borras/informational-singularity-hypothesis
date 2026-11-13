"""B6bo saved-only witnesses, full-domain envelope notes and scientific figure."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_joint_weight_controls as r


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    out=r.BASE/'readout_20261102';run=r.BASE/'fixed_tree_20261102';folder=out/'figure';folder.mkdir(exist_ok=False)
    a=read(out/'analysis.json');r.require(read(out/'verification.json')['status']=='verified-all-synthetic-words','Verified complete grid')
    spec='r3_tied_maximum';data=read(run/(spec+'.json'));s=data['summary']['target']
    selected=[data['cases'][s[key]] for key in ('minimum_case','zero_case','maximum_case')]
    examples=[]
    for name,case in zip(('negative','zero','positive'),selected):
        target=next(x for x in case['descriptive']['domains']['intrinsic']['ranks'] if x['rank']==3)
        examples.append(dict(label=name,index=case['index'],assignment=case['assignment'],slot_weights=[v+1 for v in case['assignment']],
            target=target,source_sha256=case['source_sha256']))
        with (folder/(name+'.txt')).open('x',encoding='ascii') as f:f.write(case['word'])
    domains=[]
    for family in a['families']:
        for domain,envelopes in family['domains'].items():
            domains.append(dict(family=family['label'],domain=domain,envelopes=envelopes))
    notes=dict(analysis_sha256=r.sha(out/'analysis.json'),representative_family=spec,representative_source_sha256=r.sha(run/(spec+'.json')),
        representative_selection='Fixed rank3 tied family for readability; every family/domain/rank remains in full_envelopes',
        witnesses=examples,full_envelopes=domains,historical_null=False,enumeration_counts_are_probabilities=False)
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,indent=2,ensure_ascii=False);f.write('\n')
    colors=['#246b91','#7d7d7d','#b96325'];labels=['Negativa','Nul·la','Positiva']
    fig,axes=plt.subplots(1,3,figsize=(15,5.8));fig.subplots_adjust(left=.06,right=.98,bottom=.26,top=.74,wspace=.32)
    for example,color,label in zip(examples,colors,labels):
        axes[0].plot(range(5),example['slot_weights'],'o-',label=label,color=color,linewidth=1.4)
    axes[0].set(title='Mateixos cinc pesos, altres posicions',xlabel='Abast R del grup receptor',ylabel='W propi del grup',xticks=range(5),yticks=[1,2,4,8,16]);axes[0].legend(fontsize=9)
    values=[e['target']['mean_R_W']['decimal'] for e in examples]
    axes[1].bar(range(3),values,color=colors,width=.6)
    axes[1].axhline(2,color='#333333',linestyle='--',label='Abast per grup: 2')
    axes[1].set(title='El signe es pot invertir',ylabel='Abast mitjà ponderat per W',xticks=range(3),xticklabels=labels,ylim=(0,3.8))
    for i,v in enumerate(values):axes[1].text(i,v+.08,str(int(v)),ha='center',fontsize=12)
    axes[1].legend(fontsize=9,loc='upper left')
    # Rebuild each aggregate W curve from its saved weighted cells, not one copied curve.
    curves=[]
    for case,color,label,style in zip(selected,colors,labels,['o-','s--','x:']):
        ranks=sorted({v['rank'] for v in case['cells']});weights=[sum(v['W'] for v in case['cells'] if v['rank']==k) for k in ranks]
        curves.append((ranks,weights));axes[2].plot(ranks,weights,style,color=color,label=label,markersize=6,linewidth=1.4)
    r.require(curves[0]==curves[1]==curves[2],'All three aggregate curves coincide')
    axes[2].set(title='Perfil agregat: coincidència exacta',xlabel='Rang de reducció',ylabel='W total al rang',xticks=curves[0][0]);axes[2].legend(fontsize=9)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('B6bo · el perfil agregat no fixa l’associació entre pes i abast',fontsize=16,y=.96)
    fig.text(.5,.865,'Exemple sintètic de rang 3 i aturada per empat · arbre, rangs i inventaris de pesos idèntics',ha='center',fontsize=11)
    fig.text(.06,.105,'Centre: els 10 grups interns de rang 3, inclosos els 5 competidors fixos; L=10, W=36 i Z=26 en els tres casos.\nEls perfils complets L/W/Z coincideixen en totes les passades. Figura: 3 testimonis de les 120 assignacions d’aquesta família.\nResultat complet: 15 famílies verificades. És un control de possibilitat estructural; no una distribució nul·la històrica.',fontsize=10)
    for ext in ('png','svg'):fig.savefig(folder/('fixed_tree_weight_reach.'+ext),dpi=160)
    plt.close(fig)
    with (folder/'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out/'analysis.json'),notes_sha256=r.sha(out/'readout_notes.json'),
            source_sha256=r.sha(run/(spec+'.json')),artifacts={p.name:r.sha(p) for p in folder.iterdir() if p.is_file()}),f,indent=2);f.write('\n')
    print(folder/'fixed_tree_weight_reach.png')


if __name__=='__main__':main()
