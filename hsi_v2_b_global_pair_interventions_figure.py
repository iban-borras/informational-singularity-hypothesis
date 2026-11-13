"""B6bj saved-only figure: observed propagation, scalar distance and full deltas."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_global_pair_interventions_readout as r


def main():
    out=r.BASE/'readout_20261102';folder=out/'figure';folder.mkdir(exist_ok=False)
    a=r.read(out/'analysis.json');assert a['status']=='verified-four-historical-interventions'
    labels=('control_unique','control_redundant','continuing_unique','continuing_redundant')
    rows={label:[v for v in a['arms'][label]['contrast']['per_rank'] if any(v[k] for k in ('L','W','Z'))] for label in labels}
    notes=dict(status='saved-measured-profile-synthesis',analysis_sha256=r.sha(out/'analysis.json'),historical_response_measured=True,
        rows=rows,observed_M={k:a['arms'][k]['M'] for k in labels},observed_D={k:a['arms'][k]['D'] for k in labels},
        continuing_rank3=next(v for v in rows['continuing_unique'] if v['rank']==3),
        all_redundant_LWZ_profiles_unchanged=all(not rows[k] for k in labels if k.endswith('redundant')),
        same_distance_does_not_identify_complete_profile=True,statistical_or_universal_claim=False)
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,indent=2,ensure_ascii=False);f.write('\n')
    fig,axes=plt.subplots(2,2,figsize=(12,8));fig.subplots_adjust(left=.085,right=.97,bottom=.13,top=.86,wspace=.3,hspace=.48)
    x=range(4);w=.34
    axes[0,0].bar([i-w/2 for i in x],[a['arms'][k]['M'] for k in labels],w,label='Ascendents canviats M',color='#246b91')
    axes[0,0].bar([i+w/2 for i in x],[a['arms'][k]['D'] for k in labels],w,label='Distància global D',color='#e3a64a')
    axes[0,0].set(xticks=list(x),xticklabels=['Control\núnic','Control\nredundant','Continuació\núnic','Continuació\nredundant'],yticks=[0,1,2],ylim=(0,2.6),title='Mateixa distància; abast diferent')
    axes[0,0].legend(fontsize=9,loc='upper left',ncols=2)
    for ax,key,title in ((axes[0,1],'L','ΔL · nombre de grups'),(axes[1,0],'W','ΔW · operands reduïts'),(axes[1,1],'Z','ΔZ · uns eliminats')):
        for label,name,color,style in [('control_unique','Control únic','#246b91','o-'),('continuing_unique','Continuació única','#31865b','s--')]:
            data={v['rank']:v[key] for v in a['arms'][label]['contrast']['per_rank']}
            ax.plot([2,3,4],[data[k] for k in (2,3,4)],style,label=name,color=color,linewidth=1.8,markersize=6)
            for k in (2,3,4):
                if label=='continuing_unique' and data[k]:ax.annotate(f'{data[k]:+d}',(k,data[k]),textcoords='offset points',xytext=(0,9 if data[k]>=0 else -17),ha='center',fontsize=10,color=color)
        ax.axhline(0,color='#777',linewidth=.7);ax.set(xticks=[2,3,4],xlabel='Rang / passada global P',title=title);ax.margins(y=.23);ax.legend(fontsize=9)
    for ax in axes.flat:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('B6bj · Quatre intercanvis executats sobre B22',fontsize=17,y=.97)
    fig.text(.5,.92,'Prediccions 1/0 i 2/0 verificades · Graph i Rope coincideixen en els cinc perfils complets',ha='center',fontsize=11)
    fig.text(.085,.045,'D = Σ |ΔL|. Tots els canvis fora dels rangs 2–4 són zero. Els dos braços redundants conserven L/W/Z.\nAl rang 3 del braç de continuació: ΔL = 0, però ΔW = +24 i ΔZ = +11. Igualacions dins de cada parell; A i donant difereixen entre parells.',fontsize=10)
    for ext in ('png','svg'):fig.savefig(folder/('propagation_profile.'+ext),dpi=160)
    plt.close(fig)
    with (folder/'manifest.json').open('x',encoding='utf-8') as f:json.dump(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out/'analysis.json'),
        notes_sha256=r.sha(out/'readout_notes.json'),artifacts={p.name:r.sha(p) for p in folder.iterdir() if p.is_file()},scope='observed saved finite interventions'),f,indent=2);f.write('\n')
    print(folder/'propagation_profile.png')


if __name__=='__main__':main()
