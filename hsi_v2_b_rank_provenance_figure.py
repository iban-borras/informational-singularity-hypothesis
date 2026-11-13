"""B6ax deterministic saved-data figure; selected containment is not H genealogy."""
from collections import Counter
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

import hsi_v2_b_rank_provenance as p


def main():
    readout=p.BASE/'readout_20261101';run=p.BASE/'B24_stage_locations_20261101'
    out=readout/'figures';out.mkdir(exist_ok=False)
    def read(path):return json.loads(path.read_text(encoding='utf-8'))
    a=read(readout/'analysis.json');forest=read(run/'inclusion.json')
    rows={r['id']:r for r in a['original_intervals']}
    parent={v['id']:v['parent'] for v in forest}
    children=Counter(v for v in parent.values() if v is not None)
    assert max(children.values())==1
    roots=sorted((k for k,v in parent.items() if v is None),key=lambda k:rows[k]['start'])
    chains=[]
    for key in roots:
        chain=[key]
        while any(v==chain[-1] for v in parent.values()):
            chain.append(next(k for k,v in parent.items() if v==chain[-1]))
        assert [rows[k]['rank'] for k in chain]==list(range(rows[key]['rank'],27,-1))
        chains.append(chain)
    assert sum(map(len,chains))==37
    summary=dict(selected_chains=chains,chain_length_counts=dict(Counter(map(len,chains))),
                 all_selected_relations_are_chains=True,not_full_H_genealogy=True)
    matrix=[[s['counts'][str(rank)] for s in a['stage_rank_matrix']] for rank in range(28,33)]
    fig,(ax,bx)=plt.subplots(2,1,figsize=(13,7.5),gridspec_kw={'height_ratios':[1,1.4]})
    cmap=ListedColormap(['#f1f3f5','#c4ddef','#82b9db','#3b83b5','#155481'])
    ax.imshow(matrix,aspect='auto',origin='lower',cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5,4.5],5))
    for i,row in enumerate(matrix):
        for j,value in enumerate(row):
            if value:ax.text(j,i,str(value),ha='center',va='center',color='white' if value>=3 else '#172b3a',fontsize=11)
    ax.set_xticks(range(37),['base']+[str(i) for i in range(36)],fontsize=8)
    ax.set_yticks(range(5),range(28,33));ax.set_ylabel('Rang global P')
    ax.set_xlabel('Etapa acumulada: base, marc inicial 0 i marcs transformats 1–35')
    ax.set_title('A · Recompte complet: 37 interiors a una etapa; 0 travessen unions',loc='left',fontsize=12)
    colors=plt.get_cmap('tab10')
    labels=[]
    for x,chain in enumerate(chains):
        top=rows[chain[0]];stage=int(top['attribution']['intersections'][0]['stage'].split('_')[1])
        ys=[rows[k]['rank'] for k in chain]
        bx.plot([x]*len(ys),ys,color=colors(stage-1),linewidth=2)
        bx.scatter([x]*len(ys),ys,s=70,color=colors(stage-1),zorder=3)
        labels.append(f'H{stage}\n{chain[0]}')
    bx.set_xticks(range(len(chains)),labels,fontsize=8)
    bx.set_yticks(range(28,33));bx.set_ylim(27.6,32.4);bx.set_xlim(-.6,len(chains)-.4)
    bx.set_ylabel('Rang global P');bx.grid(axis='y',alpha=.2)
    bx.set_xlabel('Cada columna és una cadena diferent, ordenada per la seua posició original')
    bx.set_title('B · Inclusió entre els grups seleccionats: 15 cadenes, 37 ocurrències',loc='left',fontsize=12)
    fig.suptitle('B6ax · On són els rangs nous de B24?',fontsize=16,y=.98)
    fig.text(.5,.025,'Hj identifica el marc acumulat, no el moment de creació. Les línies són inclusió dins de B24; no llinatges entre marcs.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.95),h_pad=2)
    for ext in ('png','svg'):fig.savefig(out/('stage_locations.'+ext),dpi=160)
    plt.close(fig)
    with (out/'visual_summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2);f.write('\n')
    manifest=dict(status='completed',generator_sha256=p.sha(p.Path(__file__)),
        inputs={str(f):p.sha(f) for f in (readout/'analysis.json',run/'inclusion.json')},
        artifacts={f.name:p.sha(f) for f in out.iterdir() if f.is_file()})
    with (out/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(json.dumps(summary))


if __name__=='__main__':main()
