"""B6be saved-record summary and static figure; no source parse or intervention."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'hsi_agents_project/results/hsi_v2/maximum_chains'
RUN=BASE/'fixed_crop_20261101'
OUT=BASE/'readout_20261101'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files=[RUN/'manifest.json',RUN/'census.json',RUN/'control_preparation.json',OUT/'manifest.json',OUT/'analysis.json',OUT/'verification.json']
    for folder in (RUN,OUT):
        m=json.loads((folder/'manifest.json').read_text())
        assert m['status']=='completed'
        for name,h in m['artifacts'].items():assert sha(folder/name)==h
    c=json.loads((RUN/'census.json').read_text());a=json.loads((OUT/'analysis.json').read_text())
    v=json.loads((OUT/'verification.json').read_text());assert v['status']=='verified'
    paths=c['paths'];anchors=c['anchor_suffixes'];s=c['summary'];w=a['control_preparation']['control']
    assert w and not w['historical_intervention_executed']
    by_stop={r['kind']:dict(sorted(Counter(p['edges'] for p in paths if p['termination']==r['kind']).items())) for r in s['terminations']}
    assert all(p['bottom_rank']==1 for p in paths)
    assert all(r['L']==sum(p['edges']>=r['rank']-1 for p in paths) for r in s['ranks'])
    n={r['start']:r for r in c['nodes']};barriers={}
    for role in ('short','long'):
        top=n[w['predictions'][role]['changed_source_ids'][-1]];parent=n[top['parent']]
        barriers[role]=dict(top_start=top['start'],top_rank=top['rank'],stop_parent_start=parent['start'],stop_parent_rank=parent['rank'],highest_sibling_rank=parent['rank']-1)
    notes=dict(schema='b6be-saved-notes-v1',posthoc_saved_records_only=True,source_parses=0,historical_interventions=0,
        length_by_stop=by_stop,all_chains_start_at_rank1=True,rank_profile_equals_chain_survival=True,
        nonleaf_groups_with_unique_maximum=s['T']-s['ranks'][0]['L'],
        anchor_distinct_paths=len({r['chain'] for r in anchors}),anchor_suffix_node_sum=sum(len(r['nodes']) for r in anchors),
        anchor_suffix_node_union=len({k for r in anchors for k in r['nodes']}),
        anchor_remaining=dict(sorted(Counter(r['remaining_edges'] for r in anchors).items())),
        anchor_stops=dict(sorted(Counter(r['termination'] for r in anchors).items())),
        max_internal_edges=max(p['edges'] for p in paths if p['termination']=='subordinate'),
        longest_paths=[p for p in paths if p['edges']==s['max_edges']],barriers=barriers,
        producer_output_bytes=sum(p.stat().st_size for p in RUN.iterdir() if p.is_file()))
    note_path=OUT/'readout_notes.json'
    with note_path.open('x',encoding='utf-8') as f:f.write(json.dumps(notes,indent=2,sort_keys=True)+'\n')
    figure=OUT/'figure';figure.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5.7),gridspec_kw={'width_ratios':[1.25,1]})
    fig.suptitle('B6be · Cadenes de dependència en la finestra fixa d’1 MiB',fontsize=17,y=.98)
    ax=axes[0];xs=list(range(s['max_edges']+1));inside=by_stop['subordinate']
    boundary=Counter(by_stop['top_level_boundary'])+Counter(by_stop['unmatched_open_boundary'])
    ax.bar([x-.19 for x in xs],[inside.get(x,0) for x in xs],width=.38,color='#246B82',label='Aturada davant d’una branca superior')
    ax.bar([x+.19 for x in xs],[boundary.get(x,0) for x in xs],width=.38,color='#C38322',label='Context exterior desconegut')
    ax.set_yscale('log');ax.set_ylim(.7,6000);ax.set_xticks(xs)
    ax.set_xlabel('Nombre d’enllaços de la cadena (0 = grup aïllat)')
    ax.set_ylabel('Nombre de cadenes · escala logarítmica')
    ax.set_title('Cens observat: 4.301 cadenes, 6.956 grups',pad=15)
    ax.legend(fontsize=9,loc='upper right');ax.grid(axis='y',alpha=.18)
    ax.text(.98,.56,'4.234 aturades internes\n67 límits de context\nCap empat de màxims',ha='right',va='top',transform=ax.transAxes,fontsize=11)
    ax=axes[1];roles=('short','long');colors=('#246B82','#7A5996')
    for i,role in enumerate(roles):
        ranks=[n[k]['rank'] for k in w['predictions'][role]['changed_source_ids']]
        ax.plot(ranks,[i]*len(ranks),color=colors[i],lw=4,marker='o',markersize=10)
        for rank in ranks:ax.annotate(f'{rank}→{rank-1}',(rank,i),xytext=(0,15),textcoords='offset points',ha='center',color=colors[i])
        ax.text(7.45,i,f'M = {len(ranks)}',va='center',fontweight='bold',color=colors[i])
    ax.set_xlim(2.5,8.6);ax.set_ylim(1.55,-.7);ax.set_xticks([3,4,5,6,7]);ax.set_yticks([0,1],['Curta','Llarga'])
    ax.set_xlabel('Rang original dels ascendents que canviarien')
    ax.set_title('Control preparat · NO executat',pad=15)
    ax.text(.5,-.19,'Mateixes còpies de 193 caràcters; donant comú de 179\nA = 8 en ambdós casos · TV predita = 1/6.956 en ambdós',ha='center',va='top',transform=ax.transAxes,fontsize=10)
    fig.text(.04,.02,'Dades locals: el perfil L és exactament la supervivència de les longituds de cadena. Cap llei universal ni contrast entre iteracions.',fontsize=10,color='#444444')
    fig.tight_layout(rect=(.015,.09,.99,.92));fig.savefig(figure/'maximum_chains.png',dpi=180);fig.savefig(figure/'maximum_chains.svg');plt.close(fig)
    manifest=dict(schema='b6be-saved-figure-v1',created_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(Path(__file__)),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},notes_sha256=sha(note_path),
        outputs={p.name:sha(p) for p in figure.iterdir() if p.is_file()},historical_interventions=0)
    (figure/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(dict(notes=str(note_path),figure=str(figure/'maximum_chains.png'),anchor_paths=notes['anchor_distinct_paths'],barriers=barriers)))


if __name__=='__main__':main()
