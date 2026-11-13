"""B6bf figure and cost notes from verified artifacts only; no source replay."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'hsi_agents_project/results/hsi_v2/chain_interventions'
RUN,OUT=BASE/'frozen_pair_20261102',BASE/'readout_20261102'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for folder in (RUN,OUT):
        m=json.loads((folder/'manifest.json').read_text());assert m['status']=='completed'
        for name,h in m['artifacts'].items():assert sha(folder/name)==h
    a=json.loads((OUT/'analysis.json').read_text());v=json.loads((OUT/'verification.json').read_text())
    costs=json.loads((RUN/'measurements.json').read_text());assert v['status']=='verified'
    arms=a['arms'];notes=dict(schema='b6bf-saved-readout-notes-v1',saved_records_only=True,source_replays=0,
        producer_output_bytes=sum(p.stat().st_size for p in RUN.iterdir() if p.is_file()),
        engine_P_calls=sum(len(c['per_pass']) for c in costs),
        maximum_Graph_nodes=max(c['largest_arena_nodes'] for c in costs if c['engine']=='Graph-collected'),
        maximum_Rope_nodes=max(c['final_arena_nodes'] for c in costs if c['engine']=='Rope'),
        full_delta_tables={k:r['contrast']['per_rank'] for k,r in arms.items()},
        boundary_certificates={k:r['barrier'] for k,r in arms.items()},historical_interventions=2,
        prediction_verdict=a['verdict'],terminal_claim='counts only; no literal terminal-word certificate')
    note=OUT/'readout_notes.json'
    if note.exists():assert json.loads(note.read_text())==notes
    else:
        with note.open('x',encoding='utf-8') as f:f.write(json.dumps(notes,indent=2,sort_keys=True)+'\n')
    folder=OUT/'figure_v2';folder.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.7,5.4));colors={'short':'#246B82','long':'#7A5996'};labels={'short':'Intercanvi curt','long':'Intercanvi llarg'}
    fig.suptitle('B6bf · Dos intercanvis executats: diferent recorregut, mateixa distància',fontsize=16,y=.98)
    ax=axes[0]
    for i,role in enumerate(('short','long')):
        arm=arms[role];steps=sorted(arm['rank_steps'],key=lambda r:r[1]);ranks=[r[1] for r in steps]
        ax.plot(ranks,[i]*len(ranks),color=colors[role],lw=4,marker='o',markersize=9)
        for _,old,new in steps:ax.annotate(f'{old}→{new}',(old,i),xytext=(0,15),textcoords='offset points',ha='center',color=colors[role])
        ax.text(7.6,i,f'M = {arm["M"]}',color=colors[role],fontweight='bold',va='center')
    ax.set_xlim(2.5,8.8);ax.set_ylim(1.6,-.7);ax.set_yticks([0,1],['Curt','Llarg']);ax.set_xticks([3,4,5,6,7])
    ax.set_title('Canvis observats per identitat',pad=16);ax.set_xlabel('Rang original dels ascendents que baixen')
    ax=axes[1]
    for i,role in enumerate(('short','long')):
        rows=arms[role]['contrast']['per_rank'];ax.bar([r['rank']+(-.18 if i==0 else .18) for r in rows],
            [r['L'] for r in rows],width=.36,color=colors[role],label=labels[role])
    ax.axhline(0,color='#444444',lw=.8);ax.set_xticks(range(1,11));ax.set_yticks([-1,0,1]);ax.set_ylim(-1.45,1.6)
    ax.set_title('Perfils diferents: canvi respecte al factual',pad=16)
    ax.set_xlabel('Rang');ax.set_ylabel('ΔL · canvi en el nombre de grups');ax.legend(fontsize=10,loc='upper right');ax.grid(axis='y',alpha=.15)
    fig.text(.27,.13,'Primers ascendents intactes: rang 7 (curt) i rang 9 (llarg)',ha='center',fontsize=10)
    fig.text(.76,.13,'D = 2 i TV = 1/6.956 ≈ 0,014376% en tots dos braços',ha='center',fontsize=10)
    fig.text(.5,.025,'A = 8 en cada braç · Prediccions de B6be verificades amb Graph, Rope i P literal · Cas local; sense inferència universal.',ha='center',fontsize=10,color='#444444')
    fig.tight_layout(rect=(.01,.20,.99,.92))
    for ext in ('png','svg'):fig.savefig(folder/('chain_interventions.'+ext),dpi=180)
    plt.close(fig)
    files=[RUN/'manifest.json',RUN/'measurements.json',OUT/'manifest.json',OUT/'analysis.json',OUT/'verification.json']
    manifest=dict(schema='b6bf-saved-figure-v1',created_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(Path(__file__)),
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},notes_sha256=sha(note),outputs={f.name:sha(f) for f in folder.iterdir() if f.is_file()},source_replays=0)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(str(folder/'chain_interventions.png'))


if __name__=='__main__':main()
