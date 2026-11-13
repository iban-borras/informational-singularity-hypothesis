"""B6bh saved-only witness anatomy; conditional rank reasoning, no intervention."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import hsi_v2_b_matched_global_pair_readout as r


def main():
    out=r.BASE/'readout_20261102';folder=out/'figure';folder.mkdir(exist_ok=False)
    a=r.read(out/'analysis.json');assert a['verdict']=='admitted' and a['independently_certified_positive_witness'];p=a['pair']
    rows={}
    for role in ('unique','redundant'):
        x=p[role];parent=x['parent'];upper=x['ancestors'][-2][2] if len(x['ancestors'])>=2 else None
        rows[role]=dict(target_interval=[x['start'],x['stop']],parent_interval=[parent['start'],parent['stop']],
            target_chars=x['chars'],target_rank=x['rank'],parent_rank=parent['rank'],parent_chars=parent['chars'],
            maximal_children=parent['maximal_children'],finite_ancestor_ranks=[z[2] for z in reversed(x['ancestors'])],
            next_ancestor_rank=upper,other_child_of_next_ancestor_rank=upper-1 if upper and upper>parent['rank']+1 else None,
            rank_gap_proves_stop_above_parent=bool(upper and upper>parent['rank']+1),boundary=x['boundary'])
    notes=dict(status='posthoc-saved-witness-anatomy',source_depth=22,rows=rows,A=p['A'],moved_chars=p['moved_chars'],
        donor_interval=[p['donor']['start'],p['donor']['stop']],donor_rank=p['donor']['rank'],donor_has_no_finite_ancestors=not p['donor']['ancestors'],
        actual_historical_response_measured=False,conditional_immediate_parent_rank_after_swap=dict(unique=p['rank'],redundant=p['rank']+1),
        selection_used_this_anatomy=False,analysis_sha256=r.sha(out/'analysis.json'))
    target=out/'readout_notes.json';assert not target.exists();target.write_text(json.dumps(notes,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(11,6.4));ax.set(xlim=(0,11),ylim=(0,6.4));ax.axis('off')
    def box(x,y,text,color,w=3.5):
        ax.add_patch(FancyBboxPatch((x,y),w,.75,boxstyle='round,pad=.12',facecolor=color,edgecolor='#567',linewidth=.8))
        ax.text(x+w/2,y+.375,text,ha='center',va='center',fontsize=11)
    for x,role,label in [(1,'unique','Màxim únic'),(6.5,'redundant','Màxim redundant')]:
        row=rows[role];upper=row['next_ancestor_rank'];competitor=row['other_child_of_next_ancestor_rank']
        ax.text(x+1.75,5.3,label,ha='center',fontsize=15,fontweight='bold')
        box(x,3.85,f'Ascendent de rang {upper}\nTé una altra branca de rang {competitor}','#e7eef1')
        box(x,2.45,f'Pare de rang 3\n{row["maximal_children"]} fill(s) de rang màxim 2','#eef3df')
        box(x,1.05,'Objectiu de rang 2\n193 caràcters · AND = 0','#dcecf5')
        for y in (1.95,3.35):ax.annotate('',xy=(x+1.75,y+.42),xytext=(x+1.75,y-.13),arrowprops=dict(arrowstyle='->',color='#567'))
    ax.text(5.5,.6,'Mateixa paraula objectiu · Mateix donant (0), rang 1 · A = 5 en els dos braços',ha='center',fontsize=11)
    ax.text(5.5,6.05,'B6bh · Parell històric certificat en B22',ha='center',fontsize=17)
    fig.text(.05,.035,'Esquema parcial dels rangs originals; omet altres fills, bits i ascendents.\nEls salts a 11 i 7 impedeixen propagar una baixada del pare 3 a 2. Cap intercanvi executat.',fontsize=10,color='#444')
    fig.subplots_adjust(left=.01,right=.99,top=.98,bottom=.14)
    for suffix in ('png','svg'):fig.savefig(folder/('matched_pair.'+suffix),dpi=170)
    plt.close(fig)
    (folder/'manifest.json').write_text(json.dumps(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out/'analysis.json'),
        notes_sha256=r.sha(target),artifacts={f.name:r.sha(f) for f in folder.iterdir() if f.is_file()},scope='saved source anatomy; no treated outcome'),indent=2)+'\n',encoding='utf-8')
    print(folder/'matched_pair.png')


if __name__=='__main__':main()
