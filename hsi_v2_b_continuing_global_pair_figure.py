"""B6bi saved-only comparison and conditional anatomy; no source read or swap."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import hsi_v2_b_continuing_global_pair_readout as r


def main():
    out=r.BASE/'readout_20261102';folder=out/'figure';folder.mkdir(exist_ok=False)
    a=r.read(out/'analysis.json');assert a['verdict']=='admitted' and a['independently_certified_positive_witness']
    p=a['pair'];old=a['control']['pair'];cert=a['certificate'];u=p['unique'];d=p['donor'];q=p['continuation']['upper']
    upper=u['ancestors'][-3];donor_parent=d['ancestors'][-1]
    assert upper[2]>q['rank']+1 and donor_parent[2]>p['rank']+1
    assert old['words']['unique']==p['words']['unique'] and old['redundant']==p['redundant']
    assert p['rank']==2 and q['rank']==4 and cert['conditional_upper_rank_after_unique']==3
    common=lambda x,y:len({z[0] for z in x['ancestors']} & {z[0] for z in y['ancestors']})
    notes=dict(status='posthoc-saved-certificate-anatomy',analysis_sha256=r.sha(out/'analysis.json'),
        old_control_unchanged=True,same_literal_target_as_control=True,same_redundant_occurrence_as_control=True,
        old_A=old['A'],new_A=p['A'],old_moved_chars=old['moved_chars'],new_moved_chars=p['moved_chars'],
        unique_ancestors=len(u['ancestors']),redundant_ancestors=len(p['redundant']['ancestors']),donor_ancestors=len(d['ancestors']),
        shared_unique_donor=common(u,d),shared_redundant_donor=common(p['redundant'],d),
        unique_rank_path=[z[2] for z in reversed(u['ancestors'])],donor_rank_path=[z[2] for z in reversed(d['ancestors'])],
        next_above_q=dict(start=upper[0],stop=upper[1],rank=upper[2],other_child_rank=upper[2]-1,rank_gap_stops_propagation=True),
        donor_parent=dict(start=donor_parent[0],stop=donor_parent[1],rank=donor_parent[2],other_child_rank=donor_parent[2]-1,rank_gap_absorbs_insertion=True),
        conditional_changed_ancestor_counts=dict(unique=2,redundant=0),
        conditional_changed_unique_ancestor_starts=[u['parent']['start'],q['start']],
        conditional_L_delta_unique={'2':1,'4':-1},conditional_L_delta_redundant={},
        historical_swaps=0,treated_response_measured=False,selection_used_posthoc_stopping_analysis=False,
        inference='Generic rank recurrence; conditional deductions from certified complete paths, not intervention results')
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,indent=2,ensure_ascii=False);f.write('\n')
    fig,ax=plt.subplots(figsize=(11.5,7));ax.set(xlim=(0,11.5),ylim=(0,7));ax.axis('off')
    def box(x,y,text,color):
        ax.add_patch(FancyBboxPatch((x,y),4.3,.8,boxstyle='round,pad=.12',facecolor=color,edgecolor='#60717a',linewidth=.8))
        ax.text(x+2.15,y+.4,text,ha='center',va='center',fontsize=11)
    for x,title in ((.5,'B6bh · Control conservat'),(6.7,'B6bi · Segon parell')):
        ax.text(x+2.15,6.0,title,ha='center',fontsize=14,fontweight='bold')
    box(.5,4.6,'Ascendent 11 → 11\nUna altra branca de rang 10','#e8edf1')
    box(.5,3.1,'Pare 3 → 2\nLa baixada s’atura ací','#f8e3c7')
    box(.5,1.6,'Objectiu 2 substituït pel donant 1\nMateix objectiu de 193 caràcters','#dcecf5')
    box(6.7,4.6,'Ascendent 4 → 3\nÚnic màxim; altres branques ≤ 2','#dcebdd')
    box(6.7,3.1,'Pare 3 → 2\nLa baixada continua un nivell','#dcebdd')
    box(6.7,1.6,'Objectiu 2 substituït pel donant 1\nMateix objectiu de 193 caràcters','#dcecf5')
    for x in (.5,6.7):
        for y in (2.55,4.05):ax.annotate('',xy=(x+2.15,y+.4),xytext=(x+2.15,y),arrowprops=dict(arrowstyle='->',color='#567'))
    ax.text(8.85,5.65,'Després: rang 8, amb una altra branca 7 → aturada',ha='center',fontsize=9,color='#46555e')
    ax.text(2.65,.95,'A = 5 · 196 caràcters transportats',ha='center',fontsize=11)
    ax.text(8.85,.95,'A = 10 · 400 caràcters transportats',ha='center',fontsize=11)
    ax.text(5.75,6.65,'B22: dependència que s’atura i dependència que continua',ha='center',fontsize=16)
    fig.text(.045,.05,'Deduccions condicionals: cap intercanvi executat. Es mostren només els braços de màxim únic.\nCada parell té el seu donant comú i la seua A igualada; els braços redundants conserven el rang del pare.',fontsize=10,color='#333')
    fig.subplots_adjust(left=.01,right=.99,top=.98,bottom=.12)
    for suffix in ('png','svg'):fig.savefig(folder/('continuation.'+suffix),dpi=160)
    plt.close(fig)
    with (folder/'manifest.json').open('x',encoding='utf-8') as f:json.dump(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out/'analysis.json'),
        notes_sha256=r.sha(out/'readout_notes.json'),artifacts={p.name:r.sha(p) for p in folder.iterdir() if p.is_file()},scope='saved-only conditional anatomy, no response measured'),f,indent=2);f.write('\n')
    print(folder/'continuation.png')


if __name__=='__main__':main()
