"""B6ca descriptive common-law plot and exact readout ledger."""
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_matched_pair_assignments as r


def main():
    run=r.BASE/'B22_B23_B24_64_assignments_20261102';out=r.BASE/'readout_20261102';out.mkdir(exist_ok=False);inputs={}
    def read(p):inputs[p.relative_to(r.ROOT).as_posix()]=r.sha(p);return json.loads(p.read_text(encoding='utf-8'))
    summaries={}
    for phase in ('enumerate','verify'):
        m=read(run/phase/'manifest.json');r.require(m['status']=='completed' and m['code']==r.code(),'Completed frozen phase')
        for name,h in m['artifacts'].items():r.require(r.sha(run/phase/name)==h,'Frozen result '+name)
        summaries[phase]=read(run/phase/'summary.json')
    a=read(run/'enumerate/analysis.json');rows=read(run/'enumerate/cohorts.json');reference=a['orbits']['22'];den=sum(p['W'] for p in rows['22']);er=Fraction(sum(p['R'] for p in rows['22']),12)
    notes=dict(by_depth=a['by_depth'],comparisons=a['comparisons'],block_details=a['block_details'],same_original_orientations=a['same_original_orientations'],
        same_original_scores=a['same_original_scores'],same_reference_law=a['same_reference_law'],histograms=reference['histograms'],
        reference_totals=dict(slots=12,blocks=6,labelled_assignments=64,W=den,Z=sum(p['Z'] for p in rows['22']),sum_R=sum(p['R'] for p in rows['22'])),
        phase_summaries=summaries,cost=dict(seconds=sum(s['elapsed_seconds'] for s in summaries.values()),sampled_peak_rss_bytes=max(s['sampled_peak_rss_bytes'] for s in summaries.values())),
        selection_unchanged=True,historical_p_values=False,causal_composition_explanation=False,source_truth='immutable B6bz certificates reused; no new decoding')
    (out/'readout_notes.json').write_text(json.dumps(notes,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.8,5),gridspec_kw={'width_ratios':[1.2,1]})
    xs=[float(Fraction(p['score'],den)-er) for p in reference['histograms']['W']];ys=[p['count']/64 for p in reference['histograms']['W']]
    width=min((b-a for a,b in zip(xs,xs[1:])),default=.02)*.65;ax.bar(xs,ys,width=width,color='#c8dbe7',edgecolor='#527c99',label='Referència comuna (64 assignacions)')
    grouped=defaultdict(list)
    for d in r.study.DEPTHS:grouped[a['by_depth'][d]['metrics']['W']['position']['observed']].append(d)
    for (score,depths),color in zip(sorted(grouped.items()),['#177e89','#ab4d39','#775a9d']):
        ax.axvline(float(Fraction(score,den)-er),color=color,linewidth=2,label=' = '.join('B'+d for d in depths))
    ax.set_xlabel('G_W: abast ponderat − abast sense ponderar');ax.set_ylabel('Massa exacta de la referència');ax.set_title('Posicions originals i distribució comuna',pad=14);ax.legend(fontsize=8)
    values=[[float(Fraction(b['metrics'][d]['W']['residual_S']['numerator'],b['metrics'][d]['W']['residual_S']['denominator'])/den) for d in r.study.DEPTHS] for b in a['block_details']]
    vmax=max(abs(v) for row in values for v in row) or 1
    bx.imshow(values,cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='auto')
    for i,row in enumerate(values):
        for j,v in enumerate(row):bx.text(j,i,f'{v:+.5f}',ha='center',va='center',color='white' if abs(v)>.55*vmax else '#182b3d',fontsize=9)
    labels=[]
    for b in a['block_details']:
        q,region=b['key'];labels.append(f'Q{q+1} / '+dict(copy1='còpia 1',copy2='còpia 2',**{'outside-two-direct-copies':'fora de còpies'})[region])
    bx.set_yticks(range(6),labels);bx.set_xticks(range(3),['B22','B23','B24']);bx.set_title('Contribucions al residu global de G_W',pad=14)
    fig.suptitle('B6ca · Associació amb contingut i camí estructural igualats',fontsize=15,weight='bold')
    fig.text(.5,.02,'Mateixos 12 testimonis per iteració. Referència condicional descriptiva; no p-valors ni independència històrica assumida.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.92]);fig.savefig(out/'matched_assignment_contrast.png',dpi=160);plt.close(fig)
    (out/'report_manifest.json').write_text(json.dumps(dict(status='completed',script_sha256=r.sha(Path(__file__)),inputs=inputs,artifacts={p.name:r.sha(p) for p in out.iterdir() if p.is_file()}),sort_keys=True,indent=2)+'\n',encoding='utf-8')
    for d in r.study.DEPTHS:
        m=a['by_depth'][d]['metrics']['W'];print('B'+d,'mask',a['by_depth'][d]['original_mask'],'S',m['position']['observed'],'G',m['G']['original'],'residual',m['residual_G'],'position',m['position'])
    print('Equal orientations:',a['same_original_orientations'],'Equal scores:',a['same_original_scores'],'Cost:',notes['cost']);print('Report:',out)


if __name__=='__main__':main()
