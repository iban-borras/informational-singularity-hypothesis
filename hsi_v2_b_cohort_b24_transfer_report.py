"""B6bx post-run comparison: finite cohort references, not longitudinal lineages."""
from fractions import Fraction
from collections import Counter
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import hsi_v2_b_cohort_b24_transfer as runner


def main():
    root=runner.BASE/'B24_Q_QP_20261102';middle=runner.previous.BASE/'B23_Q_QP_20261102';old=runner.previous.previous.BASE/'B22_Q_QP_20261102';out=runner.BASE/'readout_20261102'
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    runner.require(read(root/'verify/verification.json')['status']=='verified','B24 verification complete')
    inputs=[old/'manifest.json',*[folder/phase/'manifest.json' for folder in (middle,root) for phase in runner.LIMITS['phases']]]
    for p in inputs:
        for name,h in read(p)['artifacts'].items():runner.require(runner.sha(p.parent/name)==h,'Saved result '+name)
    out.mkdir(exist_ok=False);records=[];comparisons=[]
    for depth,folder in ((22,old),(23,middle/'laws'),(24,root/'laws')):
        cohorts=read(folder/'cohorts.json');analysis=read(folder/'analysis.json')
        for c,(rows,a) in enumerate(zip(cohorts,analysis['cohorts'])):
            shifts=[]
            for q in range(4):
                part=[r for r in rows if r['quarter']==q];blocks=runner.study.laws.groups(part,'quarters_provenance')
                Q=runner.study.laws.prior.reference_moments(part,'W')[0]
                QP=sum((runner.study.laws.prior.reference_moments(b['rows'],'W')[0] for b in blocks),Fraction())
                identity=None
                if len(blocks)==2:
                    x,z=[b['rows'] for b in blocks];nx,nz=len(x),len(z)
                    dw=Fraction(sum(r['W'] for r in x),nx)-Fraction(sum(r['W'] for r in z),nz)
                    dr=Fraction(sum(r['R'] for r in x),nx)-Fraction(sum(r['R'] for r in z),nz)
                    factor=Fraction(nx*nz,nx+nz);runner.require(factor*dw*dr==QP-Q,'Two-block mean shift identity')
                    identity={k:runner.study.laws.prior.rational(v) for k,v in dict(factor=factor,mean_weight_difference=dw,mean_reach_difference=dr).items()}
                shifts.append(dict(quarter=q+1,shift=runner.study.laws.prior.rational(QP-Q),two_block_identity=identity,
                    blocks=[dict(region=b['key'][1],n=len(b['rows']),sum_W=sum(r['W'] for r in b['rows']),sum_R=sum(r['R'] for r in b['rows'])) for b in blocks]))
            total=sum((Fraction(r['shift']['numerator'],r['shift']['denominator']) for r in shifts),Fraction())
            runner.require(runner.study.laws.prior.rational(total)==a['decomposition']['W']['S']['provenance_mean_shift'],'All quarter shifts sum to frozen balance')
            comparisons.append(dict(depth=depth,cohort=c+1,laws=a['laws'],decomposition=a['decomposition'],quarter_mean_shift=shifts))
            records.append(dict(label=f'B{depth} · cohort {c+1}',Q=100*a['laws']['quarters']['W']['position']['inclusive_lower']['decimal'],
                QP=100*a['laws']['quarters_provenance']['W']['position']['inclusive_lower']['decimal'],residual=a['decomposition']['W']['G']['residual_after_provenance']['decimal']))
    fig,(left,right)=plt.subplots(1,2,figsize=(12,7.2),gridspec_kw={'width_ratios':[1.5,1]},layout='constrained')
    for i,r in enumerate(records):
        y=5-i;left.annotate('',xy=(r['QP'],y),xytext=(r['Q'],y),arrowprops=dict(arrowstyle='->',color='#8e989d',lw=1.5))
        left.scatter(r['Q'],y,s=65,color='#246a99',zorder=3);left.scatter(r['QP'],y,s=65,color='#cf7629',zorder=4)
        left.text(r['Q'],y-.21,f'{r["Q"]:.2f}%'.replace('.',','),ha='center',color='#246a99',fontsize=10)
        left.text(r['QP'],y+.19,f'{r["QP"]:.2f}%'.replace('.',','),ha='center',color='#b26523',fontsize=10)
        value=r['residual'];right.barh(y,value,height=.34,color='#548971' if value>=0 else '#9c6974')
        right.text(value+(.001 if value>=0 else -.001),y,f'{value:+.5f}'.replace('.',','),ha='left' if value>=0 else 'right',va='center',fontsize=10)
    left.set_yticks(range(6),[r['label'] for r in reversed(records)]);left.set_xlim(0,100);left.set_xlabel('Massa d’assignacions amb associació ≤ original (%)')
    left.set_title('Posició condicional del pes W',fontsize=13);left.grid(axis='x',alpha=.15)
    left.legend([Line2D([],[],marker='o',ls='',color=c) for c in ('#246a99','#cf7629')],['Q · quarts','QP · quart i procedència'],loc='lower right',frameon=False)
    right.axvline(0,color='#555555',lw=1);extent=max(abs(r['residual']) for r in records);right.set_xlim(-extent*1.65,extent*1.65);right.set_yticks([]);right.set_xlabel('G original − mitjana de G sota QP')
    right.set_title('Residu després de conservar la procedència',fontsize=12)
    for ax in (left,right):
        ax.set_ylim(-.55,5.5);ax.spines[['top','right']].set_visible(False)
        for y in (1.5,3.5):ax.axhline(y,color='#c9c9c9',ls='--',lw=1)
    fig.suptitle('B22 → B23 → B24: associació pes–abast sota Q i QP',fontsize=17)
    fig.supxlabel('Cohorts noves amb la mateixa regla · No són els mateixos llinatges · Posicions descriptives, no p-valors HSI',fontsize=10)
    fig.savefig(out/'B22_B23_B24_conditional_comparison.png',dpi=180);plt.close(fig)
    chosen=read(root/'select/selection.json');coverage=read(root/'select/coverage.json')
    notes=dict(scope='descriptive B22/B23/B24 comparison; quarter mean-shift identity is post-run exact algebra, no new inferential statistic',comparisons=comparisons,
        local_compatible_per_quarter=[sum(s['local_compatible_occurrences'] for s in chosen['strata'] if s['stratum']//8==q) for q in range(4)],
        union_target_words=len({r['word'] for cohort in chosen['cohorts'] for r in cohort}),union_physical_targets=len({r['source']['start'] for cohort in chosen['cohorts'] for r in cohort}),
        union_protected_canonical_targets=len({tuple(r['provenance']['canonical_target']) for cohort in chosen['cohorts'] for r in cohort if r['provenance']['protected']}),
        union_support_targets=len({r['source']['start'] for cohort in chosen['supports'] for r in cohort}),slot_attempt_counts=dict(Counter(str(r['attempts']) for r in chosen['slots'])),
        coverage=coverage,stage_bytes={phase:sum(p.stat().st_size for p in (root/phase).iterdir() if p.is_file()) for phase in runner.LIMITS['phases']},
        direct_copy_families_note='Protected canonical keys plus unprotected physical singletons; not independent genealogical families.')
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,ensure_ascii=False,indent=2);f.write('\n')
    with (out/'report_manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=runner.sha(Path(__file__)),inputs={p.relative_to(runner.ROOT).as_posix():runner.sha(p) for p in inputs},
            artifacts={name:runner.sha(out/name) for name in ('readout_notes.json','B22_B23_B24_conditional_comparison.png')}),f,indent=2);f.write('\n')
    print(out/'B22_B23_B24_conditional_comparison.png')


if __name__=='__main__':main()
