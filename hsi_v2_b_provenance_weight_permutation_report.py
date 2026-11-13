"""B6bv post-run figure and descriptive decomposition of saved exact laws."""
from fractions import Fraction
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_provenance_weight_permutation as runner


def main():
    run=runner.BASE/'B22_Q_QP_20261102';out=runner.BASE/'readout_20261102';read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    runner.require(read(out/'verification.json')['status']=='verified','Separate verification complete')
    for folder in (run,out):
        for name,h in read(folder/'manifest.json')['artifacts'].items():runner.require(runner.sha(folder/name)==h,'Saved '+name)
    cohorts=read(run/'cohorts.json');analysis=read(run/'analysis.json');notes=[]
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),sharey=True,layout='constrained')
    colors=['#246a99','#cf7629'];labels=['Q · dins dels quarts','QP · quart i procedència']
    for c,(rows,ax) in enumerate(zip(cohorts,axes)):
        original=analysis['cohorts'][c]['laws']['quarters']['W']['G']['original']['decimal'];den=sum(r['W'] for r in rows);meanR=Fraction(sum(r['R'] for r in rows),len(rows))
        table=[];shifts=[]
        for name,color,label in zip(runner.study.LAWS,colors,labels):
            case=read(run/f'cohort{c}_{name}.json');hist=case['histograms']['W'];mass=sum(r['count'] for r in hist);cum=0;xs=[];ys=[]
            for row in hist:cum+=row['count'];xs.append(float(Fraction(row['score'],den)-meanR));ys.append(100*cum/mass)
            ax.step(xs,ys,where='post',color=color,label=label,lw=2)
            pos=100*case['analysis']['W']['position']['inclusive_lower']['decimal'];ax.scatter([original],[pos],color=color,s=45,zorder=5)
            ax.annotate(f'{pos:.2f}%'.replace('.',','),(original,pos),xytext=(9,-15 if name=='quarters' else 9),textcoords='offset points',color=color,weight='bold')
            table.append(dict(law=name,cardinality=case['cardinality'],W=case['analysis']['W'],Z=case['analysis']['Z']))
        ax.axvline(original,color='#30363c',ls='--',lw=1.3);ax.set_title(f'Cohort {c+1} · G original = {original:+.5f}'.replace('.',','),fontsize=13)
        ax.set_xlabel('Associació G del pes W amb l’abast R');ax.set_ylim(0,102);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
        for q in range(4):
            part=[r for r in rows if r['quarter']==q];Q=runner.study.prior.reference_moments(part,'W')[0]
            blocks=runner.study.groups(part,'quarters_provenance');QP=sum((runner.study.prior.reference_moments(b['rows'],'W')[0] for b in blocks),Fraction())
            shifts.append(dict(quarter=q+1,mean_Q=runner.study.prior.rational(Q),mean_QP=runner.study.prior.rational(QP),shift=runner.study.prior.rational(QP-Q),
                blocks=[dict(region=b['key'][1],count=len(b['rows']),sum_W=sum(r['W'] for r in b['rows']),sum_R=sum(r['R'] for r in b['rows'])) for b in blocks]))
        total=sum((Fraction(r['shift']['numerator'],r['shift']['denominator']) for r in shifts),Fraction())
        runner.require(runner.study.prior.rational(total)==analysis['cohorts'][c]['decomposition']['W']['S']['provenance_mean_shift'],'All-quarter mean-shift accounting')
        notes.append(dict(cohort=c+1,cases=table,quarter_mean_shift=shifts))
    axes[0].set_ylabel('Massa acumulada d’assignacions compatibles (%)');axes[0].legend(loc='lower right',frameon=False)
    fig.suptitle('Fixar la procedència desplaça la distribució de referència',fontsize=17)
    fig.supxlabel('CDF exactes condicionals · Les línies verticals són les assignacions originals · Sense inferència de significació HSI',fontsize=10)
    fig.savefig(out/'conditional_provenance.png',dpi=180);plt.close(fig)
    metadata=dict(scope='verified descriptive readout; all-quarter decomposition is post-run algebra, not a new inferential test',cohorts=notes,
        producer_bytes=sum(p.stat().st_size for p in run.iterdir() if p.is_file()),
        checker_bytes_before_report=sum((out/name).stat().st_size for name in [*read(out/'manifest.json')['artifacts'],'manifest.json']))
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(metadata,f,indent=2,ensure_ascii=False);f.write('\n')
    with (out/'report_manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=runner.sha(Path(__file__)),inputs={p.relative_to(runner.ROOT).as_posix():runner.sha(p) for p in (run/'manifest.json',out/'manifest.json')},
            artifacts={name:runner.sha(out/name) for name in ('conditional_provenance.png','readout_notes.json')}),f,indent=2);f.write('\n')
    print(out/'conditional_provenance.png')


if __name__=='__main__':main()
