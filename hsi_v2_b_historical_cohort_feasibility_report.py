"""Post-run B6bu coverage figure/notes, using only verified saved records."""
from collections import Counter
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import hsi_v2_b_historical_cohort_feasibility as runner


def main():
    run=runner.BASE/'B22_fixed_provenance_20261102';out=runner.BASE/'readout_20261102'
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    verified=read(out/'verification.json');runner.require(verified['status']=='verified','Verified source certificates')
    for folder in (run,out):
        m=read(folder/'manifest.json')
        for name,h in m['artifacts'].items():runner.require(runner.sha(folder/name)==h,'Saved artifact '+name)
    selection=read(run/'selection.json');cohorts=selection['cohorts'];strata=selection['strata'];N=strata[-1]['stop'];copy=read(run/'copy_certificate.json');n=copy['predecessor_chars']
    keys=lambda r:(r['source']['start'],r['source']['stop'])
    notes=dict(schema='b6bu-coverage-notes-v1',scope='descriptive feasibility only; no association scores or permutation laws',
        union_physical_targets=len({keys(r) for rows in cohorts for r in rows}),union_target_contents=len({r['word'] for rows in cohorts for r in rows}),
        protected_canonical_targets=len({tuple(r['provenance']['canonical_target']) for rows in cohorts for r in rows if r['provenance']['protected']}),
        outside_direct_pair=sum(r['provenance']['region']=='outside-two-direct-copies' for rows in cohorts for r in rows),
        union_support_targets=len({keys(r) for rows in selection['supports'] for r in rows}),
        local_compatible_counts_per_quarter=[sum(s['local_compatible_occurrences'] for s in strata if s['stratum']//8==q) for q in range(4)],
        slot_attempt_counts=dict(Counter(str(r['attempts']) for r in selection['slots'])),
        parent_max_chars=[max(r['context']['stop_parent']['stop']-r['context']['stop_parent']['start'] for r in rows) for rows in cohorts],
        direct_copy_families_field_note='This saved field counts a key per protected canonical target plus a physical singleton for each unprotected target. It is not a full genealogical family count or independent sample size.',
        producer_bytes=sum(p.stat().st_size for p in run.iterdir() if p.is_file()),
        checker_bytes_before_report=sum((out/name).stat().st_size for name in [*read(out/'manifest.json')['artifacts'],'manifest.json']))
    for name,value in [('readout_notes.json',notes)]:
        with (out/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False);f.write('\n')
    fig,axes=plt.subplots(3,1,figsize=(11,7.4),sharex=True,gridspec_kw={'height_ratios':[1.25,1,1]},layout='constrained')
    colors=['#2878a8','#ba7c2d','#64756b'];labels=['Còpia directa 1','Còpia directa 2','Fora de les dues còpies']
    regions=['copy1','copy2','outside-two-direct-copies']
    for ax in axes:
        for a,b,color in [(0,n/N,colors[0]),((n+2)/N,(2*n+2)/N,colors[1]),((2*n+2)/N,1,colors[2])]:ax.axvspan(a,b,color=color,alpha=.08,lw=0)
        for x in (.25,.5,.75):ax.axvline(x,color='#aaaaaa',lw=.7,ls='--')
        ax.spines[['top','right']].set_visible(False)
    axes[0].bar([(s['start']+s['stop'])/(2*N) for s in strata],[s['local_compatible_occurrences']/1e6 for s in strata],width=.025,color='#405d76')
    axes[0].set_ylabel('Ocurrències locals\ncompatibles (milions)');axes[0].set_ylim(0,12.5)
    axes[0].set_title('B22 · dues cohorts prefixades de 32 grups',loc='left',fontsize=16,pad=14)
    for k,rows in enumerate(cohorts):
        ax=axes[k+1]
        for region,color in zip(regions,colors):
            group=[r for r in rows if r['provenance']['region']==region]
            ax.scatter([r['source']['start']/N for r in group],[r['context']['reach'] for r in group],color=color,s=48,zorder=3)
        ax.set_ylabel(f'Cohort {k+1}\nAbast global R');ax.set_yticks(range(4));ax.set_ylim(-.35,3.5);ax.grid(axis='y',alpha=.15)
    axes[-1].set_xlabel('Posició dins de B22 (fracció de la longitud en caràcters)');axes[-1].set_xlim(0,1)
    fig.legend([Patch(color=c) for c in colors],labels,loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(out/'cohort_coverage.png',dpi=180);plt.close(fig)
    with (out/'report_manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=runner.sha(Path(__file__)),inputs={str(p.relative_to(runner.ROOT)):runner.sha(p) for p in (run/'manifest.json',out/'manifest.json')},
            artifacts={name:runner.sha(out/name) for name in ('cohort_coverage.png','readout_notes.json')}),f,indent=2);f.write('\n')
    print(json.dumps(notes,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
