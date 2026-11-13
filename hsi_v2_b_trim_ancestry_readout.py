"""Verify B6ar saved ancestry and draw fixed-input plan contrasts."""
import argparse
import json
from pathlib import Path
import hsi_v2_b_trim_ancestry as run
from v2.predictive_growth import trim_ancestry_readout as check


def figure(folder,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=report['rows'];event=[(r,p) for r in rows if r['label'] in ('d05_original','d09_original') for p in ('plan_on_reference','plan_on_control')]
    fig,axes=plt.subplots(2,1,figsize=(11,9));ax=axes[0]
    for off,key,color,label in [(-.18,'historical_output','#367f9a','Històric'),(.18,'outside_restored_counts','#c5893e','Restituint només l’exterior (recompte)')]:
        ax.bar([i+off for i in range(len(event))],[r['effects'][p][key]['bits'] for r,p in event],width=.34,color=color,label=label)
    ys=[r['effects'][p]['outside_restored_counts']['bits'] for r,p in event]
    ax.errorbar([i+.18 for i in range(len(event))],ys,yerr=[[y-r['mixed_treatment_envelopes'][p][0] for y,(r,p) in zip(ys,event)],
        [r['mixed_treatment_envelopes'][p][1]-y for y,(r,p) in zip(ys,event)]],fmt='none',ecolor='#333',capsize=4,label='Marge del tractament mixt')
    ax.set_xticks(range(len(event)),[r['control']+(' / ref.' if p=='plan_on_reference' else ' / control') for r,p in event]);ax.set_ylabel('Efecte del pla, bits');ax.set_title('Mateixa entrada, canvi de pla: quatre efectes grans');ax.legend(fontsize=8)
    ax=axes[1]
    for off,key,color,label in [(-.18,'plan_on_reference','#367f9a','Entrada de referència'),(.18,'plan_on_control','#c5893e','Entrada del control')]:
        ax.bar([i+off for i in range(len(rows))],[r['effects'][key]['outside_restored_counts']['bits'] for r in rows],width=.34,color=color,label=label)
    ax.set_xticks(range(len(rows)),[r['label'].replace('_original',' O').replace('_shifted',' S') for r in rows]);ax.set_ylabel('Efecte després de restituir exterior, bits');ax.set_title('Tots els factorials: diagnòstic de recomptes');ax.legend(fontsize=9)
    for ax in axes:ax.axhline(0,color='#444',linewidth=.7);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('B6ar · Origen dels símbols retallats',fontsize=15)
    fig.text(.5,.025,'Suport respecte de l’entrada H2. El marge mixt no representa una deduplicació global ni incertesa estadística.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.11,right=.98,bottom=.1,top=.9,hspace=.4)
    for suffix in ('png','svg'):fig.savefig(folder/('trim_ancestry_effects.'+suffix),dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();check.require(not a.output_dir.exists(),'Preserve readout')
    report=check.reconcile(run.ROOT,a.run_dir,a.manifest_sha256.upper(),run.HISTORY,run.SOURCE,run.previous.previous.SOURCE);a.output_dir.mkdir(parents=True)
    with (a.output_dir/'descriptive_checks.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    figure(a.output_dir,report)
    paths=(Path(__file__),Path(check.__file__),Path(check.verify_trim.__code__.co_filename),run.REPO/'v2/predictive_growth/first_divergence_readout.py',run.REPO/'tests/test_trim_ancestry_readout.py')
    manifest=dict(status='completed',source_manifest_sha256=a.manifest_sha256.upper(),code={p.relative_to(run.ROOT).as_posix():check.sha(p) for p in paths},artifacts={p.name:check.sha(p) for p in a.output_dir.iterdir() if p.is_file()})
    with (a.output_dir/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(report['status'],report['integer_equalities_checked'],'integer equalities;',report['factorials_verified'],'factorials. Output:',a.output_dir)


if __name__=='__main__':main()
