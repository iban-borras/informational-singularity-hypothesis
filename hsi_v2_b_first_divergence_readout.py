"""Reconcile B6am and draw its exact second-pass accounting."""
import argparse
from pathlib import Path
import json

import hsi_v2_b_first_divergence as run
from v2.predictive_growth import first_divergence_readout as check


def figure(report,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5.3));colors=['#2674a5','#d28c32','#669b64','#655798']
    for ax,p in zip(axes,report['policies']):
        d=p['passes'][1]['delta'];values=[d['whole_prune']['bits'],d['partition_contribution']['bits'],-d['removed']['bits'],d['output']['bits']]
        bars=ax.bar(range(4),values,color=colors)
        ax.set_xticks(range(4),['Reducció\nglobal','Partició i\nsolapament','Efecte del\nretall','Diferència\nfinal'])
        ax.axhline(0,color='#555',lw=.7);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.set_title('Política '+('O' if p['policy']=='original' else 'S'));ax.set_ylabel('Bits: control menys referència')
        ax.bar_label(bars,labels=[f'{v:+,}'.replace(',','.') for v in values],padding=4)
        ax.set_ylim(min(0,min(values))*1.35-100,max(values)*1.22)
    fig.suptitle('B6am · D’on ve la diferència de la segona passada?',fontsize=15)
    fig.text(.5,.04,'Els tres primers termes sumen el quart. Comptabilitat exacta del mateix parell; no són percentatges causals.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.83,wspace=.25)
    for suffix in ('png','svg'):fig.savefig(folder/('second_pass_accounting.'+suffix),dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();check.require(not a.output_dir.exists(),'Preserve readout')
    report=check.reconcile(run.ROOT,a.run_dir,a.manifest_sha256.upper(),run.SOURCE)
    a.output_dir.mkdir(parents=True)
    with (a.output_dir/'descriptive_checks.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    figure(report,a.output_dir)
    manifest=dict(status='completed',source_manifest_sha256=a.manifest_sha256.upper(),code={p.relative_to(run.ROOT).as_posix():check.sha(p) for p in (Path(__file__),Path(check.__file__))},
        artifacts={p.name:check.sha(p) for p in a.output_dir.iterdir() if p.is_file()})
    with (a.output_dir/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print('Verified',report['integer_equalities_checked'],'integer equalities. Output:',a.output_dir)


if __name__=='__main__':main()
