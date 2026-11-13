"""Reconcile B6an frozen forecasts and draw the fixed evaluation comparison."""
import argparse
import json
from pathlib import Path

import hsi_v2_b_block_profile_prediction as run
from v2.predictive_growth import block_profile_readout as check


def figure(folder,source,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=check.read(source/'evaluation.json');metrics=report['scores']['metrics'];names=check.NAMES
    fig,axes=plt.subplots(1,2,figsize=(12,5.5))
    ax=axes[0];values=[metrics['all'][m]['mae'] for m in names]
    bars=ax.bar(names,values,color=['#819099']*5+['#a7bbd3','#286f9a','#bb9b71'])
    ax.bar_label(bars,labels=[f'{v:,.0f}'.replace(',','.') for v in values],padding=4,fontsize=9)
    ax.set_ylim(0,max(values)*1.2 if max(values) else 1);ax.set_ylabel('Error absolut mitjà (bits)');ax.set_title('Avaluació fixada · 16 respostes');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax=axes[1];numbers=[r['target'] for r in rows]+[r['predictions']['P32'] for r in rows];lo,hi=min(numbers),max(numbers);pad=max((hi-lo)*.08,1)
    ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],color='#888',linestyle='--',lw=1,label='Predicció exacta')
    for p,color,marker in [('original','#286f9a','o'),('shifted','#b67b36','^')]:
        selected=[r for r in rows if r['policy']==p];ax.scatter([r['target'] for r in selected],[r['predictions']['P32'] for r in selected],color=color,marker=marker,label='Política '+('O' if p=='original' else 'S'),alpha=.85,s=46)
    ax.set_xlabel('Resposta real H2 (bits)');ax.set_ylabel('Predicció P32 (bits)');ax.set_title('Control menys referència');ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle('B6an · Predicció de la segona passada després d’observar la primera',fontsize=13)
    fig.text(.5,.035,'Un únic avantpassat B23, cohorts de controls dependents. P32 és el model principal; cap selecció posterior.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.81,wspace=.3)
    for suffix in ('png','svg'):fig.savefig(folder/('prediction_evaluation.'+suffix),dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();check.require(not a.output_dir.exists(),'Preserve readout')
    report=check.reconcile(run.ROOT,a.run_dir,a.manifest_sha256.upper());a.output_dir.mkdir(parents=True)
    with (a.output_dir/'descriptive_checks.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    if report['status']=='verified-readout':figure(a.output_dir,a.run_dir,report)
    manifest=dict(status='completed',source_manifest_sha256=a.manifest_sha256.upper(),code={p.relative_to(run.ROOT).as_posix():check.sha(p) for p in (Path(__file__),Path(check.__file__),Path(check.verify_report.__code__.co_filename),run.REPO/'tests/test_block_profile_readout.py')},artifacts={p.name:check.sha(p) for p in a.output_dir.iterdir() if p.is_file()})
    with (a.output_dir/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(report['status'],'Output:',a.output_dir)


if __name__=='__main__':main()
