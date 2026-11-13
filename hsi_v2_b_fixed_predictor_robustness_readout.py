"""Reconcile B6ao frozen transfer and draw errors by source-defined family."""
import argparse
import json
from pathlib import Path
import hsi_v2_b_fixed_predictor_robustness as run
from v2.predictive_growth import fixed_predictor_robustness_readout as check


def figure(folder,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5.5));names=['Z','C','G','E','P8'];colors=['#9aa3a9','#5d6972','#b0bbc2','#286f9a','#b47934']
    metrics=report['scores']['metrics'];ax=axes[0];values=[metrics['all'][m]['mae'] for m in names];bars=ax.bar(names,values,color=colors)
    ax.bar_label(bars,labels=[f'{v:,.0f}'.replace(',','.') for v in values],padding=4);ax.set_ylim(0,max(values)*1.22 if max(values) else 1)
    ax.set_ylabel('Error absolut mitjà (bits)');ax.set_title('24 respostes · models B6an congelats');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax=axes[1];families=check.FAMILIES
    for j,(name,color) in enumerate(zip(['C','E','P8'],[colors[1],colors[3],colors[4]])):
        ax.bar([i+(j-1)*.25 for i in range(4)],[report['scores']['family_mae'][f][name] for f in families],width=.24,color=color,label=name)
    ax.set_xticks(range(4),['Prop\nbalanç 0','Prop\nbalanç ≠ 0','Lluny\nbalanç 0','Lluny\nbalanç ≠ 0']);ax.set_ylabel('Error absolut mitjà (bits)');ax.set_title('Tres intercanvis per família');ax.legend();ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('B6ao · El guany predictiu es reparteix entre contextos?',fontsize=14)
    fig.text(.5,.035,'Finestres diferents entre controls; mateix avantpassat B23. Sense reajustament ni selecció posterior.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,bottom=.2,top=.82,wspace=.28)
    for suffix in ('png','svg'):fig.savefig(folder/('family_prediction_errors.'+suffix),dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();check.require(not a.output_dir.exists(),'Preserve readout')
    report=check.reconcile(run.ROOT,a.run_dir,a.manifest_sha256.upper(),run.SOURCE,run.MODEL_SHA);a.output_dir.mkdir(parents=True)
    with (a.output_dir/'descriptive_checks.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    if report['status']=='verified-readout':figure(a.output_dir,report)
    paths=(Path(__file__),Path(check.__file__),Path(check.prior.__file__),Path(check.prior.verify_report.__code__.co_filename),run.REPO/'tests/test_fixed_predictor_robustness_readout.py')
    manifest=dict(status='completed',source_manifest_sha256=a.manifest_sha256.upper(),code={p.relative_to(run.ROOT).as_posix():check.sha(p) for p in paths},artifacts={p.name:check.sha(p) for p in a.output_dir.iterdir() if p.is_file()})
    with (a.output_dir/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(report['status'],'Output:',a.output_dir)


if __name__=='__main__':main()
