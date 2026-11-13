"""Verify B6ap factorials and plot plan effects and accounting components."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import hsi_v2_b_partition_crossover as run
from v2.predictive_growth import partition_crossover_readout as check


def figure(folder,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=report['rows'];fig,axes=plt.subplots(2,1,figsize=(11,9))
    ax=axes[0];x=list(range(len(rows)))
    for offset,key,color,label in [(-.18,'plan_on_reference','#367f9a','Entrada de referència'),(.18,'plan_on_control','#c5893e','Entrada del control')]:
        ax.bar([i+offset for i in x],[r['effects'][key]['bits']['T'] for r in rows],width=.34,color=color,label=label)
    ax.scatter(x,[float(Fraction(*r['prediction']['predictions']['K'])) for r in rows],color='#252525',marker='_',s=200,label='Predicció K',zorder=4)
    ax.set_xticks(x,[r['label'].replace('_original',' O').replace('_shifted',' S') for r in rows]);ax.set_ylabel('Canvi de bits en intercanviar el pla');ax.set_title('Mateixa entrada, dos plans de tall');ax.legend(fontsize=9)
    ax=axes[1];event=[(r,p) for r in rows if r['event'] for p in check.PLAN_EFFECTS];x=list(range(len(event)))
    for j,(key,sign,color,label) in enumerate([('O',1,'#577da5','Solapament ΔO'),('S',-1,'#945f91','Reducció fragmentada −ΔS'),('R',-1,'#b28a42','Retall −ΔR')]):
        ax.bar([i+(j-1)*.23 for i in x],[sign*r['effects'][p]['bits'][key] for r,p in event],width=.22,color=color,label=label)
    ax.scatter(x,[r['effects'][p]['bits']['T'] for r,p in event],color='black',s=35,label='Efecte net',zorder=4)
    ax.set_xticks(x,[r['control']+(' / ref.' if p=='plan_on_reference' else ' / control') for r,p in event]);ax.set_ylabel('Contribució al canvi, bits');ax.set_title('Balanç dels dos casos amb una frontera menys');ax.legend(fontsize=9)
    for ax in axes:ax.axhline(0,color='#444',linewidth=.7);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('B6ap A · Intercanvi exacte de plans de tall',fontsize=15)
    fig.text(.5,.025,'Quatre controls coneguts, mateix avantpassat B23. Intervencions de pla; cap ajust de predictors.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.1,right=.98,bottom=.1,top=.9,hspace=.38)
    for suffix in ('png','svg'):fig.savefig(folder/('partition_effects.'+suffix),dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path);p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();check.require(not a.output_dir.exists(),'Preserve readout')
    report=check.reconcile(run.ROOT,a.run_dir,a.manifest_sha256.upper(),run.SOURCE);a.output_dir.mkdir(parents=True)
    with (a.output_dir/'descriptive_checks.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    figure(a.output_dir,report)
    paths=(Path(__file__),Path(check.__file__),Path(check.verify_report.__code__.co_filename),run.REPO/'tests/test_partition_crossover_readout.py')
    manifest=dict(status='completed',source_manifest_sha256=a.manifest_sha256.upper(),code={p.relative_to(run.ROOT).as_posix():check.sha(p) for p in paths},artifacts={p.name:check.sha(p) for p in a.output_dir.iterdir() if p.is_file()})
    with (a.output_dir/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(report['status'],report['integer_equalities_checked'],'integer equalities;',report['factorials_verified'],'factorials. Output:',a.output_dir)


if __name__=='__main__':main()
