"""Render the full frozen forecast evaluation, including unfavorable/missing cells."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    e=json.loads((a.run/'evaluation.json').read_text());a.output.mkdir(exist_ok=True)
    keys=[f'{bank}:copy{c}:{d}' for bank in ('old','new') for c in (1,2) for d in (23,24)]
    rows=[];table=['| Cohort | Lot | Original S (%) | Desviació observada (pp) | Predicció (pp) | Constant B22 (pp) | Error model (pp) | Error zero (pp) | Error constant (pp) |',
                   '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    percent=lambda x:None if x is None else 100*float(F(x))
    fmt=lambda x:'—' if x is None else f'{x:.4f}'
    for key in keys:
        cell=e['cohorts'][key]
        for batch,b in enumerate(cell['batches']):
            err=b['absolute_errors'];r=dict(cohort=key,batch=batch,original=percent(cell['original']),observed=percent(b['observed_deviation']),
                predicted=percent(b['prediction']),constant=percent(b['development_constant']),errors=None if err is None else {k:percent(v) for k,v in err.items()})
            rows.append(r);table.append('| '+key+' | '+str(batch)+' | '+' | '.join(fmt(r[k]) for k in ('original','observed','predicted','constant'))+' | '+
                ' | '.join(fmt(None if err is None else r['errors'][k]) for k in ('model','zero','development'))+' |')
    aggregate=['| Lot | Domini | MAE model (pp) | MAE zero (pp) | MAE constant (pp) | Guany relatiu vs zero | Guany relatiu vs constant | Passa ambdós |',
               '|---:|---|---:|---:|---:|---:|---:|---|']
    for i,b in enumerate(e['batches']):
        for label,g in b['aggregates'].items():
            aggregate.append(f'| {i} | {label} | '+' | '.join(fmt(percent(g['mae'][k])) for k in ('model','zero','development'))+' | '+
                ' | '.join('—' if g['relative_gains'][k] is None else fmt(percent(g['relative_gains'][k]))+'%' for k in ('zero','development'))+f" | {all(g['passes'].values())} |")
    for name,obj in [('diagnostics.json',dict(status=e['status'],criterion_met=e['criterion_met'],rows=rows))]:
        with (a.output/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2);f.write('\n')
    for name,lines in [('cohort_table.md',table),('metric_table.md',aggregate)]:
        with (a.output/name).open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,6.7),sharex=True,sharey=True,layout='constrained')
    for batch,ax in enumerate(axes):
        rs=[r for r in rows if r['batch']==batch]
        for y,r in enumerate(rs):
            if r['observed'] is not None:ax.plot([r['observed'],r['predicted']],[y,y],color='#99b9bd',linewidth=2,zorder=1)
            else:ax.annotate('Sense suport complet',(0,y),color='#9f3e3e')
        for field,color,marker,label in [('observed','#252525','D','Original − control'),('predicted','#00828c','x','Predicció contextual'),('constant','#b56724','o','Constant B22')]:
            ys=[y for y,r in enumerate(rs) if r[field] is not None];ax.scatter([rs[y][field] for y in ys],ys,c=color,marker=marker,s=48,label=label,zorder=3)
        ax.axvline(0,color='#777777',linestyle='--',linewidth=1,label='Comparador zero');ax.set_title(f'Lot {batch}');ax.grid(axis='x',alpha=.15)
        ax.set_xlabel('Desviació respecte del control uniforme (punts percentuals)')
    axes[0].set_yticks(range(8),[k.replace(':copy',' · còpia ').replace(':',' · B') for k in keys]);axes[0].invert_yaxis()
    axes[1].legend(loc='lower center',bbox_to_anchor=(.5,1.05),ncol=2,fontsize=9)
    outcome={'criterion-met':'criteri assolit','criterion-not-met':'criteri no assolit','not-evaluable':'contrast no avaluable'}[e['status']]
    fig.suptitle(f'B6dr · {outcome}\nHuit cohorts prefixades · prediccions congelades · contrast retrospectiu',fontsize=14)
    fig.savefig(a.output/'prediction_vs_original.png',dpi=160);fig.savefig(a.output/'prediction_vs_original.svg');plt.close(fig)
    print(json.dumps(dict(status=e['status'],rows=len(rows),figures=2)))


if __name__=='__main__':main()
