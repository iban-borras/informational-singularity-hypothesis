"""Render saved forecast-quality diagnostics only; never read target assignments."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    f=json.loads((a.run/'forecasts.json').read_text());m=json.loads((a.run/'manifest.json').read_text());a.output.mkdir(exist_ok=True)
    keys=[f'{bank}:copy{copy}:{d}' for bank in ('old','new') for copy in (1,2) for d in (23,24)]
    table=['| Cohort | Lot | J uniforme | J model | ESS model | Pes màxim | Delta estimada (pp) | Porta del lot |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    rows=[]
    for key in keys:
        for batch,b in enumerate(f['cells'][key]['batches']):
            row=dict(cohort=key,batch=batch,uniform_support=b['null']['full_support'],model_support=b['model']['full_support'],attempts=b['null']['attempts'],
                     ess=b['model']['ess'],max_weight=b['model']['max_normalized_weight'],prediction=b['prediction'],quality=b['quality'])
            rows.append(row);table.append(f"| {key} | {batch} | {row['uniform_support']}/{row['attempts']} | {row['model_support']}/{row['attempts']} | {float(F(row['ess'])):.3f} | {100*float(F(row['max_weight'])):.3f}% | {100*float(F(row['prediction'])):+.5f} | {row['quality']} |")
    fail=dict(ess=sum(F(r['ess'])<32 for r in rows),max_weight=sum(F(r['max_weight'])>F(1,10) for r in rows),
              model_support=sum(r['model_support']<32 for r in rows),uniform_support=sum(r['uniform_support']<32 for r in rows))
    derived=dict(rows=rows,failed_gates=fail,qualified_development=sum(c['status']=='qualified-development' for c in f['cells'].values()),
                 qualified_forecasts=sum(c['status']=='qualified-forecast' for c in f['cells'].values()),new_attempts=f['attempts'],physical_bins=f['attempts']*40,
                 target_original_scores=0,resources={k:m[k] for k in ('elapsed_seconds','aggregate_compute_seconds','sampled_peak_rss_bytes')})
    (a.output/'diagnostics.json').write_text(json.dumps(derived,indent=2),encoding='utf-8')
    (a.output/'diagnostics_table.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True,layout='constrained')
    colors=['#007f8b','#d87929']
    for batch in (0,1):
        data=[r for r in rows if r['batch']==batch];y=[i+(-.12 if batch==0 else .12) for i in range(8)]
        axes[0].scatter([float(F(r['ess'])) for r in data],y,s=48,label=f'Lot {batch}',color=colors[batch])
        axes[1].scatter([100*float(F(r['max_weight'])) for r in data],y,s=48,label=f'Lot {batch}',color=colors[batch])
    axes[0].axvline(32,color='#777777',linestyle='--',label='Mínim 32');axes[0].set_xscale('log');axes[0].set_xlim(16,600);axes[0].set_xticks([16,32,64,128,256,512]);axes[0].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter());axes[0].set_xlabel('ESS de les assignacions amb J20')
    axes[1].axvline(10,color='#777777',linestyle='--',label='Màxim 10%');axes[1].set_xlim(0,16);axes[1].set_xlabel('Pes normalitzat de la major assignació (%)')
    axes[0].set_yticks(range(8),[k.replace(':copy', ' · còpia ').replace(':',' · B') for k in keys]);axes[0].invert_yaxis()
    for ax in axes:ax.grid(axis='x',alpha=.18);ax.legend(loc='upper right',fontsize=9)
    fig.suptitle(f"B6dp · {derived['qualified_forecasts']}/8 cohorts superen les portes numèriques als dos lots\nMateixa llei, proposta i lots nous; cap original B23/B24 obert",fontsize=14)
    fig.savefig(a.output/'sampling_quality.png',dpi=160);plt.close(fig)
    print(json.dumps({k:derived[k] for k in ('failed_gates','qualified_development','qualified_forecasts','new_attempts','physical_bins')}))


if __name__=='__main__':main()
