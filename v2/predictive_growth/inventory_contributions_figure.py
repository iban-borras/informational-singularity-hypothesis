"""B6cj figure: all twenty equal-weight contributions in fixed inventory order."""
import argparse,hashlib,json
from pathlib import Path
from .assignment_distributions import exact


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contributions',type=Path,required=True)
    p.add_argument('--sha256',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    raw=a.contributions.read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=a.sha256.upper():raise ValueError('Input identity')
    data=json.loads(raw);out=a.output_dir.resolve();base=Path(__file__).resolve().parents[2]/'results/hsi_v2/inventory_contributions'
    if out.exists() or not out.is_relative_to(base.resolve()):raise ValueError('New bounded figure directory')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.hashsalt':'B6cj-20261103'})
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True);ids=data['inventory_ids'];x=list(range(len(ids)))
    for col,bank in enumerate(('old','new')):
        for row,step in enumerate(('22-23','23-24')):
            ax=axes[row,col];values=[100*float(exact(r['modes']['equal']['steps'][step]['contribution'])) for r in data['by_bank'][bank]['rows']]
            ax.bar(x,values,color=['#0072B2' if v>0 else '#D55E00' if v<0 else '#777777' for v in values],width=.8)
            zeros=[i for i,v in enumerate(values) if not v];ax.scatter(zeros,[0]*len(zeros),color='#777777',s=12,zorder=3)
            b=data['by_bank'][bank]['summaries']['equal']['steps'][step]
            fmt=lambda k:f'{100*float(exact(b[k])):.2f}'
            ax.set_title(('Banc antic' if bank=='old' else 'Banc nou')+' · B'+step.replace('-',' → B'),fontsize=12)
            ax.text(.02,.96,f"Pujades +{fmt('positive')} · baixades −{fmt('negative_magnitude')} · saldo {float(exact(b['net']))*100:+.2f} pp",transform=ax.transAxes,va='top',fontsize=9)
            ax.axhline(0,color='#333333',lw=.8);ax.set_ylim(-5.7,6.6);ax.set_xticks(x,[str(i) for i in ids],rotation=65,ha='right',fontsize=8)
            ax.set_yticks([-5,-2.5,0,2.5,5]);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    for ax in axes[:,0]:ax.set_ylabel('Contribució a Δ mitjana q (pp)')
    for ax in axes[1,:]:ax.set_xlabel('ID de l’inventari · ordre fix, sense seleccionar pel signe')
    fig.suptitle('B6cj · Com es forma el pic agregat de còpia 1?',fontsize=16,y=.97)
    fig.text(.5,.923,'Pes igual: contribució = Δq de l’inventari / 20. Mateixos vint inventaris en tots dos bancs.',ha='center')
    fig.legend(handles=[Patch(color='#0072B2',label='Contribució positiva'),Patch(color='#D55E00',label='Contribució negativa'),Patch(color='#777777',label='Sense canvi')],loc='lower center',bbox_to_anchor=(.5,.05),ncol=3,frameon=False)
    fig.text(.5,.018,'Comptabilitat retrospectiva; no atribució causal. Ponderacions físiques i totes les identitats al readout.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.075,right=.985,top=.86,bottom=.22,hspace=.32,wspace=.13);out.mkdir(parents=True)
    fig.savefig(out/'inventory_contributions.png',dpi=170,metadata={'Software':'B6cj deterministic matplotlib figure'})
    fig.savefig(out/'inventory_contributions.svg',metadata={'Date':None,'Creator':'B6cj deterministic matplotlib figure'});plt.close(fig)
    print(out,flush=True)


if __name__=='__main__':main()
