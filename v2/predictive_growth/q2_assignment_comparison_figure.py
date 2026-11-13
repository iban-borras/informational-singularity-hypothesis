"""Deterministic B6ci figure: all weights and support restriction visible."""
import argparse,hashlib,json
from pathlib import Path
from .assignment_distributions import exact,MODES


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--comparison',type=Path,required=True)
    p.add_argument('--sha256',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    raw=a.comparison.read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=a.sha256.upper():raise ValueError('Input identity')
    c=json.loads(raw);out=a.output_dir.resolve();base=Path(__file__).resolve().parents[2]/'results/hsi_v2/q2_assignment_comparison'
    if out.exists() or not out.is_relative_to(base.resolve()):raise ValueError('New bounded figure directory')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.hashsalt':'B6ci-20261103'})
    fig,axes=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True)
    names=('Pes igual per inventari','Pes físic comú entre iteracions','Pes físic propi de cada iteració')
    for row,bank in enumerate(('old','new')):
        for col,mode in enumerate(MODES):
            ax=axes[row,col]
            for region,color,marker in (('copy1','#0072B2','o'),('copy2','#D55E00','s')):
                view=next(v for v in c['views'] if (v['bank'],v['region'])==(bank,region));r=view['modes'][mode];n=1 if region=='copy1' else 2
                ax.plot([22,23,24],[float(exact(v)) for v in r['prior_means']],ls=':',color=color,alpha=.55,lw=1.6,label=f'Còpia {n}: suport anterior ({view["prior_inventories"]})')
                ax.plot([22,23,24],[float(exact(v)) for v in r['means']],marker=marker,color=color,lw=2,label=f'Còpia {n}: 20 inventaris comuns')
            ax.set_title(('Banc antic' if row==0 else 'Banc nou')+' · '+names[col],fontsize=10)
            ax.axhline(.5,color='#777777',ls=(0,(3,4)),lw=.7);ax.set_ylim(-.02,1.02);ax.set_xticks([22,23,24],['B22','B23','B24']);ax.grid(axis='y',alpha=.18);ax.spines[['top','right']].set_visible(False)
    for ax in axes[:,0]:ax.set_ylabel('Fracció alineada mitjana, q')
    fig.suptitle('B6ci · Q2 amb els mateixos vint inventaris entre còpies i bancs',fontsize=15,y=.97)
    fig.text(.5,.925,'Línia contínua: suport igualat. Puntejada: 43 inventaris de còpia 1 i 91 de còpia 2.',ha='center')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.055),ncol=2,frameon=False)
    fig.text(.5,.028,'Pes físic comú: fix entre iteracions dins de cada banc/còpia; diferent entre vistes.',ha='center',fontsize=9)
    fig.text(.5,.008,'q = 1/2 és una referència descriptiva. Còpies i repeticions no són rèpliques independents.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.07,right=.98,top=.86,bottom=.20,hspace=.28,wspace=.15);out.mkdir(parents=True)
    fig.savefig(out/'q2_assignment_comparison.png',dpi=170,metadata={'Software':'B6ci deterministic matplotlib figure'})
    fig.savefig(out/'q2_assignment_comparison.svg',metadata={'Date':None,'Creator':'B6ci deterministic matplotlib figure'});plt.close(fig)
    print(out,flush=True)


if __name__=='__main__':main()
