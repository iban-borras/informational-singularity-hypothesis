"""Deterministic B6cf figure from a hash-bound, already verified analysis."""
import argparse,hashlib,json
from pathlib import Path
from .assignment_distributions import exact,DEPTHS,MODES


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--sha256',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    raw=a.analysis.read_bytes()
    if hashlib.sha256(raw).hexdigest().upper()!=a.sha256.upper():raise ValueError('Analysis identity')
    output=a.output_dir.resolve();base=Path(__file__).resolve().parents[2]/'results/hsi_v2/assignment_distributions'
    if not output.is_relative_to(base.resolve()) or output.exists():raise ValueError('New bounded figure directory required')
    analysis=json.loads(raw);blocks=[b for b in analysis['blocks'] if b['status']=='complete']
    if len(blocks)!=6:raise ValueError('Six occupied blocks; empty blocks remain in the readout')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.hashsalt':'B6cf-20261103'})
    fig,axes=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True)
    colors=('#0072B2','#D55E00','#009E73');styles=('-','--',':');markers=('o','s','^')
    labels=('Pes igual per inventari','Pes físic comú (tres fonts)','Pes físic propi de cada font')
    for ax,b in zip(axes.flat,blocks):
        for mode,color,style,marker,label in zip(MODES,colors,styles,markers,labels):
            y=[float(exact(b['by_depth'][d]['modes'][mode]['mean_q'])) for d in DEPTHS]
            ax.plot([22,23,24],y,color=color,ls=style,marker=marker,lw=1.8,ms=5,label=label)
        region={'copy1':'còpia 1','copy2':'còpia 2','outside-two-direct-copies':'fora de les dues còpies'}[b['region']]
        ax.set_title(f"Q{b['quarter']} · {region}\n{b['signatures']} inventaris",fontsize=11)
        ax.axhline(.5,color='#777777',lw=.9,ls=(0,(3,4)),zorder=0)
        ax.set_ylim(-.02,1.02);ax.set_xticks([22,23,24],['B22','B23','B24']);ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    for ax in axes[:,0]:ax.set_ylabel('Fracció alineada mitjana, q')
    fig.suptitle('B6cf · Assignació contingut–context amb inventaris igualats',fontsize=16,y=.97)
    fig.text(.5,.925,'Alineada: més pes W en el context de més abast R. Comparació descriptiva del banc guardat.',ha='center',fontsize=10)
    handles,_=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.065),ncol=3,frameon=False)
    fig.text(.5,.035,'Línia q = 1/2: referència uniforme de dues assignacions. Repeticions i còpies: observacions dependents.',ha='center',fontsize=9)
    fig.text(.5,.014,'Sis blocs sense suport no dibuixats; conservats explícitament a les dades. Cap interval inferencial.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.855,bottom=.16,hspace=.38,wspace=.16)
    output.mkdir(parents=True)
    fig.savefig(output/'assignment_distributions.png',dpi=180,metadata={'Software':'B6cf deterministic matplotlib figure'})
    fig.savefig(output/'assignment_distributions.svg',metadata={'Date':None,'Creator':'B6cf deterministic matplotlib figure'})
    plt.close(fig)
    print(output,flush=True)


if __name__=='__main__':main()
