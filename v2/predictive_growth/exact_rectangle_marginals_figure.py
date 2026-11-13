"""Render the already verified B6dh profiles; no new scientific computation."""
import json,sys
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(source,folder):
    data=json.loads(Path(source).read_text(encoding='utf8'));folder=Path(folder)
    assert data['status']=='completed' and folder.is_dir()
    style=[('joint','Conjunt mostral','#7042a1','o','-'),('exact_marginal','Marginal exacte','#16778c','s','-'),('sample_marginal','Marginal mostral','#c66b27','x','--')]
    fig,axes=plt.subplots(1,2,figsize=(11,5.5),sharey=True)
    for ax,bank in zip(axes,('old','new')):
        for key,label,color,marker,linestyle in style:
            values=[100*float(Fraction(x)) if x is not None else float('nan') for x in data['profiles'][bank][key]]
            ax.plot([22,23,24],values,label=label,color=color,marker=marker,linestyle=linestyle,linewidth=2,markersize=7)
        ax.set_title('Banc '+bank);ax.set_xticks([22,23,24],['B22','B23','B24']);ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Centre de la proporció alineada (%)')
    fig.suptitle('B6dh · Mateix mapa de parelles, diferents condicionaments',fontsize=14,y=.98)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False)
    fig.text(.5,.04,'Marginals: suport propi de cada inventari. Conjunt: suport dels vint alhora.\nMateixos lots guardats; la referència exacta és combinatòria, no una llei d’H.',ha='center',fontsize=10,color='#444444')
    fig.subplots_adjust(top=.77,bottom=.22,wspace=.12)
    for suffix in ('png','svg'):
        p=folder/f'profiles.{suffix}';assert not p.exists();fig.savefig(p,dpi=170)
    plt.close(fig)


if __name__=='__main__':render(*sys.argv[1:])
