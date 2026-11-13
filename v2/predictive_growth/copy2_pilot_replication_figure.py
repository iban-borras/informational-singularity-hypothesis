"""Compare two saved copy2 pilot profiles without pooling their draws."""
import json,sys
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(first,second,folder):
    a=json.loads(Path(first).read_text());b=json.loads(Path(second).read_text());folder=Path(folder)
    assert folder.is_dir() and set(a)==set(b)=={'old','new'}
    pct=lambda value:100*float(Fraction(value)) if value is not None else float('nan')
    fig,axes=plt.subplots(1,2,figsize=(11,5.8),sharey=True)
    for ax,bank in zip(axes,('old','new')):
        assert a[bank]['profiles']['original']==b[bank]['profiles']['original']
        ax.plot([22,23,24],[pct(x) for x in a[bank]['profiles']['original']],color='#ba5b25',marker='s',label='Original',linewidth=2)
        for data,label,color,style in ((a,'Mitjana lot 1','#6544a2','--'),(b,'Mitjana lot 2','#16778c','-')):
            ax.plot([22,23,24],[pct(x) for x in data[bank]['profiles']['mean']],color=color,marker='o',linestyle=style,label=label,linewidth=2)
        labels=[f"B{d}\nn₁={a[bank]['rows'][d]['full_support']}\nn₂={b[bank]['rows'][d]['full_support']}" for d in ('22','23','24')]
        ax.set_title('Banc '+bank);ax.set_xticks([22,23,24],labels);ax.set_ylim(0,100);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Proporció alineada, pes igual per inventari (%)')
    fig.suptitle('B6dl · Còpia 2: dos lots prefixats, sense agrupar-los',fontsize=14,y=.98)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False)
    fig.text(.5,.045,'Cada lot té 512 intents per cel·la; n₁ i n₂ conserven els vint suports alhora.\nSensibilitat al mostreig dels mateixos bancs. No són rèpliques històriques independents.',ha='center',fontsize=10,color='#444444')
    fig.subplots_adjust(top=.77,bottom=.25,wspace=.12)
    for suffix in ('png','svg'):
        p=folder/f'profiles.{suffix}';assert not p.exists();fig.savefig(p,dpi=170)
    plt.close(fig)


if __name__=='__main__':render(*sys.argv[1:])
