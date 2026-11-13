"""Render saved verified B6dk profiles; IQR is distribution spread, not uncertainty."""
import json,sys
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(source,folder):
    data=json.loads(Path(source).read_text(encoding='utf-8'));folder=Path(folder)
    assert folder.is_dir() and set(data)=={'old','new'}
    pct=lambda value:100*float(Fraction(value)) if value is not None else float('nan')
    fig,axes=plt.subplots(1,2,figsize=(11,5.7),sharey=True)
    for ax,bank in zip(axes,('old','new')):
        c=data[bank];assert c['status']=='completed'
        ax.plot([22,23,24],[pct(x) for x in c['profiles']['original']],color='#ba5b25',marker='s',label='Assignació original',linewidth=2)
        ax.plot([22,23,24],[pct(x) for x in c['profiles']['mean']],color='#6544a2',marker='o',label='Mitjana condicionada',linewidth=2)
        lo=[];hi=[];labels=[]
        for d in ('22','23','24'):
            row=c['rows'][d];q=row['quartiles'];lo.append(pct(q[0]) if q else float('nan'));hi.append(pct(q[2]) if q else float('nan'))
            labels.append(f"B{d}\nn={row['full_support']}/{row['attempts']}")
        ax.fill_between([22,23,24],lo,hi,color='#6544a2',alpha=.13,label='Quartils 25–75% dels scores')
        ax.set_title('Banc '+bank);ax.set_xticks([22,23,24],labels);ax.set_ylim(0,100);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Proporció alineada, pes igual per inventari (%)')
    fig.suptitle('B6dk · Còpia 2: originals i referències compatibles',fontsize=14,y=.98)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False,fontsize=9)
    fig.text(.5,.045,'Pilot prefixat: 512 intents per cel·la; n conserva els vint suports alhora.\nLa banda mostra dispersió, no un interval de confiança. Fonts separades; sense inferència conjunta.',ha='center',fontsize=10,color='#444444')
    fig.subplots_adjust(top=.77,bottom=.25,wspace=.12)
    for suffix in ('png','svg'):
        p=folder/f'profiles.{suffix}';assert not p.exists();fig.savefig(p,dpi=170)
    plt.close(fig)


if __name__=='__main__':render(*sys.argv[1:])
