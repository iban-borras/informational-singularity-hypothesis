"""Render every preregistered support removal, with composition controlled."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch


def category(flags):
    a,b=flags['baseline'],flags['relaxed']
    if a is None or b is None:return 4
    if a and b:return 0
    if a and not b:return 1
    if not a and b:return 2
    return 3


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('notes',type=Path);a=parser.parse_args()
    n=json.loads(a.notes.read_text(encoding='utf-8'));r=n['relaxation'];ids=r['inventory_ids'];m=len(ids)
    png=a.notes.with_name('all_support_removals_final.png');svg=png.with_suffix('.svg');assert not png.exists() and not svg.exists()
    colors=['#25766d','#dc7b24','#7854a4','#c7ccce','#ffffff']
    labels=['Pic abans i després','Pic abans; després desapareix','Sense pic abans; apareix després','Sense pic abans ni després','Indefinit']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(14,8))
    for ax,bank in zip(axes,('old','new')):
        grid=np.full((m,m),np.nan);counts=[0]*5
        for row in r['profiles'][bank]:
            ix=[ids.index(i) for i in row['removed']];i,j=(ix[0],ix[0]) if len(ix)==1 else ix
            c=category(row['strict_b23_peak']);grid[i,j]=c;counts[c]+=1
        ax.imshow(grid,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,5),5))
        ax.set_xticks(range(m),ids,rotation=90);ax.set_yticks(range(m),ids)
        ax.set_xticks(np.arange(-.5,m,1),minor=True);ax.set_yticks(np.arange(-.5,m,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.7);ax.tick_params(which='minor',length=0)
        ax.set_title(f'Banc {bank} · {sum(counts)} retirades\n{counts[1]} perden el pic amb composició controlada',fontsize=13)
        ax.set_xlabel('Inventari retirat');ax.set_ylabel('Inventari retirat')
    fig.suptitle('B6de · Què passa amb el pic de B23 en relaxar el suport?',fontsize=17,fontweight='bold',y=.98)
    fig.legend(handles=[Patch(facecolor=c,edgecolor='#777777',label=l) for c,l in zip(colors,labels)],loc='lower center',ncol=3,bbox_to_anchor=(.5,.055),fontsize=10)
    fig.text(.5,.015,'Diagonal: una exigència. Triangle superior: dues. Mateixos 19/18 inventaris abans i després.\nSelecció de registres guardats; cap intervenció física ni atribució causal.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.23,1,.94));fig.savefig(png,dpi=160,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig)
    print(png);print(svg)


if __name__=='__main__':main()
