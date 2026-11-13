"""Plot every signed inventory contribution, with the saved edge directions."""
import argparse,json
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('notes',type=Path);a=p.parse_args()
    d=json.loads(a.notes.read_text(encoding='utf-8'))['decomposition'];ids=d['inventory_ids']
    cols=[(bank,edge) for bank in ('old','new') for edge in ('23-22','24-23')]
    values={key:np.array([[100*float(F(d['edges'][b][e]['contributions'][key][i])) for b,e in cols] for i in range(len(ids))]) for key in ('mean','deviation')}
    bound=max(float(np.max(np.abs(v))) for v in values.values()) or 1
    png=a.notes.with_name('all_inventory_contributions.png');svg=png.with_suffix('.svg');assert not png.exists() and not svg.exists()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(12,10),sharey=True)
    for ax,key,title in zip(axes,('mean','deviation'),('Contribucions al canvi del centre mitjà','Contribucions al canvi de l’excedent original')):
        im=ax.imshow(values[key],cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
        ax.set_title(title,fontsize=12,pad=12);ax.set_xticks(range(4),[f'{b}\nB{e[:2]} − B{e[3:]}' for b,e in cols]);ax.set_yticks(range(len(ids)),list(map(str,ids)))
        ax.axvline(1.5,color='white',linewidth=2)
        for i,row in enumerate(values[key]):
            for j,v in enumerate(row):ax.text(j,i,f'{v:+.2f}',ha='center',va='center',fontsize=9,color='white' if abs(v)>.6*bound else '#222222')
    axes[0].set_ylabel('Inventari · ordre prefixat');axes[1].tick_params(labelleft=True)
    fig.suptitle('B6dc · Mateix pic agregat, vint contribucions visibles',fontsize=17,fontweight='bold',y=.98)
    fig.subplots_adjust(left=.08,right=.88,bottom=.11,top=.92,wspace=.25)
    cax=fig.add_axes([.91,.23,.018,.58]);fig.colorbar(im,cax=cax,label='Contribució al canvi global (punts percentuals)')
    fig.text(.48,.025,'Sostenir el pic: signe + en B23−B22 i − en B24−B23. Mateixos casos amb els vint suports.\nExcedent = original − centre. Descomposició descriptiva; sense atribució causal.',ha='center',fontsize=10)
    fig.savefig(png,dpi=160,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig);print(png);print(svg)


if __name__=='__main__':main()
