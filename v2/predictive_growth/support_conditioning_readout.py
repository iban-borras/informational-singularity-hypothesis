"""Plot distinct joint and inventory-wise reference means and their difference."""
import argparse,json
from pathlib import Path
from fractions import Fraction as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('notes',type=Path);a=p.parse_args();n=json.loads(a.notes.read_text(encoding='utf-8'));r=n['conditioning']
    png=a.notes.with_name('joint_and_own_support.png');svg=png.with_suffix('.svg');assert not png.exists() and not svg.exists()
    pct=lambda x:100*float(F(x));plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex='col');x=range(3);depths=('22','23','24')
    bound=max(2,max(abs(pct(v)) for b in ('old','new') for v in r['profiles'][b]['adjustment']))*1.25
    for col,bank in enumerate(('old','new')):
        top,bottom=axes[:,col];data=r['profiles'][bank]
        for key,label,color,style in [('joint','M · suport conjunt','#197c72','s-'),('own','Q · suport propi per inventari','#713f8f','o--')]:
            top.plot(x,list(map(pct,data[key])),style,color=color,label=label,linewidth=2,markersize=7)
        top.set_title('Banc '+bank);top.set_ylim(0,100);top.yaxis.set_major_formatter(PercentFormatter(100));top.legend(loc='lower center',fontsize=10)
        bottom.plot(x,list(map(pct,data['adjustment'])),'o-',color='#a46d20',linewidth=2);bottom.axhline(0,color='#555555',linewidth=1);bottom.set_ylim(-bound,bound)
        bottom.set_xticks(list(x),[f'B{d}' for d in depths]);bottom.set_title('D = M − Q · diferència descriptiva',fontsize=11)
        for i,v in enumerate(data['adjustment']):bottom.annotate(f'{pct(v):+.2f} pp',(i,pct(v)),xytext=(0,10 if pct(v)>=0 else -18),textcoords='offset points',ha='center',fontsize=10)
        for ax in (top,bottom):ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.set_xlim(-.3,2.3)
    axes[0,0].set_ylabel('Mitjana de les vint proporcions');axes[1,0].set_ylabel('Diferència (punts percentuals)')
    fig.suptitle('B6dd · Què canvia en exigir els vint suports alhora?',fontsize=17,fontweight='bold',y=.98)
    fig.text(.5,.025,'Q combina suports diferents per inventari: no és S sobre intents incomplets.\nMateixos registres, sense imputació de zeros ni interpretació causal.',ha='center',fontsize=10.5)
    fig.tight_layout(rect=(0,.09,1,.94),h_pad=2);fig.savefig(png,dpi=160,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig);print(png);print(svg)


if __name__=='__main__':main()
