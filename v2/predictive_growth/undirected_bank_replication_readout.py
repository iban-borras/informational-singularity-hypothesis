"""Render the frozen two-bank profiles and own-original deviations."""
import argparse,json,math
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('notes',type=Path);a=p.parse_args()
    c=json.loads(a.notes.read_text(encoding='utf-8'))['comparison'];depths=('22','23','24')
    png=a.notes.with_name('bank_centers_and_deviations.png');svg=png.with_suffix('.svg')
    assert not png.exists() and not svg.exists()
    pct=lambda v:100*float(F(v)) if v is not None else math.nan
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex='col')
    fig.suptitle('B6db · Centres compatibles i desviacions dels originals',fontsize=16,fontweight='bold',y=.98)
    x=range(3);colors={'original':'#30303b','mean':'#197c72','median':'#b07932'}
    offsets=[abs(pct(v)) for b in c['banks'].values() for row in b['original_minus_center'].values() for v in row.values() if v is not None]
    bound=max(5,math.ceil(max(offsets,default=0)/5)*5)
    for col,name in enumerate(('old','new')):
        bank=c['banks'][name];top,bottom=axes[:,col]
        for key,label,style in [('original','Original','o-'),('mean','Mitjana de referència','s-'),('median','Mediana de referència','^--')]:
            top.plot(x,[pct(v) for v in bank['profiles'][key]],style,color=colors[key],label=label,linewidth=2,markersize=7)
        top.set_title(f'Banc {name} · mateixos vint inventaris',fontsize=12,pad=12)
        top.set_ylim(0,100);top.yaxis.set_major_formatter(PercentFormatter(100));top.legend(fontsize=9,loc='lower center')
        for key,label,style in [('mean','Original − mitjana','s-'),('median','Original − mediana','^--')]:
            bottom.plot(x,[pct(bank['original_minus_center'][d][key]) for d in depths],style,color=colors[key],label=label,linewidth=2,markersize=7)
        bottom.axhline(0,color='#666666',linewidth=1);bottom.set_ylim(-bound-3,bound+3);bottom.legend(fontsize=9,loc='lower center')
        bottom.set_xticks(list(x),[f"B{d}\n{bank['rows'][d]['full_support']} / {bank['rows'][d]['attempts']:,}\namb suport" for d in depths])
        for ax in (top,bottom):
            ax.set_xlim(-.3,2.3);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel('S: mitjana de les vint proporcions')
    axes[1,0].set_ylabel('Desviació del propi original (pp)')
    fig.text(.5,.018,'Marges propis i suport complet. Referències descriptives; els bancs comparteixen història.',ha='center',fontsize=10.5)
    fig.tight_layout(rect=(0,.055,1,.95),h_pad=2)
    fig.savefig(png,dpi=160,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig)
    print(png);print(svg)


if __name__=='__main__':main()
