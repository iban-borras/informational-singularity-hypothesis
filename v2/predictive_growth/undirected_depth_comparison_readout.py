"""Plot frozen marginal centers and own-original empirical positions."""
import argparse,json,math
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('notes',type=Path);a=p.parse_args();n=json.loads(a.notes.read_text(encoding='utf-8'));c=n['comparison'];depths=c['depth_order']
    png=a.notes.with_name('centers_and_original_positions.png');svg=png.with_suffix('.svg');assert not png.exists() and not svg.exists()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1.4,1]})
    fig.suptitle('B6da · Originals i referències compatibles entre iteracions',fontsize=16,fontweight='bold',y=.97)
    x=range(3);percent=lambda v:100*float(F(v)) if v is not None else math.nan
    for key,label,color,style in [('original','Original','#30303b','o-'),('mean','Mitjana de referència','#197c72','s-'),('median','Mediana de referència','#b07932','^--')]:
        left.plot(x,[percent(v) for v in c['profiles'][key]],style,color=color,label=label,linewidth=2,markersize=7)
    left.set_xticks(list(x),['B'+d for d in depths]);left.set_ylim(0,100);left.yaxis.set_major_formatter(PercentFormatter(100));left.set_ylabel('S: mitjana de les vint proporcions')
    left.set_title('Perfils dels centres marginals',fontsize=12,pad=16);left.legend(loc='best',fontsize=10);left.grid(alpha=.2);left.spines[['top','right']].set_visible(False)
    for i,d in enumerate(depths):
        row=c['rows'][d];interval=row['original_comparison']['empirical_percentile_interval']
        if interval:
            low,high=map(percent,interval);mid=(low+high)/2
            right.errorbar(i,mid,yerr=[[mid-low],[high-mid]],fmt='o',capsize=6,color='#783a82',markersize=8)
            label=f'{low:.2f}%' if low==high else f'{low:.2f}–{high:.2f}%'
            right.annotate(label,(i,mid),xytext=(0,-17 if mid>90 else 12),textcoords='offset points',ha='center')
        else:right.text(i,50,'No definit',ha='center')
    right.set_xticks(list(x),[f"B{d}\n{c['rows'][d]['full_support']} / {c['rows'][d]['attempts']:,}\namb suport" for d in depths])
    right.set_xlim(-.5,2.5);right.set_ylim(-5,105);right.set_yticks([0,25,50,75,100]);right.yaxis.set_major_formatter(PercentFormatter(100));right.set_ylabel('Percentil empíric de cada original')
    right.set_title('Posició dins de la seua referència',fontsize=12,pad=16);right.grid(axis='y',alpha=.2);right.spines[['top','right']].set_visible(False)
    fig.text(.5,.02,'Condicionat als vint suports; marges propis. Perfils descriptius, no trajectòries conjuntes ni p-valors.',ha='center',fontsize=10.5)
    fig.tight_layout(rect=(0,.065,1,.92));fig.savefig(png,dpi=160,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig);print(png);print(svg)


if __name__=='__main__':main()
