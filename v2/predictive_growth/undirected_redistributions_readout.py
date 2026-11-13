"""Render the frozen B6cy empirical distribution; no new sampling or inference."""
import argparse,json
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('notes',type=Path);a=p.parse_args()
    notes=json.loads(a.notes.read_text(encoding='utf-8'));q=notes['statistics'];c=q['conditional'];n=q['full_support']
    assert n>0 and sum(x['count'] for x in c['score_distribution'])==n
    png=a.notes.with_name('empirical_distribution.png');svg=png.with_suffix('.svg')
    assert not png.exists() and not svg.exists(),'New figure artifacts only'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1,2.3]})
    fig.suptitle('B6cy · Redistribucions físiques no dirigides en B23',fontsize=16,fontweight='bold',y=.97)
    left.bar(['Suport\ncomplet','Suport\nperdut'],[n,q['support_loss']],color=['#197c72','#b9bfc5'],width=.65)
    for i,k in enumerate([n,q['support_loss']]):left.text(i,k+22,f'{k:,}\n{100*k/q["attempts"]:.2f}%',ha='center',va='bottom')
    left.set_ylim(0,q['attempts']*1.15);left.set_ylabel('Intents');left.set_title('Tots els 1.024 intents',fontsize=12,pad=16)
    left.spines[['top','right']].set_visible(False)
    xs=[0.];ys=[0.];total=0
    for row in c['score_distribution']:
        total+=row['count'];xs.append(100*float(F(row['score'])));ys.append(total/n)
    xs.append(100.);ys.append(1.)
    right.step(xs,ys,where='post',color='#197c72',linewidth=2,label='CDF empírica (n = 33)')
    original=100*float(F(notes['original_score']));threshold=100*float(F(notes['b24_threshold']))
    right.axvline(threshold,color='#ad7026',linestyle='--',label=f'Llindar B24: {threshold:.2f}%')
    right.axvline(original,color='#783a82',linestyle='--',label=f'Original B23: {original:.2f}%')
    right.set_xlim(40,90);right.set_ylim(0,1.04);right.yaxis.set_major_formatter(PercentFormatter(1));right.xaxis.set_major_formatter(PercentFormatter(100))
    right.set_xlabel('S: mitjana de les vint proporcions');right.set_ylabel('Fracció observada amb score ≤ S')
    right.set_title('Només intents amb els vint suports',fontsize=12,pad=16);right.grid(alpha=.2);right.legend(loc='lower right',fontsize=10)
    right.spines[['top','right']].set_visible(False)
    fig.text(.5,.02,'Original: 28 per davall · 0 empats · 5 per damunt. Pilot descriptiu; no és un p-valor.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.065,1,.92));fig.savefig(png,dpi=160,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig)
    print(png);print(svg)


if __name__=='__main__':main()
