"""Plot the two frozen B6cy/B6cz empirical distributions separately."""
import argparse,json
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('notes',type=Path);a=p.parse_args()
    notes=json.loads(a.notes.read_text(encoding='utf-8'));lots=notes['lots'];comparison=notes['comparison']
    png=a.notes.with_name('separate_batch_distributions.png');svg=png.with_suffix('.svg')
    assert not png.exists() and not svg.exists(),'New figure artifacts only'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1,2.3]})
    fig.suptitle('B6cy / B6cz · Dos lots prefixats de redistribucions en B23',fontsize=16,fontweight='bold',y=.97)
    colors=['#8d8d8d','#197c72'];names=['B6cy','B6cz'];rates=[100*x['full_support']/x['attempts'] for x in lots]
    left.bar(names,rates,color=colors,width=.6)
    for i,(q,rate) in enumerate(zip(lots,rates)):
        left.text(i,rate+.12,f"{q['full_support']} / {q['attempts']:,}\n{rate:.2f}%",ha='center',va='bottom')
        c=q['conditional'];n=q['full_support'];hist=c['score_distribution']
        assert sum(r['count'] for r in hist)==n
        if n:
            xs=[0.];ys=[0.];total=0
            for r in hist:total+=r['count'];xs.append(100*float(F(r['score'])));ys.append(total/n)
            xs.append(100.);ys.append(1.)
            right.step(xs,ys,where='post',color=colors[i],linewidth=2,label=f'{names[i]} (n = {n})')
    left.set_ylim(0,max(rates+[1])*1.45);left.yaxis.set_major_formatter(PercentFormatter(100))
    left.set_ylabel('Fracció de tots els intents');left.set_title('Suport complet',fontsize=12,pad=16);left.spines[['top','right']].set_visible(False)
    original=100*float(F(comparison['original_score']));target=100*float(F(comparison['b24_threshold']))
    right.axvline(target,color='#ad7026',linestyle='--',label=f'Llindar B24: {target:.2f}%')
    right.axvline(original,color='#783a82',linestyle='--',label=f'Original B23: {original:.2f}%')
    right.set_xlim(0,100);right.set_ylim(0,1.04);right.yaxis.set_major_formatter(PercentFormatter(1));right.xaxis.set_major_formatter(PercentFormatter(100))
    right.set_xlabel('S: mitjana de les vint proporcions');right.set_ylabel('Fracció observada amb score ≤ S')
    right.set_title('Distribucions condicionades al suport complet',fontsize=12,pad=16);right.grid(alpha=.2);right.legend(loc='lower right',fontsize=9)
    right.spines[['top','right']].set_visible(False)
    fig.text(.5,.02,'Lots separats, repeticions conservades. Comparació descriptiva; no és un test d’equivalència.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.065,1,.92));fig.savefig(png,dpi=160,facecolor='white');fig.savefig(svg,facecolor='white');plt.close(fig)
    print(png);print(svg)


if __name__=='__main__':main()
