"""Draw B6ah paired normalized responses from the saved reconciliation only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve existing figure')
    data=json.loads(a.input.read_text(encoding='utf-8'))
    if data['scientific_status']!='completed-descriptive':raise ValueError('Figure requires all cases')
    effects={(r['cohort'],r['control'],r['depth']):r for r in data['effects']}
    colours={('A','rotate'):'#1368a8',('A','reverse'):'#7453a2',
             ('B','rotate'):'#b56519',('B','reverse'):'#16745a'}
    fig,axes=plt.subplots(1,2,figsize=(10,5.8),layout='constrained')
    for ax,depth in zip(axes,(23,24)):
        for (cohort,control),colour in colours.items():
            r=effects[cohort,control,depth]
            ys=[r[p]['gain_difference']['decimal']*1e6 for p in ('original','shifted')]
            ax.plot([0,1],ys,marker='o',lw=2.2,color=colour,
                    label=f'{cohort} · {"gir" if control=="rotate" else "inversió"}')
        ax.axhline(0,color='#555555',lw=1)
        ax.set_xticks([0,1],['H original','M + 512']);ax.set_xlim(-.15,1.15)
        ax.set_title(f'B{depth-1} → B{depth}');ax.grid(axis='y',alpha=.25)
        ax.set_ylabel('Diferència de G × 10⁶')
    fig.suptitle('Resposta a les mateixes reorganitzacions amb dues particions',fontsize=14,fontweight='bold')
    axes[1].legend(title='Cohort i control',frameon=False,loc='best')
    fig.text(.5,-.035,'G = massa transformada / bits de la predecessora pròpia.\n'
             'Cada punt es compara amb la referència de la mateixa partició; les escales verticals són independents.',
             ha='center',va='top',fontsize=9)
    fig.savefig(a.output,dpi=160,bbox_inches='tight',metadata={'Software':'matplotlib'})
    plt.close(fig);print(f'Saved: {a.output}')


if __name__=='__main__':main()
