"""B6bc figures derived only from the frozen, verified saved comparison."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parent/'results/hsi_v2/profile_intensity'
RUN=BASE/'central_1MiB_20261101'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()
def value(q):return q['numerator']/q['denominator'] if q else 0


def main():
    out=BASE/'readout_20261101/figure';out.mkdir(exist_ok=False)
    source=RUN/'comparison.json';verification=BASE/'readout_20261101/verification.json'
    assert json.loads(verification.read_text())['status']=='verified-literal-and-transport'
    data=json.loads(source.read_text());rows=list(data['controls'].values())
    seeds=(611080,611081,611082);colors=('#176b9c','#b75519','#6a4797')
    dose=[100*value(next(r for r in rows if r['cohort']==d)['moved_fraction']) for d in range(3)]
    fig,axes=plt.subplots(2,2,figsize=(12,8.5));fig.subplots_adjust(left=.085,right=.96,bottom=.12,top=.88,wspace=.32,hspace=.5)
    bound=[100*value(next(r for r in rows if r['cohort']==d)['ancestor_bound']) for d in range(3)]
    ax=axes[0,0];ax.plot(dose,bound,'s--',color='#777777',label='Cota: ascendents afectables A/T')
    for seed,color in zip(seeds,colors):
        s=sorted((r for r in rows if r['seed']==seed),key=lambda r:r['cohort'])
        ax.plot(dose,[100*value(r['TV']) for r in s],'o-',color=color,label=f'Permutació {seed-611079}',markersize=4)
    ax.set(xlabel='Material mogut (%)',ylabel='Distància global / cota (%)',title='1. Estabilitat protegida per construcció')
    ax.set_xscale('log');ax.set_xticks(dose,labels=['0,142','1,026','5,037']);ax.legend(fontsize=8)
    ax=axes[0,1]
    for seed,color in zip(seeds,colors):
        s=sorted((r for r in rows if r['seed']==seed),key=lambda r:r['cohort'])
        ax.plot(dose,[100*value(r['response']) for r in s],'o-',color=color,markersize=4)
        ax.plot(dose,[100*value(r['changed_fraction']) for r in s],'x--',color=color,alpha=.7)
    ax.plot([],[],'o-',color='#333333',label='Resposta agregada D/(2A)')
    ax.plot([],[],'x--',color='#333333',label='Ascendents amb rang canviat M/A')
    ax.set(xlabel='Material mogut (%)',ylabel='Fracció dels ascendents afectables (%)',title='2. La resposta dins del context afectable')
    ax.set_xscale('log');ax.set_xticks(dose,labels=['0,142','1,026','5,037']);ax.legend(fontsize=8)
    ax=axes[1,0];matrix=np.array([[d['L'] for d in r['contrast']['per_rank']] for r in rows])
    im=ax.imshow(matrix,cmap='RdBu_r',vmin=-19,vmax=19,aspect='auto')
    for i in range(9):
        for j in range(10):
            v=int(matrix[i,j]);ax.text(j,i,str(v),ha='center',va='center',fontsize=7,color='white' if abs(v)>12 else '#222222')
    labels=[f'{dose[r["cohort"]]:.3f}% / P{r["seed"]-611079}' for r in rows]
    ax.set_yticks(range(9),labels=labels,fontsize=8);ax.set_xticks(range(10),labels=range(1,11))
    ax.set(xlabel='Rang de reducció P',title='3. Tots els canvis del recompte L per rang')
    fig.colorbar(im,ax=ax,pad=.02,label='ΔL: control − referència')
    ax=axes[1,1];x=np.arange(9)
    ax.bar(x-.17,[r['M'] for r in rows],width=.34,color='#687e8c',label='Identitats que canvien de rang M')
    ax.bar(x+.17,[r['D']/2 for r in rows],width=.34,color='#1b907c',label='Canvi net de l’histograma D/2')
    ax.set_xticks(x,labels=[f'{r["cohort"]+1}/{r["seed"]-611079}' for r in rows],fontsize=8)
    ax.set(xlabel='Cohort / permutació',ylabel='Nombre de grups',title='4. La cancel·lació amaga part dels canvis')
    ax.legend(fontsize=8)
    for ax in (axes[0,0],axes[0,1],axes[1,1]):ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('B6bc · Reorganitzar el material no equival a alterar tot el perfil',fontsize=15,y=.97)
    fig.text(.5,.925,'Una finestra fixa d’1 MiB · 6.956 grups finits · 9 controls · Graph, Rope i reducció literal concordants',ha='center',fontsize=10)
    fig.text(.5,.047,'Cohorts niades d’una única finestra; línies com a guia visual, sense ajust ni inferència estadística.\n'
             'El màxim és 10 en tots els casos. Aquest pilot no mesura la cua de rang 32 de F₃ complet.',ha='center',fontsize=9)
    for ext in ('png','svg'):fig.savefig(out/('B6bc_intensity.'+ext),dpi=160)
    plt.close(fig)
    record=dict(schema='b6bc-saved-figure-v1',inputs={str(source):sha(source),str(verification):sha(verification)},
        code_sha256=sha(Path(__file__)),artifacts={p.name:sha(p) for p in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(out/'B6bc_intensity.png')


if __name__=='__main__':main()
