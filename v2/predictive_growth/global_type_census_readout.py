"""B6du descriptive display; all25 cross-path comparisons, explicitly posthoc."""
from fractions import Fraction
import hashlib,json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
import numpy as np

REPO=Path(__file__).resolve().parents[2]
ROOT=REPO.parent
BASE=REPO/'results/hsi_v2/global_type_census'
RUN=BASE/'B22_B23_B24_fixed40_patch1_20261106'


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def build():
    started=time.perf_counter();out=BASE/'readout_final_20261106';out.mkdir(exist_ok=False)
    counts=json.loads((RUN/'comparison.json').read_text())['counts'];summary={};lags={}
    def ratio(a,b):
        f=Fraction(a,b);return dict(numerator=f.numerator,denominator=f.denominator,percent=100*float(f))
    for d,n in counts.items():
        total=sum(map(sum,n['table']));eligible=n['eligible_rank2']
        summary[d]=dict(typed40=total,eligible_rank2=eligible,literal8=sum(n['content_counts']),path5=sum(n['path_counts']),typed_fraction=ratio(total,eligible),literal_fraction=ratio(sum(n['content_counts']),eligible),path_fraction=ratio(sum(n['path_counts']),eligible))
    for d in ('23','24'):
        before=counts[str(int(d)-1)];after=counts[d];rows=[]
        for g,a in enumerate(before['table']):
            for h,b in enumerate(after['table']):
                delta=[y-x for x,y in zip(a,b)];distance=sum(map(abs,delta));den=sum(a)
                rows.append(dict(source_path=g,target_path=h,source_total=den,target_total=sum(b),signed_literal_differences=delta,l1_difference=distance,l1_relative=ratio(distance,den),class_path_difference=after['path_counts'][h]-before['path_counts'][g]))
        lags[d]=rows
        total=summary[d]['typed40'];copied=2*summary[str(int(d)-1)]['typed40']
        summary[d].update(explicit_copied= copied,remainder=total-copied,copied_fraction=ratio(copied,total))
    data=dict(status='descriptive-posthoc-display',summary=summary,all50_lag_comparisons=lags,lag_relations_preregistered=False,lag_relations_are_lineages=False,significance_test=False,new_source_queries=0)
    (out/'descriptive.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    fig.suptitle('B22 → B23 → B24: recompte global dels 40 tipus fixats',fontsize=17)
    ax=axes[0,0];x=np.arange(3);totals=[summary[d]['typed40']/1e6 for d in ('22','23','24')]
    inherited=[totals[0],summary['23']['explicit_copied']/1e6,summary['24']['explicit_copied']/1e6]
    rest=[0,summary['23']['remainder']/1e6,summary['24']['remainder']/1e6]
    ax.bar(x,inherited,color=['#a5acb4','#397fb1','#397fb1'],label='Dues còpies explícites (B23/B24)')
    ax.bar(x,rest,bottom=inherited,color='#e5a04c',label='Resta del recompte')
    for i,v in enumerate(totals):ax.text(i,v+17,f'{v:,.1f}',ha='center',fontsize=10)
    ax.set(xticks=x,xticklabels=['B22','B23','B24'],ylabel='Milions d’ocurrències',title='A. Creixement i balanç exacte de còpies',ylim=(0,1300))
    ax.legend(handles=[Patch(color='#a5acb4',label='B22: recompte inicial'),Patch(color='#397fb1',label='Dues còpies explícites (B23/B24)'),Patch(color='#e5a04c',label='Resta del recompte')],loc='upper left',fontsize=9);ax.spines[['top','right']].set_visible(False)
    ax=axes[0,1]
    for key,label,color in [('literal_fraction','Huit literals, qualsevol camí','#8061a8'),('path_fraction','Cinc camins, qualsevol literal','#34895d'),('typed_fraction','Intersecció: els 40 tipus','#397fb1')]:
        y=[summary[d][key]['percent'] for d in ('22','23','24')];ax.plot(x,y,'o-',color=color,label=label)
        for i,v in enumerate(y):ax.annotate(f'{v:.2f}%',(i,v),xytext=(0,-16 if key=='typed_fraction' else 8),textcoords='offset points',ha='center',fontsize=9,color=color)
    ax.set(xticks=x,xticklabels=['B22','B23','B24'],ylim=(0,105),ylabel='% de la classe de rang 2 prefixada',title='B. Cobertura: també es publica el que queda fora')
    ax.legend(loc='lower left',fontsize=9);ax.spines[['top','right']].set_visible(False)
    for ax,d,panel in zip(axes[1],('23','24'),('C','D')):
        matrix=np.zeros((5,5))
        for row in lags[d]:matrix[row['target_path'],row['source_path']]=row['l1_relative']['percent']
        im=ax.imshow(matrix,norm=LogNorm(vmin=.001,vmax=2000),cmap='viridis_r',aspect='auto')
        for h in range(5):
            for g in range(5):
                v=matrix[h,g];label=f'{v:.4f}%' if v<.1 else f'{v:.1f}%'
                ax.text(g,h,label,ha='center',va='center',fontsize=9,color='white' if v>2 else '#17222b')
        ax.set(xticks=range(5),yticks=range(5),xticklabels=[f'g{i}' for i in range(5)],yticklabels=[f'g{i}' for i in range(5)],xlabel=f'Tipus a B{int(d)-1}',ylabel=f'Tipus a B{d}',title=f'{panel}. Totes les comparacions de camins: B{int(d)-1} → B{d}')
    fig.colorbar(im,ax=list(axes[1]),label='Diferència L1 / total del tipus precedent (%) · escala log')
    fig.supxlabel('C–D: exploració posterior al cens. Mateixos huit literals; menor valor = recomptes més pròxims. No és una prova de llinatge.',fontsize=10)
    fig.savefig(out/'global_counts_and_lags.png',dpi=160);fig.savefig(out/'global_counts_and_lags.svg');plt.close(fig)
    manifest=dict(schema='hsi-v2-descriptive-display-v1',status='completed',inputs={str(p.relative_to(ROOT)):digest(p) for p in (RUN/'comparison.json',RUN/'vocabulary.json',RUN/'manifest.json')},code_sha256=digest(Path(__file__)),elapsed_seconds=time.perf_counter()-started,posthoc_lag_comparison=True,artifacts={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in out.iterdir()})
    (out/'display_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(out),elapsed_seconds=manifest['elapsed_seconds'],summary=summary),indent=2))


if __name__=='__main__':build()
