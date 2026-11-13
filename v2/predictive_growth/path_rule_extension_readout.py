"""Display the four frozen B6dv tests and all32 signed differences."""
import hashlib,json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np

REPO=Path(__file__).resolve().parents[2];ROOT=REPO.parent
BASE=REPO/'results/hsi_v2/path_rule_extension';RUN=BASE/'B22_B23_B24_two_new_paths_20261106'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def build():
    start=time.perf_counter();out=BASE/'readout_final_20261106';out.mkdir(exist_ok=False)
    result=json.loads((RUN/'evaluation.json').read_text());rows=result['cases']
    percent=lambda x:100*x['numerator']/x['denominator']
    labels=[f"B{r['target_depth']} · g{r['source_path']}→h{r['target_path']}" for r in rows]
    errors=[percent(r['relative_L1']) for r in rows];copies=[percent(r['copy_relative_L1_same_denominator']) for r in rows]
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.2),layout='constrained');fig.suptitle('B6dv · dos camins nous, criteris fixats abans dels recomptes',fontsize=15)
    ax=axes[0];x=np.arange(4);ax.bar(x,errors,color=['#36868a' if r['primary_pass'] else '#c66345' for r in rows])
    ax.axhline(.01,color='#303941',ls='--',lw=1.5,label='Llindar prefixat: 0,01%')
    for i,v in enumerate(errors):ax.text(i,v+.0003,f'{v:.5f}%',ha='center',fontsize=9)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,.014),ylabel='L1 / total predit (%)',title='Criteri principal: passen 2 de 4 casos')
    ax.tick_params(axis='x',rotation=18);ax.legend(loc='upper left',fontsize=9);ax.spines[['top','right']].set_visible(False)
    ax=axes[1];delta=np.array([r['delta'] for r in rows]);im=ax.imshow(delta,cmap='coolwarm',norm=SymLogNorm(linthresh=10,vmin=-2000,vmax=2000),aspect='auto')
    for i in range(4):
        for j in range(8):ax.text(j,i,f'{delta[i,j]:+d}',ha='center',va='center',fontsize=9,color='white' if abs(delta[i,j])>150 else '#202020')
    ax.set(xticks=range(8),xticklabels=[f'c{i}' for i in range(8)],yticks=range(4),yticklabels=labels,xlabel='Mateixos huit continguts',title='Totes les diferències: 30 negatives, 2 positives')
    fig.colorbar(im,ax=ax,label='Observat − predit (ocurrències)')
    fig.supxlabel('Control de dues còpies: errors del 22,73%–23,70%, amb el mateix denominador. Les dues diferències positives trenquen el criteri direccional.',fontsize=9)
    fig.savefig(out/'fixed_path_test.png',dpi=160);fig.savefig(out/'fixed_path_test.svg');plt.close(fig)
    data=dict(primary_verdict=result['primary_verdict'],directional_verdict=result['directional_verdict'],labels=labels,aggregate_errors_percent=errors,copy_errors_percent_same_denominator=copies,signed_differences=delta.tolist(),threshold_percent=.01,threshold_changed=False)
    (out/'display_data.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    m=dict(status='completed',schema='hsi-v2-fixed-path-display-v1',inputs={p.relative_to(ROOT).as_posix():sha(p) for p in (RUN/'evaluation.json',RUN/'prediction_contract.json',RUN/'manifest.json')},code_sha256=sha(Path(__file__)),elapsed_seconds=time.perf_counter()-start,artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in out.iterdir()})
    (out/'display_manifest.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8');print(json.dumps(dict(output=str(out),seconds=m['elapsed_seconds'])))


if __name__=='__main__':build()
