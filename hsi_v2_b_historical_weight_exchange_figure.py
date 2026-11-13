"""B6br descriptive figure from verified saved outputs; no experimental computation."""
import json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO=Path(__file__).resolve().parent
BASE=REPO/'results/hsi_v2/historical_weight_exchange'
RUN=BASE/'B22_one_fixed_exchange_20261102'
OUT=BASE/'readout_20261102/figure'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest().upper()


def main():
    files=[RUN/'source_certificate.json',RUN/'treated_certificate.json',RUN/'reference_Graph_profile.json',RUN/'treated_Graph_profile.json',
        RUN/'comparison.json',BASE/'readout_20261102/verification.json']
    before,after,p,q,c,v=map(read,files)
    assert c['verdict']=='prediction-matched' and all(c['checks'].values()) and p==q
    assert v['status']=='verified-exact-word-literal-parents-saved-profiles-joints'
    OUT.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'b6br-one-exchange'})
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),gridspec_kw={'width_ratios':[1,1.4]})
    fig.subplots_adjust(left=.07,right=.97,bottom=.23,top=.77,wspace=.32)
    fig.suptitle('B22: canvia l’assignació dels pesos; el perfil es conserva',x=.07,ha='left',y=.96,fontsize=15,fontweight='bold')
    fig.text(.07,.875,'Un únic intercanvi històric executat · mateix arbre, rangs, valors i abasts',fontsize=10.5,color='#555555')
    ax=axes[0];width=.32
    for shift,data,label,color in [(-width/2,before,'Original','#426b9a'),(width/2,after,'Tractat','#df8340')]:
        values=[data['sides'][role]['features']['W'] for role in ('left','right')]
        bars=ax.bar([shift,1+shift],values,width,label=label,color=color)
        ax.bar_label(bars,padding=3)
    ax.set(xticks=[0,1],xticklabels=['A · R = 0','B · R = 1'],ylabel='Pes W del grup',ylim=(0,18),title='Canvi local mesurat')
    ax.legend(frameon=False,fontsize=9);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
    ax=axes[1];ranks=[v['rank'] for v in p['ranks']];weights=[v['W'] for v in p['ranks']]
    ax.plot(ranks,weights,color='#426b9a',lw=1.8,label='Original')
    ax.plot(ranks,[v['W'] for v in q['ranks']],ls='none',marker='o',ms=4,mfc='none',mec='#df8340',label='Tractat')
    ax.set(yscale='log',xlabel='Rang de reducció r',ylabel='W total del rang (escala log)',title='Perfil global superposat: 27 rangs')
    ax.set_xticks([1,5,10,15,20,25,27]);ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.15)
    fig.text(.07,.115,'Mesurat: ΔΣWR = +8  ·  ΔΣZR = +3.  L, W i Z totals són idèntics a cada rang.',fontsize=10.5)
    fig.text(.07,.055,'Al rang 2 intrínsec: ΔE_W[R] = 1 / 2.777.610.873 ≈ 3,6002 × 10⁻¹⁰; el signe agregat continua negatiu.',fontsize=9,color='#555555')
    for ext in ('png','svg'):fig.savefig(OUT/('one_exchange.'+ext),dpi=180,facecolor='white',metadata={'Date':None} if ext=='svg' else None)
    plt.close(fig)
    payload=dict(schema='b6br-descriptive-figure-v1',script_sha256=sha(Path(__file__)),inputs={str(p.relative_to(REPO)):sha(p) for p in files},
        artifacts={p.name:sha(p) for p in OUT.iterdir() if p.is_file()},scope='saved verified outputs only; source and treated full count profiles identical; no new experiment')
    (OUT/'manifest.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    print(OUT/'one_exchange.png')


if __name__=='__main__':main()
