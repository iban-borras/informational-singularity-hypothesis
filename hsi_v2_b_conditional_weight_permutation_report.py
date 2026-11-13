"""B6bt descriptive figure/notes from verified saved exact histograms."""
from fractions import Fraction
from pathlib import Path
import hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO=Path(__file__).resolve().parent
BASE=REPO/'results/hsi_v2/conditional_weight_permutation'
RUN=BASE/'B22_conditional_20261102'
OUT=BASE/'readout_20261102'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest().upper()


def main():
    files=[OUT/'analysis.json',OUT/'verification.json',RUN/'global.json',RUN/'within_quarters.json',RUN/'cohort.json',RUN/'cardinality.json']
    a,v,global_law,blocked,rows,cards=map(read,files);assert v['status']=='verified-every-exact-histogram-bin'
    d=a['analysis'];total=sum(r['W'] for r in rows);mean_r=sum(r['R'] for r in rows)/len(rows);original=d['laws']['global']['W']['G']['original']['decimal']
    f=lambda r:Fraction(r['numerator'],r['denominator'])
    parts=d['decomposition']['W']['G'];den=f(parts['original_minus_global'])
    shares={k:f(parts[k])/den for k in ('between_quarter_term','within_quarter_residual')}
    notes=dict(schema='b6bt-derived-notes-v1',cohort_W=total,cohort_Z=sum(r['Z'] for r in rows),
        signed_W_decomposition_shares={k:dict(numerator=x.numerator,denominator=x.denominator,decimal=float(x)) for k,x in shares.items()},
        producer_bytes=sum(p.stat().st_size for p in RUN.iterdir() if p.is_file()),
        scope='Exact descriptive arithmetic of saved verified distributions; no new inference, cohort or experiment')
    with (OUT/'readout_notes.json').open('x',encoding='utf-8') as out:json.dump(notes,out,indent=2,sort_keys=True);out.write('\n')
    folder=OUT/'figure';folder.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'b6bt-two-conditional-laws'})
    fig,axes=plt.subplots(1,2,figsize=(12,6),gridspec_kw={'width_ratios':[1.25,1]})
    fig.subplots_adjust(left=.08,right=.98,bottom=.25,top=.76,wspace=.33)
    fig.suptitle('B22: l’original dins de les dues distribucions compatibles',x=.06,ha='left',y=.96,fontsize=15,fontweight='bold')
    fig.text(.06,.88,'Cohort fixa de 16 grups · recompte exacte · repeticions conservades amb la seua multiplicitat',fontsize=10.5,color='#555555')
    ax=axes[0]
    for name,h,color,label in [('global',global_law['histograms']['W'],'#376b97','Redistribució global'),('within_quarters',blocked['W'],'#ce813c','Només dins dels quarts')]:
        mass=sum(r['count'] for r in h);cum=0;xs=[h[0]['score']/total-mean_r-.01];ys=[0]
        for r in h:cum+=r['count'];xs.append(r['score']/total-mean_r);ys.append(cum/mass)
        ax.step(xs,ys,where='post',color=color,lw=1.7,label=label)
        p=d['laws'][name]['W']['position']['inclusive_lower']['decimal'];ax.plot(original,p,'o',color=color,ms=6)
        ax.annotate(f'{100*p:.2f}%',(original,p),xytext=(-42,8 if name=='global' else -20),textcoords='offset points',color=color,fontweight='bold')
    ax.axvline(original,color='#333333',ls='--',lw=1);ax.text(original+.018,.56,'Original\n−0,15789',fontsize=9)
    ax.set(xlabel='G = E_W[R] − E[R]',ylabel='Massa acumulada: Pr(G ≤ g)',ylim=(-.025,1.03),title='Posició de l’original, inclosos els empats')
    ax.grid(alpha=.15);ax.legend(loc='lower right',frameon=False,fontsize=8.5)
    ax=axes[1];keys=['between_quarter_term','within_quarter_residual','original_minus_global'];vals=[parts[k]['decimal'] for k in keys]
    bars=ax.bar([0,1,2],vals,color=['#ce813c','#758793','#376b97'],width=.58)
    ax.axhline(0,color='#777777',lw=.8);ax.bar_label(bars,labels=[f'{x:.5f}' for x in vals],padding=4,fontsize=10)
    ax.set(xticks=[0,1,2],xticklabels=['Terme entre\nquarts','Residu dins\ndels quarts','Bretxa\noriginal'],ylabel='Contribució a G',ylim=(-.19,.015),title='Descomposició exacta de la bretxa')
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.text(.06,.14,'25,74% (global) i 11,81% (dins dels quarts) tenen una associació igual o més negativa que l’original.',fontsize=10)
    fig.text(.06,.085,'Els termes entre/dins dels quarts representen el 45,54% / 54,46% de la bretxa: balanç, no causalitat.',fontsize=10,color='#555555')
    fig.text(.06,.035,'Referències condicionals retrospectives. No són probabilitats del generador H ni p-valors històrics.',fontsize=9,color='#555555')
    for ext in ('png','svg'):fig.savefig(folder/('conditional_distributions.'+ext),dpi=180,facecolor='white',metadata={'Date':None} if ext=='svg' else None)
    plt.close(fig)
    manifest=dict(schema='b6bt-descriptive-report-v1',script_sha256=sha(Path(__file__)),inputs={str(p.relative_to(REPO)):sha(p) for p in files},
        artifacts={str(p.relative_to(OUT)):sha(p) for p in [OUT/'readout_notes.json',*folder.iterdir()]})
    with (OUT/'report_manifest.json').open('x',encoding='utf-8') as out:json.dump(manifest,out,indent=2,sort_keys=True);out.write('\n')
    print(folder/'conditional_distributions.png')


if __name__=='__main__':main()
