"""B6bs descriptive tables and figure from verified saved outputs only."""
import argparse,hashlib,json
from pathlib import Path
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v2.predictive_growth.historical_weight_cohort import joint,LABELS

REPO=Path(__file__).resolve().parent
BASE=REPO/'results/hsi_v2/historical_weight_cohort'
RUN=BASE/'B22_fixed_cohort_20261102'
OUT=BASE/'readout_20261102'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest().upper()


def difference(a,b):
    if a is None or b is None:return None
    f=Fraction(b['numerator'],b['denominator'])-Fraction(a['numerator'],a['denominator'])
    return joint.ratio(f.numerator,f.denominator)


def describe(rows):
    s=joint.stats(rows)
    return dict(**s,gap_W=difference(s['mean_R'],s['mean_R_W']),gap_Z=difference(s['mean_R'],s['mean_R_Z']))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--revision',type=int,default=1);args=parser.parse_args()
    assert args.revision>=1
    files=[OUT/'analysis.json',OUT/'verification.json',RUN/'selection.json',RUN/'predictions.json',RUN/'reference_certificate.json',RUN/'measurements.json']
    a,v,sel,pred,cert,cost=map(read,files)
    assert v['status']=='verified-fixed-cohort-controls' and a['verdict']=='prediction-matched'
    tables={}
    for label in ('reference',*LABELS):
        path=RUN/(label+'_joint_upward.json');files.append(path);tables[label]=read(path)['cells']
    domains={'all_finite':lambda r:True,'targets_full':lambda r:r['rank']>=2,
        'targets_intrinsic':lambda r:r['rank']>=2 and r['termination'] in joint.INTERNAL,
        'targets_boundary':lambda r:r['rank']>=2 and r['termination'] not in joint.INTERNAL}
    summaries={}
    for domain,keep in domains.items():
        ranks=sorted({r['rank'] for r in tables['reference'] if keep(r)});summary={}
        for rank in (None,*ranks):
            key='aggregate' if rank is None else str(rank)
            rows={name:describe([r for r in table if keep(r) and (rank is None or r['rank']==rank)]) for name,table in tables.items()}
            summary[key]=dict(words=rows,deltas={name:{k:difference(rows['reference'][k],rows[name][k]) for k in ('mean_R','mean_R_W','mean_R_Z','gap_W','gap_Z')} for name in LABELS})
        summaries[domain]=summary
    parents=[r['context']['stop_parent'] for r in sel['cohort']]
    overlaps=[[sel['cohort'][i]['id'],sel['cohort'][j]['id']] for i,x in enumerate(parents) for j,y in enumerate(parents) if i<j and max(x['start'],y['start'])<min(x['stop'],y['stop'])]
    counts={str(q):sum(r['quarter']==q for r in sel['records']) for q in range(4)}
    eligible={str(q):sum(r['quarter']==q and r['admission_reason']=='eligible' for r in sel['records']) for q in range(4)}
    notes=dict(schema='b6bs-saved-descriptive-tables-v1',domains=summaries,saved_candidates_per_quarter=counts,eligible_per_quarter=eligible,
        context_overlap_pairs=overlaps,unique_target_words=cert['unique_target_words'],unique_parent_words=cert['unique_parent_words'],
        independent_lineages_certified=False,source_selection_queries=sel['directed_queries'],literal_search_bytes=sel['literal_search_bytes'],
        global_P_calls=sum(len(x['per_pass']) for x in cost),producer_bytes=sum(f.stat().st_size for f in RUN.iterdir() if f.is_file()),
        intensity={name:{k:pred['controls'][name][k] for k in ('assigned_slots','content_changed_slots','transported_bits')} for name in LABELS},
        statement='Descriptive arithmetic from complete verified saved tables; no new source selection, P/H, census or null inference.')
    if (OUT/'readout_notes.json').exists():assert read(OUT/'readout_notes.json')==notes
    else:
        with (OUT/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,indent=2,sort_keys=True);f.write('\n')
    folder=OUT/('figure' if args.revision==1 else f'figure_revision{args.revision}');folder.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'b6bs-fixed-cohort'})
    fig,axes=plt.subplots(1,2,figsize=(12,6),gridspec_kw={'width_ratios':[1.4,1]})
    fig.subplots_adjust(left=.17,right=.97,bottom=.24,top=.76,wspace=.48)
    fig.suptitle('B22: una mateixa estructura admet associacions de signe diferent',x=.04,ha='left',y=.96,fontsize=15,fontweight='bold')
    fig.text(.04,.88,'16 grups fixos · 4 per quart de B22 · 5 redistribucions conjuntes executades',fontsize=11,color='#555555')
    order=['minimum','reference','reverse','cycle5','cycle1','maximum']
    names=['Mínim construït','Original','Inversió','Cicle 5','Cicle 1','Màxim construït']
    values=[pred['reference']['gap_W']['decimal'] if name=='reference' else a['comparison']['controls'][name]['cohort_after']['gap_W']['decimal'] for name in order]
    colors=['#d49449' if name in ('minimum','maximum') else '#376b97' if name=='reference' else '#758793' for name in order]
    ax=axes[0];ax.axvline(0,color='#777777',lw=.8);ax.barh(names,values,color=colors,height=.6);ax.invert_yaxis()
    for i,x in enumerate(values):ax.text(x+(.025 if x>=0 else -.025),i,f'{x:+.4f}',ha='left' if x>=0 else 'right',va='center',fontsize=9)
    ax.set(xlim=(-.83,1.0),xlabel='E_W[R] − E[R] dins de la cohort',title='Associació local mesurada');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    ax=axes[1];p=RUN/'reference_Graph_profile.json';files.append(p);profile=read(p)
    ranks=[r['rank'] for r in profile['ranks']];weights=[r['W'] for r in profile['ranks']]
    ax.plot(ranks,weights,color='#376b97',lw=1.8,label='Original')
    for name in LABELS:
        path=RUN/(name+'_Graph_profile.json');files.append(path);other=read(path);assert other==profile
    ax.plot(ranks,weights,ls='none',marker='o',ms=4,mfc='none',mec='#d49449',label='Els 5 controls (coincidents)')
    ax.set(yscale='log',xlabel='Rang de reducció',ylabel='W total del rang (escala log)',title='Perfil global conservat: 27 rangs')
    ax.set_xticks([1,5,10,15,20,25,27]);ax.legend(frameon=False,fontsize=9);ax.grid(alpha=.15)
    fig.text(.04,.14,'Els extrems són algebraics. L’original ocupa el 30,71% de l’interval assolible; això no és un percentil.',fontsize=10)
    fig.text(.04,.08,'Efecte global màxim al rang 2 intrínsec: ΔE_W[R] ≈ +9,63 × 10⁻⁸. La bretxa global continua negativa.',fontsize=10,color='#555555')
    fig.text(.04,.035,'Mostra guardada no aleatòria; la separació espacial no certifica llinatges independents.',fontsize=9,color='#555555')
    for ext in ('png','svg'):fig.savefig(folder/('fixed_cohort.'+ext),dpi=180,facecolor='white',metadata={'Date':None} if ext=='svg' else None)
    plt.close(fig)
    artifacts=[OUT/'readout_notes.json',*folder.iterdir()]
    manifest=dict(schema='b6bs-descriptive-report-v1',script_sha256=sha(Path(__file__)),inputs={str(p.relative_to(REPO)):sha(p) for p in files},artifacts={str(p.relative_to(OUT)):sha(p) for p in artifacts})
    manifest_name='report_manifest.json' if args.revision==1 else f'report_manifest_revision{args.revision}.json'
    with (OUT/manifest_name).open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2,sort_keys=True);f.write('\n')
    print(folder/'fixed_cohort.png')


if __name__=='__main__':main()
