"""Saved-only B6bg descriptive tables and exportable figure; no source payload reads."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_compressed_chains_readout as readout


def ratio(a,b):return dict(numerator=a,denominator=b,value=float(Fraction(a,b)))


def tv(a,b):
    x,y=sum(a.values()),sum(b.values())
    value=sum((abs(Fraction(a.get(k,0),x)-Fraction(b.get(k,0),y)) for k in a.keys()|b.keys()),Fraction())/2
    return ratio(value.numerator,value.denominator)


def main():
    root=readout.BASE/'readout_20261102';folder=root/'figure';folder.mkdir(exist_ok=False)
    a=readout.read(root/'analysis.json');verification=readout.read(root/'verification.json')
    assert a['status']=='completed' and verification['status']=='verified-saved-accounting'
    metrics={};lengths={}
    for d,c in a['censuses'].items():
        stops={r['kind']:r['chains'] for r in c['terminations']};boundary=stops['unmatched_open_boundary']+stops['top_level_boundary']
        metrics[d]=dict(T=c['T'],E=c['E'],C=c['C'],stops=stops,boundary_chains=boundary,
            higher_births=c['C']-c['ranks'][0]['births'],mean_groups=ratio(c['T'],c['C']),
            tied_fraction=ratio(stops['tied_maximum'],c['C']),boundary_fraction=ratio(boundary,c['C']),
            max_edges=max(r['edges'] for r in c['lengths']),max_rank=c['max_rank'],
            max_intrinsic_edges=max(r['top']-r['bottom'] for r in c['histogram'] if r['termination'] in readout.STOPS[:3]),
            cost=c['cost'],histogram_cells=len(c['histogram']))
        lengths[d]={r['edges']:r['chains'] for r in c['lengths']}
    comparisons={}
    for x,y in [('22','23'),('23','24'),('22','24')]:comparisons[x+'_'+y]=dict(length_TV=tv(lengths[x],lengths[y]))
    copy_metrics={}
    for key,c in a['copies'].items():
        low,high=key.split('_');stops=Counter()
        for r in c['intrinsic_chains']:stops[r['termination']]+=r['remainder']
        prior={(r['bottom'],r['top'],r['termination']):r['chains'] for r in a['censuses'][low]['histogram'] if r['termination'] in readout.STOPS[:3]}
        rest={(r['bottom'],r['top'],r['termination']):r['remainder'] for r in c['intrinsic_chains']}
        copy_metrics[key]=dict(chain_births=c['chain_births'],protected_remainder_totals={f:sum(r['remainder'][f] for r in c['rows']) for f in c['rows'][0]['remainder']},
            intrinsic_remainder_stops=dict(stops),predecessor_boundary_chains=sum(r['chains'] for r in c['predecessor_boundary_histogram']),
            intrinsic_remainder_vs_predecessor_joint_TV=tv(rest,prior),independent_information=False,boundary_lineage_traced=False)
    notes=dict(descriptive_only=True,posthoc_summaries_of_full_saved_domain=True,scaling_fit=False,metrics=metrics,comparisons=comparisons,copies=copy_metrics,
        analysis_sha256=readout.sha(root/'analysis.json'),verification_sha256=readout.sha(root/'verification.json'))
    target=root/'readout_notes.json';assert not target.exists();target.write_text(json.dumps(notes,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(left,right)=plt.subplots(1,2,figsize=(12.5,5.8),gridspec_kw={'width_ratios':[1.55,1]})
    colors=['#247BA0','#E49B34','#8F3985']
    for (d,counts),color,marker in zip(lengths.items(),colors,['o','s','^']):
        xs=sorted(counts);left.plot(xs,[counts[x]/metrics[d]['C'] for x in xs],marker=marker,markersize=3.5,linewidth=1.3,color=color,label='B'+d)
    left.set(yscale='log',xlabel='Longitud de la cadena (arestes)',ylabel='Fracció de totes les cadenes',title='Distribució global: forma molt pròxima')
    left.set_xticks(range(0,32,5));left.grid(alpha=.18);left.legend(frameon=False)
    for name,label,color,marker in [('tied_fraction','Aturada per empat','#8F3985','o'),('boundary_fraction','Límit de context','#247BA0','s')]:
        right.plot([22,23,24],[metrics[str(d)][name]['value']*1e6 for d in (22,23,24)],color=color,marker=marker,label=label)
    right.set(xticks=[22,23,24],xlabel='Iteració',ylabel='Cadenes per milió',title='Aturades rares: pes creixent');right.grid(alpha=.18);right.legend(frameon=False,loc='upper left')
    fig.suptitle('B6bg · Cens complet de les tres paraules comprimides',fontsize=16,y=.97)
    fig.text(.05,.045,'Recomptes exactes d’ocurrències. Les còpies heretades estan incloses en aquests dos panells.\nComparació descriptiva de tres estats relacionats; cap ajust de llei d’escala ni prova d’independència.',fontsize=10,color='#444444')
    fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.84,wspace=.32)
    for suffix in ('png','svg'):fig.savefig(folder/('compressed_chains.'+suffix),dpi=170)
    plt.close(fig)
    manifest=dict(source_script_sha256=readout.sha(Path(__file__)),analysis_sha256=readout.sha(root/'analysis.json'),readout_notes_sha256=readout.sha(target),
        artifacts={p.name:readout.sha(p) for p in folder.iterdir() if p.is_file()},scope='saved-only descriptive figure; no new census')
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(folder/'compressed_chains.png')


if __name__=='__main__':main()
