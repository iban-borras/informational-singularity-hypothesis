"""Verify the completed B6ak diagnostic and render its descriptive readout."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import hsi_v2_b_terminal_excess_patch1 as run
from v2.predictive_growth.equal_pass import fraction, sign


def reconcile(folder,digest):
    run.core.require(run.sha(folder/'manifest.json')==digest,'Manifest identity')
    m=run.read(folder/'manifest.json');run.core.require(m['status']=='completed','Incomplete diagnostic')
    for name,d in m['artifacts'].items():run.core.require(run.sha(folder/name)==d,'Artifact identity')
    for name,d in m['code'].items():run.core.require(run.sha(run.ROOT/name)==d,'Code identity')
    for name,d in m['inputs'].items():run.core.require(run.sha(Path(name))==d,'Input identity')
    cells,old,_=run.load_cells(); report=run.read(folder/'decomposition.json')
    checked=run.core.verify(report,cells,old)
    run.core.require(checked==run.read(folder/'verification.json')['scalar_fractions_checked'],'Verification total')
    prefixes=[r for r in report['rows'] if r['k']!='stopped']
    def value(row,part,name):return fraction(row['parts'][part]['contrasts'][name])
    comparisons={}
    for name in ('inherited_O','inherited_S'):
        comparisons[name]=dict(prefix_rows=len(prefixes),
            terminal_larger_than_excess=sum(abs(value(r,'terminal_reference',name))>abs(value(r,'excess',name)) for r in prefixes),
            excess_nonzero=sum(value(r,'excess',name)!=0 for r in prefixes),
            opposing_components=sum(value(r,'terminal_reference',name)*value(r,'excess',name)<0 for r in prefixes))
    flip_ranges={}
    for subject in ('A_rotate','A_reverse','B_rotate','B_reverse'):
        rows=[r for r in prefixes if r['subject']==subject]
        flip_ranges[subject]={}
        for part in run.core.PARTS:
            flip_ranges[subject][part]={a+'_'+b:[r['k'] for r in rows if
                fraction(r['parts'][part]['effects'][a])*fraction(r['parts'][part]['effects'][b])<0]
                for a,b in (('OO','SO'),('OS','SS'))}
    same_sign=sum(sign(fraction(r['parts']['total']['effects'][key]))==
                  sign(fraction(r['parts']['terminal_reference']['effects'][key])) for r in prefixes for key in run.core.KEYS)
    summary=dict(status='verified-descriptive',checked_fractions=checked,new_H_trajectories=0,
        comparisons=comparisons,conditional_sign_flip_prefixes=flip_ranges,
        prefix_effects_with_same_sign_as_terminal_reference=same_sign,prefix_effect_count=len(prefixes)*4,
        negative_excess_cells=sum(bool(c['negative_excess_passes']) for c in report['cells']),
        nonmonotone_cells=sum(bool(c['nonmonotone_bit_steps']) for c in report['cells']),
        displayed_rows=[r for r in report['rows'] if r['k'] in (26,'stopped')])
    return report,summary


def figure(report,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors=['#2474a4','#cf6a27','#5c8b36','#8b5ca0']
    subjects=['A_rotate','A_reverse','B_rotate','B_reverse']
    fig,axes=plt.subplots(1,2,figsize=(13.6,5.5))
    for subject,color in zip(subjects,colors):
        rows=[r for r in report['rows'] if r['subject']==subject and r['k']!='stopped']
        xs=[r['k'] for r in rows]
        for part,style in [('total','-'),('terminal_reference','--')]:
            ys=[float(fraction(r['parts'][part]['contrasts']['inherited_O']))*1e6 for r in rows]
            axes[0].plot(xs,ys,color=color,linestyle=style,lw=2)
        for name,style in [('inherited_O','-'),('inherited_S','--')]:
            ys=[float(fraction(r['parts']['excess']['contrasts'][name]))*1e6 for r in rows]
            axes[1].plot(xs,ys,color=color,linestyle=style,lw=2)
    axes[0].set_title('Efecte heretat: total i referència terminal',fontsize=12)
    axes[1].set_title('Excés transitori que queda',fontsize=12)
    axes[0].legend(handles=[Line2D([0],[0],color='#333',label='Total, política actual O'),
                           Line2D([0],[0],color='#333',ls='--',label='Referència terminal, actual O')],fontsize=9,loc='lower left')
    axes[1].legend(handles=[Line2D([0],[0],color='#333',label='Política actual O'),
                           Line2D([0],[0],color='#333',ls='--',label='Política actual S')],fontsize=9,loc='lower right')
    for ax in axes:
        ax.axhline(0,color='#777',lw=.7);ax.grid(alpha=.18)
        ax.set_xlim(1,26);ax.set_xlabel('Passades internes k');ax.set_ylabel('Diferència de ràtios × 10⁶')
    fig.suptitle('B6ak · La massa terminal domina; el contrast transitori no desapareix',fontsize=15,y=.98)
    fig.legend(handles=[Line2D([0],[0],color=c,lw=3,label=s.replace('_',' · ')) for s,c in zip(subjects,colors)],
               loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False)
    fig.text(.5,.025,'Escales verticals diferents. Comptabilitat retrospectiva amb valors terminals; no és una predicció ni una genealogia de bits.',
             ha='center',fontsize=9,color='#444')
    fig.subplots_adjust(left=.07,right=.98,bottom=.23,top=.84,wspace=.25)
    for suffix in ('png','svg'):fig.savefig(destination/f'terminal_and_excess.{suffix}',dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();run.core.require(not a.output_dir.exists(),'Preserve readout')
    report,summary=reconcile(a.run_dir,a.manifest_sha256.upper())
    a.output_dir.mkdir(parents=True)
    with (a.output_dir/'descriptive_checks.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2);f.write('\n')
    figure(report,a.output_dir)
    print('Readout verified:',summary['checked_fractions'],'fractions;',summary['comparisons'])
    print('Same sign as terminal reference:',summary['prefix_effects_with_same_sign_as_terminal_reference'],'/',summary['prefix_effect_count'])
    print('Output:',a.output_dir)


if __name__=='__main__':main()
