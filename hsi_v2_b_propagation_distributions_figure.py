"""B6bk saved-only descriptive figure; no source decoding or new census."""
import json
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import hsi_v2_b_propagation_distributions as r


def main():
    out = r.BASE / 'readout_20261102'
    a = json.loads((out / 'analysis.json').read_text(encoding='utf-8'))
    assert a['independent_saved_reach_formulas_verified']
    depths = ('22', '23', '24')
    checks = []
    for depth in depths:
        row = a['depths'][depth]
        n = row['full']['targets']
        mean = lambda s: Fraction(row[s]['mean_reach']['numerator'], row[s]['mean_reach']['denominator'])
        reconstructed = sum(Fraction(row[s]['targets'], n) * mean(s) for s in ('intrinsic', 'boundary'))
        assert reconstructed == mean('full')
        checks.append(dict(depth=int(depth),exact_mean_mixture_identity=True))
    for key, row in a['transitions'].items():
        before, after = key.split('_')
        for k in ('L', 'W', 'Z'):
            assert a['depths'][after]['weight_marginals']['totals'][k] == 2 * a['depths'][before]['weight_marginals']['totals'][k] + row['all_finite_weight_remainder']['totals'][k]
    notes = dict(analysis_sha256=r.sha(out / 'analysis.json'),mixture_checks=checks,
        full_weight_copy_mixture_identities=True,
        tail_display='All strictly positive saved survival points; terminal zeros remain in analysis.json; no fitted curve.',
        weight_domain='All finite groups, including rank 1; not a joint weight/reach distribution.',
        boundary_domain='Rank >= 2 targets whose maximal unique chain ends at a current context boundary.',
        no_joint_weight_reach=True,no_independence_claim=True)
    with (out / 'readout_notes.json').open('x',encoding='utf-8') as f:
        json.dump(notes,f,indent=2,ensure_ascii=False); f.write('\n')
    folder = out / 'figure'
    folder.mkdir(exist_ok=False)
    fig, axes = plt.subplots(1,3,figsize=(15,5.5))
    fig.subplots_adjust(left=.065,right=.975,bottom=.25,top=.75,wspace=.35)
    for depth, color, style in zip(depths,('#246b91','#b66c26','#31865b'),('o-','s--','^:')):
        tail = [v for v in a['depths'][depth]['full']['tails'] if v['groups']]
        axes[0].semilogy([v['at_least'] for v in tail],[v['fraction']['decimal'] for v in tail],style,
                        color=color,label='B'+depth,markersize=3,linewidth=1.4)
    axes[0].set(title='Abast estructural: cua completa',xlabel='k · ascendents únics consecutius',
                ylabel='Fracció amb R ≥ k',xticks=range(0,31,5),ylim=(1e-10,2))
    axes[0].legend(fontsize=9)
    axes[1].plot([22,23,24],[a['depths'][d]['boundary_target_fraction']['decimal']*1e6 for d in depths],
                 'o-',color='#246b91',label='Límit del context')
    axes[1].plot([22,23,24],[next(v['fraction']['decimal'] for v in a['depths'][d]['full']['by_stop'] if v['termination']=='tied_maximum')*1e6 for d in depths],
                 's--',color='#b66c26',label='Empat de màxims')
    axes[1].set(title='Canvia la composició de les aturades',xlabel='Iteració',ylabel='Objectius per milió (rang ≥ 2)',
                xticks=[22,23,24],ylim=(0,950))
    axes[1].legend(fontsize=9)
    axes[2].plot([22,23,24],[a['depths'][d]['weight_marginals']['mean_W']['decimal'] for d in depths],
                 'o-',color='#246b91',label='Font completa')
    axes[2].plot([23,24],[a['transitions'][k]['all_finite_weight_remainder']['mean_W']['decimal'] for k in ('22_23','23_24')],
                 's--',color='#b66c26',label='Resta després de 2 còpies')
    axes[2].set(title='Augmenta W per grup finit',xlabel='Iteració receptora',ylabel='Operands reduïts / grup',
                xticks=[22,23,24],ylim=(70,115))
    axes[2].legend(fontsize=9)
    for ax in axes:
        ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.suptitle('B6bk · Abast global estable, composició i pesos canviants',fontsize=17,y=.96)
    fig.text(.5,.865,'Censos guardats de B22, B23 i B24 · descripció exacta de tres estats relacionats',ha='center',fontsize=11)
    fig.text(.065,.105,'R compta dependències de màxim únic; no certifica la viabilitat d’un donant per a cada objectiu.\nW compta operands reduïts, no caràcters del subarbre. Els pesos inclouen el rang 1; la resta pot contindre més còpies.\nNo hi ha associació grup a grup entre W i R en aquests registres. Les línies uneixen valors observats, sense ajust d’escala.',fontsize=10)
    for ext in ('png','svg'):
        fig.savefig(folder / ('reach_weights.' + ext),dpi=160)
    plt.close(fig)
    with (folder / 'manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=r.sha(Path(__file__)),analysis_sha256=r.sha(out / 'analysis.json'),
            notes_sha256=r.sha(out / 'readout_notes.json'),artifacts={p.name:r.sha(p) for p in folder.iterdir() if p.is_file()},
            scope='Saved aggregate visualization; no historical intervention or joint weighted census'),f,indent=2); f.write('\n')
    print(folder / 'reach_weights.png')


if __name__ == '__main__':
    main()
