"""B6bb: deterministic saved-data figure, no source evolution."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import hsi_v2_b_profile_policy_robustness as p


def main():
    run=p.BASE/'F3_three_profiles_20261101';out=p.BASE/'readout_20261101/figure'
    out.mkdir(exist_ok=False)
    comparison=json.loads((run/'comparison.json').read_text())
    verified=json.loads((p.BASE/'readout_20261101/verification.json').read_text())
    assert verified['status']=='verified-saved-arithmetic'
    profiles={n:json.loads((run/(n+'_Graph_profile.json')).read_text()) for n in ('factual','keep_mixed','remove_mixed')}
    assert comparison['contrasts']['keep_mixed_minus_remove_mixed']['same_group_count_profile']
    delta=comparison['contrasts']['keep_mixed_minus_factual'];s=comparison['summaries']
    ranks=[r['rank'] for r in delta['per_rank']];values=[r['L'] for r in delta['per_rank']]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1.65,1]})
    axes[0].bar(ranks,values,color=['#237a8a' if v>=0 else '#bc4d3e' for v in values],width=.8)
    axes[0].axhline(0,color='#333333',lw=.7);axes[0].set(xlabel='Rang de reducció P',ylabel='Δ grups L respecte del factual',
        title='Canvis en tots els rangs')
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True));axes[0].grid(axis='y',alpha=.2)
    tail=list(range(28,33));original={r['rank']:r['L'] for r in profiles['factual']['ranks']}
    treated={r['rank']:r['L'] for r in profiles['keep_mixed']['ranks']}
    x=list(range(len(tail)));width=.36
    a=axes[1].bar([i-width/2 for i in x],[original.get(r,0) for r in tail],width,label='Factual',color='#384b69')
    b=axes[1].bar([i+width/2 for i in x],[treated.get(r,0) for r in tail],width,label='Ambdues variants',color='#d1842b')
    axes[1].bar_label(a,padding=3);axes[1].bar_label(b,padding=3)
    axes[1].set_xticks(x,[str(r) for r in tail]);axes[1].set(xlabel='Rang de reducció P',ylabel='Grups L',
        title='Cua alta: màxim 32 → 30',ylim=(0,4.8));axes[1].yaxis.set_major_locator(MaxNLocator(integer=True));axes[1].legend()
    q=delta['normalized_L_TV'];tv=q['numerator']/q['denominator']
    fig.suptitle('B6bb · Més grups totals, menys profunditat màxima',fontsize=15)
    fig.text(.5,.085,f'Δ L total = +{delta["total_delta"]["L"]} · TV de L normalitzat = {tv:.6g} · Mateixos recomptes L en les dues variants',ha='center',fontsize=10)
    fig.text(.5,.035,'Tres paraules F₃ guardades. Perfils globals P complets; no s’ha reconstruït tot B24 ni localitzat altres llinatges.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.93))
    for ext in ('png','svg'):fig.savefig(out/('profile_policy_robustness.'+ext),dpi=160)
    plt.close(fig)
    inputs=[run/'comparison.json',p.BASE/'readout_20261101/verification.json',*[run/(n+'_Graph_profile.json') for n in profiles]]
    manifest=dict(status='completed',script_sha256=p.sha(Path(__file__)),source_evolution=False,
        inputs={f.relative_to(p.ROOT).as_posix():p.sha(f) for f in inputs},
        artifacts={f.name:p.sha(f) for f in out.iterdir() if f.is_file()})
    with (out/'manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(out/'profile_policy_robustness.png')


if __name__=='__main__':main()
