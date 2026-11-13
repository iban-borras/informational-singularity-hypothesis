"""B6by post-run coverage figure; empty/constant support is not a zero-effect result."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_common_inventory_comparison as runner


def main():
    root=runner.BASE/'B22_B23_B24_matched_20261102';out=runner.BASE/'readout_20261102'
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    inputs=[root/phase/'manifest.json' for phase in ('match','verify')]
    for p in inputs:
        m=read(p);runner.require(m['status']=='completed','Completed phase')
        for name,h in m['artifacts'].items():runner.require(runner.sha(p.parent/name)==h,'Bound phase artifact '+name)
    runner.require(read(root/'verify/verification.json')['status']=='verified','Separate verification')
    matches=[read(root/'match'/f'cohort{c}_match.json') for c in range(2)]
    analyses=[read(root/'match'/f'cohort{c}_analysis.json') for c in range(2)]
    out.mkdir(exist_ok=False)
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={'width_ratios':[1,1.65]},layout='constrained')
    for c,m in enumerate(matches):
        y=1-c;n=m['selected_size'];left.barh(y,32,height=.42,color='#e3e7e9');left.barh(y,n,height=.42,color='#d2904b')
        left.text(n+.5,y,f'{n} / 32',va='center',fontsize=12)
    left.set_yticks([0,1],['Cohort 2','Cohort 1']);left.set_xlim(0,35);left.set_ylim(-.5,1.5)
    left.set_xlabel('Grups comuns conservats per iteració');left.set_title('Cobertura després d’igualar els inventaris')
    left.spines[['top','right']].set_visible(False)
    keys=[tuple(b['key']) for b in matches[0]['blocks']]
    runner.require(all([tuple(b['key']) for b in m['blocks']]==keys for m in matches),'Same block display order')
    values=[[b['maximum_size'] for b in m['blocks']] for m in matches]
    right.imshow(values,cmap='YlOrBr',vmin=0,vmax=max(1,max(map(max,values))),aspect='auto')
    for c,vals in enumerate(values):
        for j,n in enumerate(vals):right.text(j,c,str(n),ha='center',va='center',fontsize=16,color='white' if n else '#59646a')
    names={'copy1':'còpia 1','copy2':'còpia 2','outside-two-direct-copies':'exterior'}
    right.set_xticks(range(len(keys)),[f'Quart {q+1}\n{names[p]}' for q,p in keys]);right.set_yticks([0,1],['Cohort 1','Cohort 2'])
    right.set_title('Màxim suport comú dins de cada bloc');right.tick_params(length=0)
    fig.suptitle('B22 · B23 · B24: les cohorts guardades no donen un contrast equiparat informatiu',fontsize=15)
    fig.supxlabel('Únic grup conservat: W = 67, Z = 27, R = 0 · Residu zero forçat · La pregunta sobre la composició continua oberta',fontsize=10)
    fig.savefig(out/'common_inventory_coverage.png',dpi=180);plt.close(fig)
    notes=dict(scope='Exhaustive feasibility on the saved cohorts under fixed quarter/provenance and separate literal/path inventories',
        groups_per_depth=[m['selected_size'] for m in matches],statuses=[a['status'] for a in analyses],
        blocks=[dict(cohort=c+1,rows=[dict(key=b['key'],input_sizes=b['input_sizes'],maximum_size=b['maximum_size'],common_signatures_by_size=b['common_signatures_by_size']) for b in m['blocks']]) for c,m in enumerate(matches)],
        previous_full_cohort_analyses=read(root/'match/reference_analyses.json'),
        all_maximal_options_informative=[m['any_maximal_signature_informative_W_QP'] for m in matches],
        stage_bytes={phase:sum(p.stat().st_size for p in (root/phase).iterdir() if p.is_file()) for phase in ('match','verify')},
        conclusion='No informative matched subset in these saved cohorts; not a composition explanation, source-wide absence, or zero-effect finding')
    with (out/'readout_notes.json').open('x',encoding='utf-8') as f:json.dump(notes,f,ensure_ascii=False,indent=2);f.write('\n')
    with (out/'report_manifest.json').open('x',encoding='utf-8') as f:
        json.dump(dict(script_sha256=runner.sha(Path(__file__)),inputs={p.relative_to(runner.ROOT).as_posix():runner.sha(p) for p in inputs},
            artifacts={name:runner.sha(out/name) for name in ('readout_notes.json','common_inventory_coverage.png')}),f,indent=2);f.write('\n')
    print(out/'common_inventory_coverage.png')


if __name__=='__main__':main()
