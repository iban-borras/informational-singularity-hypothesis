"""B6cc report from completed immutable phases; no historical source decoding."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hsi_v2_b_inventory_sensitivity as r


def main():
    run=r.BASE/'B22_B23_B24_eight_inventories_20261103';out=r.BASE/'readout_20261103';out.mkdir(exist_ok=False);inputs={};phases={}
    def read(p):inputs[p.relative_to(r.ROOT).as_posix()]=r.sha(p);return json.loads(p.read_text(encoding='utf-8'))
    for phase in r.PHASES:
        m=read(run/phase/'manifest.json');r.require(m['status']=='completed' and m['code']==r.code(),'Completed frozen phase')
        for name,h in m['artifacts'].items():r.require(r.sha(run/phase/name)==h,'Frozen artifact '+name)
        phases[phase]=read(run/phase/'summary.json')
    summary=read(run/'analyze/panel_summary.json');analyses=read(run/'analyze/analyses.json');selection=read(run/'prepare/selection.json')
    anchor_usage={}
    for d,rows in selection['rows'].items():
        anchors={(x['ancestry']['anchor_depth'],tuple(x['ancestry']['target']),tuple(x['ancestry']['parent'])) for x in rows}
        anchor_usage[d]=dict(unique_groups=len(rows),unique_direct_copy_anchors=len(anchors),independence_claim=False)
    notes=dict(summary=summary,phase_summaries=phases,anchor_usage=anchor_usage,
        cost=dict(seconds=sum(s['elapsed_seconds'] for s in phases.values()),sampled_peak_rss_bytes=max(s['sampled_peak_rss_bytes'] for s in phases.values()),
            literal_P_calls=sum(phases['cert'+d]['literal_P_calls'] for d in r.study.DEPTHS),literal_context_bytes=sum(phases['cert'+d]['literal_context_bytes'] for d in r.study.DEPTHS),
            checked_source_queries=sum(phases['cert'+d]['checked_source_queries'] for d in r.study.DEPTHS)),external_review=False)
    (out/'readout_notes.json').write_text(json.dumps(notes,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13.2,6),gridspec_kw={'width_ratios':[1.2,1]});colors={'22':'#177e89','23':'#b66343','24':'#765da3'}
    for i,p in enumerate(summary['panels']):
        y=8-i
        if p['status']!='completed':ax.text(0,y,'Incompatible: no avaluat',ha='center');bx.text(0,y,'No avaluat',ha='center');continue
        for d,shift in [('22',.17),('23',0),('24',-.17)]:
            ax.scatter(p['residuals']['W'][d]['decimal'],y+shift,color=colors[d],s=50,label='B'+d if i==0 else None)
        a=analyses[str(p['panel'])]
        for before,shift,marker in [('22',.10,'o'),('23',-.10,'D')]:
            c=next(c for c in a['comparisons'] if c['before']==before and c['after']=='24');v=c['metrics']['W']['delta_residual_G']['decimal']
            bx.scatter(v,y+shift,color=colors[before],marker=marker,s=50,label='B24 − B'+before if i==0 else None)
    for axis in (ax,bx):
        axis.axvline(0,color='#555',linestyle='--',linewidth=1);axis.set_yticks(range(1,9),[str(i) for i in range(8,0,-1)]);axis.set_ylim(.5,8.5);axis.grid(axis='y',alpha=.16);axis.set_ylabel('Panell prefixat')
        handles,labels=axis.get_legend_handles_labels()
        if handles:axis.legend(loc='best',fontsize=9)
    ax.set_title('Residus respecte de la referència de cada panell');ax.set_xlabel('Residu de G_W')
    bx.set_title('Separació de B24 dins del mateix panell');bx.set_xlabel('Diferència de residus W')
    fig.suptitle('B6cc · Altres inventaris de contingut i context',fontsize=16,weight='bold')
    fig.text(.5,.025,'Huit panells deterministes; un representant per inventari i font. Referències pròpies de 64 assignacions. No són rèpliques independents.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(out/'inventory_sensitivity.png',dpi=160);plt.close(fig)
    (out/'report_manifest.json').write_text(json.dumps(dict(status='completed',script_sha256=r.sha(Path(__file__)),inputs=inputs,
        artifacts={p.name:r.sha(p) for p in out.iterdir() if p.is_file()}),sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print('Coverage:',{k:summary[k] for k in ('planned','evaluable','incompatible','original_sign_pattern_count','B24_strictly_above_both_count')})
    for p in summary['panels']:
        print('Panel',p['panel'],p['status'],{d:v['decimal'] for d,v in p.get('residuals',{}).get('W',{}).items()})
    print('Cost:',notes['cost']);print('Report:',out)


if __name__=='__main__':main()
