"""B6ao v0.2: certify the twelve already disclosed distance-family pairs."""
from . import block_profile_prediction as prior
from .fixed_predictor_robustness import mae

require,trace,cuts=prior.require,prior.trace,prior.cuts
FAMILIES=('near','far')


def admit(g,geometries,descriptors,saved,proposal,guard=lambda:None,notify=lambda *a:None,half=512):
    source=trace.core.summary(g);require(source==saved['source_summary'],'Original source summary')
    ws=saved['windows'];pairs=proposal['diagnostic_pairs']
    require(len(ws)==64 and all(w['id']==i for i,w in enumerate(ws)),'Fixed source inventory')
    require(len(pairs)==12 and all(sum(r['family']==f for r in pairs)==6 for f in FAMILIES),'Fixed family quotas')
    ids=[i for r in pairs for i in r['pair']];require(len(ids)==24 and len(set(ids))==24,'No reused source window')
    checks=[]
    for n,i in enumerate(sorted(ids),1):
        guard();w=ws[i];node=g.sub(g.root,w['start'],w['stop']);text=prior.model_text(g,node,ceiling=w['stop']-w['start'])
        actual=dict(id=i,delta=g.summaries[node].delta,word_sha256=prior.digest(text.encode()),mask_sha256=prior.digest(cuts.mask(text).encode()))
        require(all(actual[k]==w[k] for k in actual),'Fixed source window binding');checks.append(actual)
        if n%4==0:notify('Bound source windows / 24',n)
    accepted=[];attempts=[]
    for n,item in enumerate(pairs):
        a,b=item['pair'];u,v=ws[a],ws[b];distance=abs(u['start']-v['start'])
        family='near' if 8*distance<=source['chars'] else 'far' if 3*distance>=source['chars'] else None
        require(family==item['family'] and u['delta']==v['delta']==item['delta'] and u['mask_sha256']!=v['mask_sha256'],'Fixed pair eligibility')
        assignment=list(range(len(ws)));assignment[a],assignment[b]=b,a;guard();notify('Fixed pair admission / 12',n+1)
        root,ledger=trace.core.permute(g,ws,assignment);s=g.summaries[root]
        trial=dict(pair=item['pair'],family=family,accepted=False)
        if s.low<0:trial['reason']='negative-prefix';attempts.append(trial);continue
        frame,_=cuts.embedding(g,root,0)
        same={p:cuts.descriptor(g,frame,geo,half,guard)==descriptors[p] for p,geo in geometries.items()}
        trial.update(same_initial_D1=same,accepted=all(same.values()));attempts.append(trial)
        if not trial['accepted']:continue
        accepted.append(dict(label=f'd{n:02d}',split='evaluation',family=family,pair=item['pair'],delta=u['delta'],root=root,
            assignment=assignment,ledger=ledger,summary={k:getattr(s,k) for k in source},
            marks=[dict(label=f'slot-{i}-{side}',point=ws[i][side]+1) for i in (a,b) for side in ('start','stop')]))
    return dict(status='admitted' if len(accepted)==12 else 'bounded-feasibility-stop',windows=ws,source_summary=source,
        fixed_pairs=pairs,window_checks=checks,accepted=accepted,attempts=attempts,needed_per_family=6)


def score(rows,families,needed=6):
    require(len(families)==2*needed and all(sum(v==f for v in families.values())==needed for f in FAMILIES),'Family quota')
    require(len(rows)==2*len(families) and {r['control'] for r in rows}==set(families),'Response coverage')
    for control in families:
        require(sorted(r['policy'] for r in rows if r['control']==control)==['original','shifted'],'Paired policy coverage')
    metrics=prior.score(rows)['metrics'];names=prior.MODELS
    family_mae={f:{m:mae([r for r in rows if families[r['control']]==f],m) for m in names} for f in FAMILIES}
    control_mae={c:{m:mae([r for r in rows if r['control']==c],m) for m in names} for c in families}
    deletion={c:{m:mae([r for r in rows if r['control']!=c],m) for m in names} for c in families}
    gates={}
    for model in ('E','P8'):
        won_families=[f for f in FAMILIES if family_mae[f][model]<family_mae[f]['C']]
        won_controls=[c for c in families if control_mae[c][model]<control_mae[c]['C']]
        conditions=dict(overall_20pct=all(metrics['all'][m]['mae']>0 and metrics['all'][model]['mae']<=.8*metrics['all'][m]['mae'] for m in ('Z','C','G')),
            no_policy_worsening=all(metrics[p][model]['mae']<=metrics[p][m]['mae'] for p in ('original','shifted') for m in ('Z','C','G')),
            distributed_families=len(won_families)==2,distributed_controls=len(won_controls)>=8,
            survives_every_deletion=all(v[model]<=v['C'] for v in deletion.values()))
        gates[model]=dict(passed=all(conditions.values()),conditions=conditions,won_families=won_families,won_controls=won_controls)
    return dict(metrics=metrics,family_mae=family_mae,control_mae=control_mae,leave_one_control_out_mae=deletion,gates=gates,
        incremental_P8_over_E=metrics['all']['E']['mae']>0 and metrics['all']['P8']['mae']<=.8*metrics['all']['E']['mae'] and all(
            metrics[p]['P8']['mae']<=metrics[p]['E']['mae'] for p in ('original','shifted')),evaluation_rows=len(rows),controls=len(families))
