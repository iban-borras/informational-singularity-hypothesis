"""B6ao source-defined disjoint interventions and distributed-error gates."""
import hashlib
from itertools import combinations
import math

from . import block_profile_prediction as prior

require,trace,cuts=prior.require,prior.trace,prior.cuts
FAMILIES=('near_zero','near_nonzero','far_zero','far_nonzero')


def select(size,descriptors,old_windows,width=1<<20,count=64,half=512):
    forbidden=[(w['start'],w['stop']) for w in old_windows]
    forbidden += [(max(0,p-half-1),min(size,p+half-1)) for d in descriptors.values() for p in cuts.points(d['schedule'])]
    windows=[]
    for i in range(count):
        lo,hi=i*size//count,(i+1)*size//count
        spans=cuts.allowed_starts(lo,hi,width,forbidden);n=sum(b-a+1 for a,b in spans)
        if not n:return []
        rank=int.from_bytes(hashlib.sha256(f'B6ao-v1:{i}:{size}'.encode()).digest(),'big')%n
        for a,b in spans:
            if rank<=b-a:start=a+rank;break
            rank-=b-a+1
        windows.append(dict(id=i,stratum=i,start=start,stop=start+width))
    require(all(a['stop']<=b['start'] for a,b in zip(windows,windows[1:])),'Selected supports overlap')
    return windows


def family(a,b,size):
    if a['delta']!=b['delta'] or a['mask_sha256']==b['mask_sha256']:return None
    d=abs(a['start']-b['start'])
    distance='near' if 8*d<=size else 'far' if 3*d>=size else None
    return distance+('_nonzero' if a['delta'] else '_zero') if distance else None


def admit(g,geometries,descriptors,old_windows,guard=lambda:None,notify=lambda *a:None,width=1<<20,count=64,half=512,needed=3,max_trials=64):
    source=trace.core.summary(g);ws=select(source['chars'],descriptors,old_windows,width,count,half)
    if not ws:return dict(status='bounded-feasibility-stop',reason='empty-source-stratum',windows=[],accepted=[],attempts=[])
    for i,w in enumerate(ws):
        guard();node=g.sub(g.root,w['start'],w['stop']);text=prior.model_text(g,node,ceiling=width)
        w.update(delta=g.summaries[node].delta,mask_sha256=prior.digest(cuts.mask(text).encode()),word_sha256=prior.digest(text.encode()))
        notify('Source windows / '+str(count),i+1)
    candidates={f:[] for f in FAMILIES}
    for a,b in combinations(ws,2):
        f=family(a,b,source['chars'])
        if f:candidates[f].append((a['id'],b['id']))
    for f,pairs in candidates.items():pairs.sort(key=lambda p:(hashlib.sha256(f'B6ao-pair:{f}:{p[0]}:{p[1]}'.encode()).digest(),p))
    used=set();accepted=[];attempts=[];positions={f:0 for f in FAMILIES};trials={f:0 for f in FAMILIES}
    def result(status):return dict(status=status,windows=ws,accepted=accepted,attempts=attempts,source_summary=source,
        candidate_counts={f:len(p) for f,p in candidates.items()},trials=trials,needed_per_family=needed)
    for round_number in range(needed):
        for f in FAMILIES:
            admitted=False
            while positions[f]<len(candidates[f]) and trials[f]<max_trials:
                pair=candidates[f][positions[f]];positions[f]+=1
                if used.intersection(pair):continue
                trials[f]+=1;notify('Admission '+f+' trials / '+str(max_trials),trials[f]);guard()
                assignment=list(range(len(ws)));a,b=pair;assignment[a],assignment[b]=b,a
                root,ledger=trace.core.permute(g,ws,assignment);s=g.summaries[root]
                attempt=dict(family=f,round=round_number,pair=list(pair),trial=trials[f],accepted=False)
                if s.low<0:attempt['reason']='negative-prefix';attempts.append(attempt);continue
                frame,_=cuts.embedding(g,root,0)
                same={p:cuts.descriptor(g,frame,geo,half,guard)==descriptors[p] for p,geo in geometries.items()}
                attempt['same_initial_D1']=same;attempt['accepted']=all(same.values());attempts.append(attempt)
                if not attempt['accepted']:continue
                accepted.append(dict(label=f'a{len(accepted):02d}',split='evaluation',family=f,pair=list(pair),round=round_number,
                    root=root,assignment=assignment,ledger=ledger,summary={k:getattr(s,k) for k in source},
                    marks=[dict(label=f'slot-{i}-{side}',point=ws[i][side]+1) for i in pair for side in ('start','stop')]))
                used.update(pair);admitted=True;break
            if not admitted:return result('bounded-feasibility-stop')
    return result('admitted')


def mae(rows,name):return math.fsum(abs(r['predictions'][name]-r['target']) for r in rows)/len(rows)


def score(rows,families,needed=3):
    require(len(families)==4*needed and all(sum(v==f for v in families.values())==needed for f in FAMILIES),'Family quota')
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
            distributed_families=len(won_families)>=3,distributed_controls=len(won_controls)>=math.ceil(2*len(families)/3),
            survives_every_deletion=all(v[model]<=v['C'] for v in deletion.values()))
        gates[model]=dict(passed=all(conditions.values()),conditions=conditions,won_families=won_families,won_controls=won_controls)
    return dict(metrics=metrics,family_mae=family_mae,control_mae=control_mae,leave_one_control_out_mae=deletion,gates=gates,
        incremental_P8_over_E=metrics['all']['E']['mae']>0 and metrics['all']['P8']['mae']<=.8*metrics['all']['E']['mae'] and all(
            metrics[p]['P8']['mae']<=metrics[p]['E']['mae'] for p in ('original','shifted')),evaluation_rows=len(rows),controls=len(families))
