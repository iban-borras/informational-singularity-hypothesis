"""B6an input-only selection, compact response features and frozen ridge models."""
import hashlib
from itertools import combinations
import math
import re

from . import inventory_cut_context as cuts
from . import first_divergence as trace
from .historical_bridge_certificate import require,model_text


WIDTH=1<<20
MODELS=('Z','C','G','E','J','P8','P32','Ps32')


def digest(raw):return hashlib.sha256(raw).hexdigest().upper()


def select(size,descriptors,old_windows,width=WIDTH,count=16):
    forbidden=[(w['start'],w['stop']) for w in old_windows]
    forbidden += [(max(0,p-513),min(size,p+511)) for d in descriptors.values() for p in cuts.points(d['schedule'])]
    windows=[]
    for i in range(count):
        lo,hi=i*size//count,(i+1)*size//count;mid=(lo+hi)//2
        for split,a,b in [('calibration',lo,mid),('evaluation',mid,hi)]:
            spans=cuts.allowed_starts(a,b,width,forbidden);n=sum(y-x+1 for x,y in spans)
            require(n>0,'No admissible cohort window')
            rank=int.from_bytes(hashlib.sha256(f'B6an-v1:{split}:{i}:{size}'.encode()).digest(),'big')%n
            for x,y in spans:
                if rank<=y-x:start=x+rank;break
                rank-=y-x+1
            windows.append(dict(start=start,stop=start+width,split=split,stratum=i))
    windows.sort(key=lambda w:w['start'])
    require(all(a['stop']<=b['start'] for a,b in zip(windows,windows[1:])),'Overlapping cohorts')
    return [dict(w,id=i) for i,w in enumerate(windows)]


def admit(g,geometries,descriptors,old_windows,guard=lambda:None,notify=lambda *a:None,width=WIDTH,count=16,needed=8,max_trials=64):
    original=trace.core.summary(g);windows=select(original['chars'],descriptors,old_windows,width,count)
    for w in windows:
        guard();node=g.sub(g.root,w['start'],w['stop']);s=g.summaries[node]
        text=model_text(g,node,ceiling=width)
        w.update(delta=s.delta,mask_sha256=digest(cuts.mask(text).encode()),word_sha256=digest(text.encode()))
    accepted=[];attempts=[]
    for split in ('calibration','evaluation'):
        ids=[w['id'] for w in windows if w['split']==split];found=trials=0
        for a,b in combinations(ids,2):
            if windows[a]['delta']!=windows[b]['delta'] or windows[a]['mask_sha256']==windows[b]['mask_sha256']:continue
            if trials==max_trials or found==needed:break
            trials+=1;notify(split,trials)
            assignment=list(range(len(windows)));assignment[a],assignment[b]=b,a
            root,ledger=trace.core.permute(g,windows,assignment);s=g.summaries[root]
            trial=dict(split=split,pair=[a,b],trial=trials,accepted=False)
            if s.low<0:trial['reason']='negative-prefix';attempts.append(trial);continue
            frame,_=cuts.embedding(g,root,0)
            same={p:cuts.descriptor(g,frame,geo,512,guard)==descriptors[p] for p,geo in geometries.items()}
            trial['same_initial_D1']=same;trial['accepted']=all(same.values());attempts.append(trial)
            if not trial['accepted']:continue
            label=('c' if split=='calibration' else 'e')+f'{found:02d}';found+=1
            accepted.append(dict(label=label,split=split,pair=[a,b],assignment=assignment,ledger=ledger,root=root,
                summary={k:getattr(s,k) for k in original},marks=[dict(label=f'slot-{i}-{side}',point=windows[i][side]+1) for i in (a,b) for side in ('start','stop')]))
    return dict(status='admitted' if len(accepted)==2*needed else 'bounded-feasibility-stop',windows=windows,
        attempts=attempts,accepted=accepted,needed_per_split=needed)


def join_summary(e,root,marks,half=512):
    size=e.summary(root).chars;supports={};records=[];unresolved=0
    for mark in marks:
        p=mark['point'];a,b=max(0,p-half),min(size,p+half);text=cuts.mask(e.text(e.sub(root,a,b),2*half));q=p-a
        left=max(text.rfind('(',0,q),text.rfind(')',0,q))
        right=min((j for j in (text.find('(',q),text.find(')',q)) if j>=0),default=-1)
        unknown=left<0 or right<0;support=None
        if not unknown and text[left]=='(' and text[right]==')' and right-left>1:
            require(set(text[left+1:right])=={'*'},'Leaf mask support')
            support=(a+left,a+right+1);supports[support]=right-left-2
        unresolved+=unknown;records.append(dict(label=mark['label'],point=p,start=a,stop=b,mask=text,unresolved=unknown,support=support))
    return dict(leaf_savings=sum(supports.values()),unresolved=unresolved,records=records,
        unique_supports=[dict(chars=list(k),savings=v) for k,v in sorted(supports.items())])


def edge_summary(d):
    contexts=d['contexts']
    return [len(d['schedule']['inner']),sum(r['depth'] for r in contexts)/len(contexts),
        sum(len(m[0])-3 for r in contexts for m in re.finditer(r'\(\*+\)',r['mask']))/WIDTH]


def bins(report,base,k):
    require(report['dispatch']==base['dispatch'],'Aligned first-pass chunk schedule')
    result=[[0,0] for _ in range(k)];size=report['input']['chars']
    for a,b in zip(report['chunks'],base['chunks']):
        start,stop=a['input_chars'];i=min(k-1,(start+stop)*k//(2*size))
        for j,key in enumerate(('chars','bits')):result[i][j]+=a['retained'][key]-b['retained'][key]
    return result


def moments(profile):
    n=len(profile);prefix=0;absolute=[]
    for chars,_ in profile:prefix+=chars;absolute.append(abs(prefix))
    return [sum((2*i+1)*row[j] for i,row in enumerate(profile))/(2*n*WIDTH) for j in (0,1)]+[
        sum(absolute)/(n*WIDTH),max(absolute,default=0)/WIDTH]


def vectors(first,descriptor,joins,base_first,base_descriptor,base_joins,policy,label):
    g=[int(policy=='shifted')]+[(first['output'][k]-base_first['output'][k])/WIDTH for k in ('chars','bits','ones')]
    e=g+[x-y for x,y in zip(edge_summary(descriptor),edge_summary(base_descriptor))]
    j=e+[(joins['leaf_savings']-base_joins['leaf_savings'])/WIDTH,joins['unresolved']-base_joins['unresolved']]
    profiles={str(k):bins(first,base_first,k) for k in (8,32)}
    order=sorted(range(32),key=lambda i:hashlib.sha256(f'B6an-shuffle:{label}:{i}'.encode()).digest())
    shuffled=[profiles['32'][i] for i in order]
    return dict(vectors=dict(G=g,E=e,J=j,P8=j+moments(profiles['8']),P32=j+moments(profiles['32']),Ps32=j+moments(shuffled)),
        profiles=profiles,shuffle_order=order)


def fit(rows):
    import numpy as np
    require(rows and all(r['split']=='calibration' for r in rows),'Calibration-only fitting')
    y=np.asarray([r['target'] for r in rows],dtype=float);models={}
    for name in MODELS[2:]:
        x=np.asarray([r['vectors'][name] for r in rows],dtype=float);mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale==0]=1
        z=(x-mean)/scale;coef=np.linalg.solve(z.T@z+np.eye(x.shape[1]),z.T@(y-y.mean()))
        require(np.isfinite(coef).all(),'Nonfinite ridge coefficients')
        models[name]=dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=coef.tolist(),intercept=float(y.mean()))
    return dict(schema='b6an-ridge-v1',numpy=np.__version__,lambda_value=1,training_labels=[r['label'] for r in rows],
        constants={p:sum(r['target'] for r in rows if r['policy']==p)/sum(r['policy']==p for r in rows) for p in ('original','shifted')},models=models)


def predict(models,feature_vectors,policy):
    require(set(feature_vectors)==set(MODELS[2:]),'Predictor input schema excludes futures')
    result=dict(Z=0.,C=models['constants'][policy])
    for name,m in models['models'].items():
        x=feature_vectors[name];require(len(x)==len(m['coefficients']),'Feature dimension')
        result[name]=m['intercept']+sum((v-u)/s*c for v,u,s,c in zip(x,m['mean'],m['scale'],m['coefficients']))
    require(all(math.isfinite(v) for v in result.values()),'Nonfinite prediction')
    return result


def score(rows):
    require(rows and all(r['split']=='evaluation' for r in rows),'Evaluation-only scoring')
    metrics={}
    for group in ('all','original','shifted'):
        selected=rows if group=='all' else [r for r in rows if r['policy']==group];require(selected,'Missing policy')
        metrics[group]={}
        for name in MODELS:
            errors=[r['predictions'][name]-r['target'] for r in selected]
            metrics[group][name]=dict(mae=sum(abs(x) for x in errors)/len(errors),rmse=math.sqrt(sum(x*x for x in errors)/len(errors)),
                maximum=max(abs(x) for x in errors),bias=sum(errors)/len(errors),
                sign_errors=sum((r['predictions'][name]>0)-(r['predictions'][name]<0)!=(r['target']>0)-(r['target']<0) for r in selected if r['target']!=0))
    def gate(comparators):
        return all(metrics['all'][m]['mae']>0 and metrics['all']['P32']['mae']<=.8*metrics['all'][m]['mae'] for m in comparators) and all(
            metrics[p]['P32']['mae']<=metrics[p][m]['mae'] for p in ('original','shifted') for m in comparators)
    return dict(metrics=metrics,combined_profile_usefulness=gate(('Z','C','G','E')),spatial_profile_contribution=gate(('J','Ps32')),
        evaluation_rows=len(rows),target_absolute_mean=sum(abs(r['target']) for r in rows)/len(rows))
