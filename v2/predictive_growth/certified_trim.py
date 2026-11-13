"""B6aq: adjust only certified retained duplicate images, fixed inputs/schedules."""
from collections import Counter
import hashlib
from . import first_divergence as trace

FIELDS=trace.FIELDS
require=trace.require
CONTROLS=('d01','d02','d05','d09')


def seam(e,root,a,p,b):
    left=e.summary(e.sub(root,a,p));right=e.summary(e.sub(root,p,b))
    fields=dict(left_last=left.last,right_first=right.first,left_tail=left.tail,right_head=right.head)
    return fields|dict(crosses=left.last=='(' and right.first==')' and left.tail+right.head>0)


def contrast(e,root,saved,guard=lambda:None,notify=lambda *a:None):
    schedule=saved['dispatch'];o=schedule['geometry'][2]
    require(0<o<=10000 and e.counts(root)==saved['input'] and schedule['input_chars']==e.summary(root).chars,'Fixed input domain')
    require(len(saved['chunks'])==len(schedule['inner']),'Saved chunk coverage')
    old_parts=[];new_parts=[];rows=[];prev=None;reasons=Counter();eligible=0;trimmed=0
    for i,((a,b,nonfirst),old) in enumerate(zip(schedule['inner'],saved['chunks'])):
        guard();require(old['id']==i and old['input_chars']+[old['nonfirst']]==[a,b,nonfirst],'Fixed chunk schedule')
        source=e.sub(root,a,b);pruned=e.prune(source);size=e.summary(pruned).chars
        old_drop=o if nonfirst and size>o else 0;new_drop=old_drop
        require(e.counts(source)==old['input'] and e.counts(pruned)==old['pruned'] and old_drop==old['removed']['chars'],'Historical chunk replay')
        require(e.counts(e.sub(pruned,0,old_drop))==old['removed'],'Historical removed replay')
        proof=None;failures=[];ok=False
        if nonfirst:
            require(prev is not None,'Missing predecessor');u,p,previous,previous_drop=prev
            require(u<=a<p<b and p-a==o,'Adjacent overlap domain')
            left=seam(e,root,u,a,p);right=seam(e,root,a,p,b)
            v=e.prune(e.sub(root,a,p));ell=e.summary(v).chars;before=e.summary(previous).chars
            require(ell<=o,'Reduction contraction')
            conditions=dict(left_factorizes=not left['crosses'],right_factorizes=not right['crosses'],
                historical_trim=old_drop==o,left_image_retained=before-ell>=previous_drop)
            failures=[k for k,passed in conditions.items() if not passed];ok=all(conditions.values())
            proof=dict(overlap=[a,p],image_chars=ell,left_pruned_chars=before,left_old_drop=previous_drop,
                left_seam=left,right_seam=right,conditions=conditions,image_sha256=None)
            if ok:
                word=e.text(v,o)
                require(word==e.text(e.sub(previous,before-ell,before),o)==e.text(e.sub(pruned,0,ell),o),'Exact retained image equality')
                proof['image_sha256']=hashlib.sha256(word.encode()).hexdigest().upper();new_drop=ell;eligible+=1
            reasons.update(failures)
        if old_drop:trimmed+=1
        restored=e.counts(e.sub(pruned,new_drop,old_drop));old_node=e.sub(pruned,old_drop,size);new_node=e.sub(pruned,new_drop,size)
        require(e.counts(old_node)==old['retained'],'Historical retained replay')
        require(all(e.counts(new_node)[k]==old['retained'][k]+restored[k] for k in FIELDS),'Per-chunk restoration')
        old_parts.append(old_node);new_parts.append(new_node)
        rows.append(dict(id=i,input_chars=[a,b],nonfirst=nonfirst,old_drop=old_drop,new_drop=new_drop,eligible=ok,
            failures=failures,proof=proof,restored=restored,adjusted_retained=e.counts(new_node)))
        prev=(a,b,pruned,old_drop)
        if (i+1)%64==0 or i+1==len(schedule['inner']):notify(i+1,len(schedule['inner']))
    old_output=e.counts(e.store.join(old_parts));new_output=e.counts(e.store.join(new_parts))
    require(old_output==saved['output'],'Historical complete output')
    total={k:sum(row['restored'][k] for row in rows) for k in FIELDS}
    require(all(new_output[k]==old_output[k]+total[k] for k in FIELDS),'Complete restoration')
    return dict(input=e.counts(root),dispatch=schedule,historical_output=old_output,adjusted_output=new_output,restored=total,
        eligible_unions=eligible,historically_trimmed_unions=trimmed,complete_trim_coverage=eligible==trimmed,
        failure_counts=dict(reasons),rows=rows)


def factorial(reports):
    require(set(reports)=={'00','01','10','11'},'Complete factorial')
    require(reports['00']['input']==reports['01']['input']==reports['10']['input']==reports['11']['input'],'Equal input counts')
    require(reports['00']['dispatch']==reports['10']['dispatch'] and reports['01']['dispatch']==reports['11']['dispatch'],'Fixed factorial schedules')
    result={}
    links=dict(plan_on_reference=('00','01'),plan_on_control=('10','11'),input_on_reference_plan=('00','10'),input_on_control_plan=('01','11'),factual=('00','11'))
    for name,(a,b) in links.items():
        result[name]={part:{k:reports[b][part][k]-reports[a][part][k] for k in FIELDS} for part in ('historical_output','adjusted_output','restored')}
        for k in FIELDS:require(result[name]['adjusted_output'][k]==result[name]['historical_output'][k]+result[name]['restored'][k],'Effect restoration')
    interaction={part:{k:reports['11'][part][k]-reports['10'][part][k]-reports['01'][part][k]+reports['00'][part][k] for k in FIELDS} for part in ('historical_output','adjusted_output','restored')}
    return dict(effects=result,interaction=interaction,all_four_cells_fully_certified=all(r['complete_trim_coverage'] for r in reports.values()))


def score(rows):
    require(len(rows)==8 and {(r['control'],r['policy']) for r in rows}=={(c,p) for c in CONTROLS for p in ('original','shifted')},'Eight fixed factorials')
    events=[r for r in rows if r['label'] in ('d05_original','d09_original')];checks=[]
    for r in events:
        for p in ('plan_on_reference','plan_on_control'):
            e=r['effects'][p];old=e['historical_output']['bits'];new=e['adjusted_output']['bits']
            require(old>0,'Previously positive event effect')
            checks.append(dict(label=r['label'],path=p,historical_bits=old,adjusted_bits=new,passed=5*abs(new)<=abs(old)))
    return dict(event_attenuation_checks=checks,all_four_event_effects_attenuated_80pct=all(c['passed'] for c in checks),
        all_event_cells_fully_certified=all(r['all_four_cells_fully_certified'] for r in events),
        interpretation='Sufficiency of the certified trim intervention only; partial-coverage failure does not reject effects at uncertified unions')
