"""B6cl A: both directed three-cycles, retaining all twenty pair totals."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from itertools import combinations
from math import comb
import re
from . import assignment_control_feasibility as previous

support,require,Limit,STATUSES=previous.support,previous.require,previous.Limit,previous.STATUSES


def enumerate_cycles(cell,guard=lambda:None,notify=lambda a,b:None,trial_limit=250000,update_limit=80000000):
    rows,words,paths,R=cell['rows'],cell['words'],cell['paths'],cell['reach'];ids=cell['inventory_ids']
    signature={key:i for i,key in enumerate(cell['signatures'])};edges=[];incident=[set() for r in rows]
    def classify(a,z,wa,wz):
        k=signature.get((tuple(sorted((wa,wz))),tuple(sorted((paths[a],paths[z])))))
        return None if k is None else (k,int((cell['weights'][wa]-cell['weights'][wz])*(R[a]-R[z])>0))
    base=[[0,0] for _ in ids]
    for a,z in combinations(range(len(rows)),2):
        if R[a]==R[z] or not support.disjoint(rows[a],rows[z]):continue
        value=classify(a,z,words[a],words[z]);index=len(edges);edges.append((a,z,value));incident[a].add(index);incident[z].add(index)
        if value is not None:base[value[0]][value[1]]+=1
    require(base==cell['expected'],'Exact saved original pair bins')
    trials=[];counts=Counter();by_distinct={str(i):Counter() for i in (1,2,3)};updates=0;total=2*comb(len(cell['donors']),3)
    require(total<=trial_limit,'Three-cycle ceiling')
    for u,v,w in combinations(cell['donors'],3):
        distinct=len({words[u],words[v],words[w]});touch=incident[u]|incident[v]|incident[w]
        for direction in (1,-1):
            record=dict(donors=[rows[i]['id'] for i in (u,v,w)],direction=direction,distinct_contents=distinct)
            if distinct==1:record['status']='same-content'
            elif rows[u]['source']['stop']>rows[v]['source']['start'] or rows[v]['source']['stop']>rows[w]['source']['start']:record['status']='overlapping-targets'
            else:
                changed=dict(zip((u,v,w),(words[w],words[u],words[v]) if direction==1 else (words[v],words[w],words[u])))
                after=[b[:] for b in base]
                for e in touch:
                    updates+=1
                    if updates>update_limit:raise Limit('Incident edge update ceiling')
                    a,z,old=edges[e];new=classify(a,z,changed.get(a,words[a]),changed.get(z,words[z]))
                    if old is not None:after[old[0]][old[1]]-=1
                    if new is not None:after[new[0]][new[1]]+=1
                changed_totals=[ids[i] for i,(a,b) in enumerate(zip(base,after)) if sum(a)!=sum(b)]
                if changed_totals:record.update(status='changes-inventory-pair-totals',changed_total_ids=changed_totals)
                elif after==base:record['status']='assignment-unchanged'
                else:
                    used=set()
                    for a,z,old in edges:
                        if classify(a,z,changed.get(a,words[a]),changed.get(z,words[z])) is not None:used.update((rows[a]['id'],rows[z]['id']))
                    missing=sorted(used-cell['certified'])
                    record.update(status='feasible-needs-certificates' if missing else 'feasible-certified-context',after_bins=after,
                        changed_inventory_ids=[ids[i] for i,(a,b) in enumerate(zip(base,after)) if a!=b],additional_uncertified_ids=missing)
            counts[record['status']]+=1;by_distinct[str(distinct)][record['status']]+=1;trials.append(record);guard();notify(len(trials),total)
    return dict(pool_groups=len(rows),donor_groups=len(cell['donors']),expected_trials=total,trials=trials,
        counts={k:counts[k] for k in STATUSES},counts_by_distinct_contents={d:{k:c[k] for k in STATUSES} for d,c in by_distinct.items()},original_bins=base,incident_edge_updates=updates,
        first_certified=next((i for i,r in enumerate(trials) if r['status']=='feasible-certified-context'),None),
        first_pending=next((i for i,r in enumerate(trials) if r['status']=='feasible-needs-certificates'),None))


def verify(cell,result,guard=lambda:None,notify=lambda a,b:None,type_limit=80000000):
    """Full type/interval recount; no incident-edge update algorithm reused."""
    rows=cell['rows'];ids=cell['inventory_ids'];m=len(ids);weights={}
    for r in rows:
        parsed=re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)',r['word']);require(parsed is not None,'Literal common tree')
        a,b,c=parsed.groups();require('0' in b,'Child zero preserved under whole-content exchange')
        W=len(a)+len(c)+1;require(W==r['features']['W'] and a.count('1')+c.count('1')==r['features']['Z'],'Independent local weight/value binding');weights[r['word']]=W
    work=0
    def recount(assignment):
        nonlocal work
        groups=defaultdict(list)
        for i,r in enumerate(rows):
            p=r['context']['stop_parent'];groups[(assignment[i],cell['paths'][i])].append((p['start'],p['stop'],r['id']))
        bins=[];used=set()
        for words,paths in cell['signatures']:
            n=[0,0]
            for x,y in ((paths[0],paths[1]),(paths[1],paths[0])):
                left,right=groups[(words[0],x)],groups[(words[1],y)];work+=len(left)+len(right)+1
                if work>type_limit:raise Limit('Type/interval checker work ceiling')
                if not left or not right:continue
                starts=sorted(a for a,z,i in right);ends=sorted(z for a,z,i in right)
                count=sum(bisect_right(ends,a)+len(starts)-bisect_left(starts,z) for a,z,i in left)
                R0,R1=len(x)-1,len(y)-1;require(weights[words[0]]!=weights[words[1]] and R0!=R1,'Informative fixed inventory')
                n[int((weights[words[0]]<weights[words[1]])==(R0<R1))]+=count
                for a,z,i in left:
                    if ends[0]<=a or starts[-1]>=z:used.add(i)
                min_end=min(z for a,z,i in left);max_start=max(a for a,z,i in left)
                for a,z,i in right:
                    if min_end<=a or max_start>=z:used.add(i)
            bins.append(n)
        return bins,used
    words=cell['words'];base,_=recount(words);require(base==cell['expected']==result['original_bins'],'Original type-join bins')
    require(result['pool_groups']==len(rows) and result['donor_groups']==len(cell['donors']),'Exact physical domains')
    n=len(cell['donors']);total=n*(n-1)*(n-2)//3;require(len(result['trials'])==result['expected_trials']==total,'Every triple and both directions once')
    counts=Counter();by_distinct={str(i):Counter() for i in (1,2,3)};first={};checked_bins=0;t=0
    for triple in combinations(cell['donors'],3):
        for direction in (1,-1):
            record=result['trials'][t];contents=[words[i] for i in triple];distinct=len(Counter(contents))
            expected=dict(donors=[rows[i]['id'] for i in triple],direction=direction,distinct_contents=distinct)
            if contents.count(contents[0])==3:expected['status']='same-content'
            elif any(max(rows[a]['source']['start'],rows[b]['source']['start'])<min(rows[a]['source']['stop'],rows[b]['source']['stop']) for a,b in combinations(triple,2)):expected['status']='overlapping-targets'
            else:
                assignment=words[:]
                for j,source in enumerate(triple):assignment[triple[(j+direction)%3]]=words[source]
                require(Counter(assignment)==Counter(words),'Exact content multiplicities')
                after,used=recount(assignment);checked_bins+=2*m
                changes=[ids[i] for i in range(m) if sum(base[i])!=sum(after[i])]
                if changes:expected.update(status='changes-inventory-pair-totals',changed_total_ids=changes)
                elif all(a==b for a,b in zip(base,after)):expected['status']='assignment-unchanged'
                else:
                    missing=sorted(used-cell['certified']);expected.update(status='feasible-needs-certificates' if missing else 'feasible-certified-context',after_bins=after,
                        changed_inventory_ids=[ids[i] for i in range(m) if base[i]!=after[i]],additional_uncertified_ids=missing)
            require(record==expected,'Independent complete three-cycle result');counts[expected['status']]+=1;by_distinct[str(distinct)][expected['status']]+=1;first.setdefault(expected['status'],t)
            t+=1;guard();notify(t,total)
    require(result['counts']=={k:counts[k] for k in STATUSES},'All outcome categories including zeros')
    require(result['counts_by_distinct_contents']=={d:{k:c[k] for k in STATUSES} for d,c in by_distinct.items()},'Multiplicity classes and outcome cross-tab')
    require(result['first_certified']==first.get('feasible-certified-context') and result['first_pending']==first.get('feasible-needs-certificates'),'Coordinate/direction-first witnesses')
    return dict(verdict='verified-cell-three-cycle-feasibility',trials_checked=t,bins_checked=checked_bins,type_work=work,
        counts=dict(result['counts']),counts_by_distinct_contents=result['counts_by_distinct_contents'],producer_reused=False)
