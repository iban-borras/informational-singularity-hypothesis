"""B6ck A: all donor transpositions with fixed twenty-inventory pair totals."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from itertools import combinations
import re
from . import common_support_bank as support

require,Limit=support.require,support.Limit
STATUSES=('same-content','overlapping-targets','changes-inventory-pair-totals','assignment-unchanged','feasible-needs-certificates','feasible-certified-context')


def bind(rows,donor_ids,certified,identities,expected):
    rows=sorted(rows,key=support.site_key);lookup={r['id']:i for i,r in enumerate(rows)}
    require(len(rows)==len(lookup)<=256,'Unique bounded physical pool')
    donors=sorted((lookup[i] for i in donor_ids));require(len(donors)==len(set(donors)),'Unique fixed donor slots')
    words=[r['word'] for r in rows];paths=[support.path(r) for r in rows];reach=[r['context']['reach'] for r in rows];weights={}
    for r,w,p,R in zip(rows,words,paths,reach):
        f=r['features'];a,z=r['source']['start'],r['source']['stop'];u,v=r['context']['stop_parent']['start'],r['context']['stop_parent']['stop']
        require(r['quarter']==1 and r['provenance']['region']=='copy1' and u<=a<z<=v and z-a==len(w),'Fixed source pool and containing parents')
        require(''.join(c for c in w if c in '()')=='(())' and set(w)<=set('01()') and tuple(f[k] for k in ('rank','bottom','children','child_ones','value'))==(2,1,1,0,0),'Frozen structural class')
        require(R==len(p)-1 and all(x[3] for x in p[:-1]) and not p[-1][3],'Complete fixed structural path')
        require(w not in weights or weights[w]==f['W'],'Content determines weight');weights[w]=f['W']
        if r['id'] in certified:require(r==certified[r['id']],'Exact previously certified row')
    require(all(rows[i]['id'] in certified for i in donors),'All donors previously certified')
    signatures=[(tuple(x['words']),tuple(tuple(map(tuple,p)) for p in x['paths'])) for x in identities]
    require(len(set(signatures))==len(signatures)==len(expected) and all(sum(b)>0 for b in expected),'Unique nonempty fixed inventories')
    return dict(rows=rows,words=words,paths=paths,reach=reach,weights=weights,donors=donors,certified=set(certified),
        signatures=signatures,inventory_ids=[x['id'] for x in identities],expected=expected)


def enumerate_swaps(cell,guard=lambda:None,notify=lambda a,b:None,trial_limit=12000,update_limit=4000000):
    rows,words,paths,R=cell['rows'],cell['words'],cell['paths'],cell['reach'];ids=cell['inventory_ids'];m=len(ids)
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
    trials=[];counts=Counter();updates=0;total=len(cell['donors'])*(len(cell['donors'])-1)//2
    require(total<=trial_limit,'Transposition ceiling')
    for u,v in combinations(cell['donors'],2):
        record=dict(donors=[rows[u]['id'],rows[v]['id']]);wa,wz=words[u],words[v]
        if wa==wz:record['status']='same-content'
        elif rows[u]['source']['stop']>rows[v]['source']['start']:record['status']='overlapping-targets'
        else:
            after=[b[:] for b in base]
            changed={u:wz,v:wa}
            for e in incident[u]|incident[v]:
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
        counts[record['status']]+=1;trials.append(record);guard();notify(len(trials),total)
    return dict(pool_groups=len(rows),donor_groups=len(cell['donors']),expected_trials=total,trials=trials,
        counts={k:counts[k] for k in STATUSES},original_bins=base,incident_edge_updates=updates,
        first_certified=next((i for i,r in enumerate(trials) if r['status']=='feasible-certified-context'),None),
        first_pending=next((i for i,r in enumerate(trials) if r['status']=='feasible-needs-certificates'),None))


def verify(cell,result,guard=lambda:None,notify=lambda a,b:None,type_limit=20000000):
    """Full type/interval recount per state, independent of incident-edge updates."""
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
    expected_pairs=list(combinations(cell['donors'],2));require(len(result['trials'])==result['expected_trials']==len(expected_pairs),'Every donor transposition once')
    counts=Counter();first={};checked_bins=0
    for t,((u,v),record) in enumerate(zip(expected_pairs,result['trials'])):
        expected=dict(donors=[rows[u]['id'],rows[v]['id']])
        if words[u]==words[v]:expected['status']='same-content'
        elif max(rows[u]['source']['start'],rows[v]['source']['start'])<min(rows[u]['source']['stop'],rows[v]['source']['stop']):expected['status']='overlapping-targets'
        else:
            assignment=words[:];assignment[u],assignment[v]=assignment[v],assignment[u]
            require(Counter(assignment)==Counter(words),'Exact content multiplicities')
            after,used=recount(assignment);checked_bins+=2*m
            changes=[ids[i] for i in range(m) if sum(base[i])!=sum(after[i])]
            if changes:expected.update(status='changes-inventory-pair-totals',changed_total_ids=changes)
            elif all(a==b for a,b in zip(base,after)):expected['status']='assignment-unchanged'
            else:
                missing=sorted(used-cell['certified']);expected.update(status='feasible-needs-certificates' if missing else 'feasible-certified-context',after_bins=after,
                    changed_inventory_ids=[ids[i] for i in range(m) if base[i]!=after[i]],additional_uncertified_ids=missing)
        require(record==expected,'Independent complete transposition result');counts[expected['status']]+=1;first.setdefault(expected['status'],t)
        guard();notify(t+1,len(expected_pairs))
    require(result['counts']=={k:counts[k] for k in STATUSES},'All outcome categories including zeros')
    require(result['first_certified']==first.get('feasible-certified-context') and result['first_pending']==first.get('feasible-needs-certificates'),'Coordinate-first witnesses')
    return dict(verdict='verified-cell-transposition-feasibility',trials_checked=len(expected_pairs),bins_checked=checked_bins,
        type_work=work,counts=dict(result['counts']),producer_reused=False)
