"""B6cf: exact conditional orientation laws on the certified common bank."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict
from fractions import Fraction as F
from . import common_support_bank as support

require,Limit,DEPTHS=support.require,support.Limit,support.DEPTHS
COMPARISONS=(('22','23'),('23','24'),('22','24'))
MODES=('equal','common_physical','own_physical')


def rational(x):
    x=F(x);return dict(numerator=x.numerator,denominator=x.denominator)


def exact(x):return F(x['numerator'],x['denominator'])


def definitions(banks,matched):
    """Bind word weights and full-path reaches across every stored bank row."""
    weights={};reaches={}
    for bank in banks.values():
        for r in bank['rows']:
            w,p=r['word'],support.path(r);W,R=r['features']['W'],r['context']['reach']
            require(w not in weights or weights[w]==W,'Word determines W')
            require(p not in reaches or reaches[p]==R,'Full path determines reach')
            require(R==len(p)-1 and all(t[3] for t in p[:-1]) and not p[-1][3],'Complete subordinate path')
            weights[w]=W;reaches[p]=R
    return [weights[w] for w in matched['catalog']['words']],[reaches[tuple(map(tuple,p))] for p in matched['catalog']['paths']]


def count_pairs(catalog,banks,matched,guard=lambda:None,notify=lambda a,b:None):
    """Producer: classify each certified physical pair by signed W/R differences."""
    weights,reaches=definitions(banks,matched);blocks=[];done=0
    lookups={d:{r['id']:r for r in catalog['by_depth'][d]['rows']} for d in DEPTHS}
    total=sum(len(b['common_signatures']) for b in matched['blocks'])
    for bi,b in enumerate(matched['blocks']):
        rows=[]
        for si,s in enumerate(b['common_signatures']):
            counts={}
            for d in DEPTHS:
                c=catalog['by_depth'][d];lookup=lookups[d]
                out=c['blocks'][bi];sig=out['signatures'][si]
                require((out['quarter'],out['region'])==(b['quarter'],b['region']) and
                        (sig['material_ids'],sig['context_ids'])==(s['material_ids'],s['context_ids']),'Same certified signature')
                n=[0,0];seen=set()
                for ids in sig['pairs']:
                    a,z=[lookup[i] for i in ids];key=tuple(sorted(ids))
                    require(len(set(ids))==2 and key not in seen and support.disjoint(a,z),'Unique disjoint physical pair')
                    seen.add(key)
                    require({a['word'],z['word']}=={matched['catalog']['words'][i] for i in s['material_ids']} and
                            {support.path(a),support.path(z)}=={tuple(map(tuple,matched['catalog']['paths'][i])) for i in s['context_ids']},'Pair inventories')
                    require(all((r['quarter'],r['provenance']['region'])==(b['quarter'],b['region']) for r in (a,z)),'Pair block')
                    sign=(a['features']['W']-z['features']['W'])*(a['context']['reach']-z['context']['reach'])
                    require(sign!=0,'Nondegenerate W and R');n[int(sign>0)]+=1
                require(sum(n)==s['physical_pair_counts'][d]>0,'Complete physical multiplicity')
                counts[d]=dict(anti=n[0],aligned=n[1],total=sum(n),q=rational(F(n[1],sum(n))))
            rows.append(dict(signature_index=si,material_ids=s['material_ids'],context_ids=s['context_ids'],
                weights=[weights[i] for i in s['material_ids']],reaches=[reaches[i] for i in s['context_ids']],by_depth=counts))
            done+=1;guard();notify(done,total)
        blocks.append(dict(quarter=b['quarter']+1,region=b['region'],signatures=rows))
    return dict(blocks=blocks,common_signatures=total,orientation='aligned means larger W paired with larger R',
        reference='two compatible assignments equally weighted: q=1/2; descriptive, not a law of H')


def count_intervals(banks,matched,guard=lambda:None):
    """Checker: type joins counted by sorted parent starts/ends; no saved pair lists."""
    weights,reaches=definitions(banks,matched);result=[];groups={}
    for d in DEPTHS:
        g=defaultdict(list)
        for r in banks[d]['rows']:
            p=r['context']['stop_parent'];require(p['start']<p['stop'],'Positive parent interval')
            g[(r['quarter'],r['provenance']['region'],r['word'],support.path(r))].append((p['start'],p['stop']))
        groups[d]=g
    def disjoint_count(left,right):
        starts=sorted(a for a,z in right);ends=sorted(z for a,z in right)
        return sum(bisect_right(ends,a)+len(starts)-bisect_left(starts,z) for a,z in left)
    for b in matched['blocks']:
        rows=[];prefix=(b['quarter'],b['region'])
        for s in b['common_signatures']:
            a,z=s['material_ids'];c,e=s['context_ids'];W=[weights[a],weights[z]];R=[reaches[c],reaches[e]]
            require(W[0]!=W[1] and R[0]!=R[1],'Informative inventories');counts={}
            for d in DEPTHS:
                n=[0,0]
                for x,y in ((c,e),(e,c)):
                    left=groups[d][prefix+(matched['catalog']['words'][a],tuple(map(tuple,matched['catalog']['paths'][x])))];right=groups[d][prefix+(matched['catalog']['words'][z],tuple(map(tuple,matched['catalog']['paths'][y])))]
                    aligned=(W[0]<W[1])==(reaches[x]<reaches[y]);n[int(aligned)]+=disjoint_count(left,right)
                require(sum(n)==s['physical_pair_counts'][d]>0,'Independent type-join multiplicity')
                counts[d]=dict(anti=n[0],aligned=n[1],total=sum(n),q=rational(F(n[1],sum(n))))
            rows.append(counts);guard()
        result.append(rows)
    return result


def trajectory(q):
    a,b=q[1]-q[0],q[2]-q[1]
    if a==b==0:return 'constant'
    if a>=0 and b>=0:return 'nondecreasing'
    if a<=0 and b<=0:return 'nonincreasing'
    return 'peak' if a>0 else 'valley'


def summarize(counts):
    out=[]
    for block in counts['blocks']:
        rows=block['signatures'];m=len(rows);b=dict(quarter=block['quarter'],region=block['region'],signatures=m)
        if not m:
            b.update(status='empty-support',by_depth={},comparisons={},trajectories={});out.append(b);continue
        n={d:[r['by_depth'][d]['total'] for r in rows] for d in DEPTHS}
        q={d:[exact(r['by_depth'][d]['q']) for r in rows] for d in DEPTHS}
        pooled=[sum(n[d][i] for d in DEPTHS) for i in range(m)]
        weights={mode:{d:([F(1,m)]*m if mode=='equal' else
            [F(v,sum(pooled)) for v in pooled] if mode=='common_physical' else
            [F(v,sum(n[d])) for v in n[d]]) for d in DEPTHS} for mode in MODES}
        means={mode:{d:sum(w*x for w,x in zip(weights[mode][d],q[d])) for d in DEPTHS} for mode in MODES}
        by_depth={d:dict(physical_pairs=sum(n[d]),aligned_pairs=sum(r['by_depth'][d]['aligned'] for r in rows),
            support_counts=dict(anti_only=sum(x==0 for x in q[d]),aligned_only=sum(x==1 for x in q[d]),mixed=sum(0<x<1 for x in q[d])),
            modes={mode:dict(mean_q=rational(means[mode][d]),centered_q=rational(means[mode][d]-F(1,2))) for mode in MODES}) for d in DEPTHS}
        comparisons={}
        for a,z in COMPARISONS:
            delta=[y-x for x,y in zip(q[a],q[z])];modes={}
            for mode in MODES:
                wa,wz=weights[mode][a],weights[mode][z]
                tv=sum(abs(v*y-u*x)+abs(v*(1-y)-u*(1-x)) for u,v,x,y in zip(wa,wz,q[a],q[z]))/2
                modes[mode]=dict(delta_mean_q=rational(means[mode][z]-means[mode][a]),joint_inventory_orientation_tv=rational(tv))
            wa,wz=weights['own_physical'][a],weights['own_physical'][z]
            assignment=sum((u+v)*(y-x)/2 for u,v,x,y in zip(wa,wz,q[a],q[z]))
            composition=sum((x+y)*(v-u)/2 for u,v,x,y in zip(wa,wz,q[a],q[z]))
            require(assignment+composition==means['own_physical'][z]-means['own_physical'][a],'Exact symmetric composition accounting')
            comparisons[a+'-'+z]=dict(increased=sum(v>0 for v in delta),unchanged=sum(v==0 for v in delta),decreased=sum(v<0 for v in delta),
                min_delta=rational(min(delta)),max_delta=rational(max(delta)),modes=modes,
                own_physical_decomposition=dict(assignment=rational(assignment),composition=rational(composition),
                    inventory_marginal_tv=rational(sum(abs(v-u) for u,v in zip(wa,wz))/2)))
        patterns=Counter(trajectory([q[d][i] for d in DEPTHS]) for i in range(m))
        b.update(status='complete',by_depth=by_depth,comparisons=comparisons,
            trajectories={k:patterns[k] for k in ('constant','nondecreasing','nonincreasing','peak','valley')})
        out.append(b)
    return dict(blocks=out,historical_p_values=False,independent_samples=False,global_cohorts=False,reference_q=rational(F(1,2)))


def verify(banks,matched,counts,analysis,guard=lambda:None):
    expected=count_intervals(banks,matched,guard);checked=0;weights,reaches=definitions(banks,matched)
    require(counts['common_signatures']==sum(len(x) for x in expected),'Exact signature count')
    require(len(counts['blocks'])==len(matched['blocks'])==len(analysis['blocks']),'All fixed blocks')
    for b,saved,ref in zip(matched['blocks'],counts['blocks'],expected):
        require((saved['quarter'],saved['region'])==(b['quarter']+1,b['region']) and len(saved['signatures'])==len(ref),'All fixed signatures')
        for i,(s,c) in enumerate(zip(saved['signatures'],ref)):
            require(s['signature_index']==i and (s['material_ids'],s['context_ids'])==(b['common_signatures'][i]['material_ids'],b['common_signatures'][i]['context_ids']),'Signature identity')
            require(s['weights']==[weights[j] for j in s['material_ids']] and s['reaches']==[reaches[j] for j in s['context_ids']],'Bound weights and reaches')
            require(s['by_depth']==c,'Independent orientation counts and exact probabilities');checked+=sum(v['total'] for v in c.values())
    require(analysis==summarize(counts),'Exact summary reconstruction')
    # Independent moment and TV identities beyond shared summary assembly.
    identities=0
    for block,b in zip(counts['blocks'],analysis['blocks']):
        rows=block['signatures'];m=len(rows)
        if not m:require(b['status']=='empty-support' and not b['by_depth'],'Empty is not zero association');continue
        for d in DEPTHS:
            n=sum(r['by_depth'][d]['total'] for r in rows);pos=sum(r['by_depth'][d]['aligned'] for r in rows)
            require(exact(b['by_depth'][d]['modes']['own_physical']['mean_q'])==F(pos,n),'Physical orientation conservation');identities+=1
        for a,z in COMPARISONS:
            record=b['comparisons'][a+'-'+z];deltas=[];values=[]
            for r in rows:
                ca,cz=r['by_depth'][a],r['by_depth'][z]
                deltas.append(F(cz['aligned']*ca['total']-ca['aligned']*cz['total'],ca['total']*cz['total']))
                values.append(sum(r['by_depth'][d]['total'] for d in DEPTHS))
            for mode,w in (('equal',[1]*m),('common_physical',values)):
                den=sum(w);signed=sum(t*v for t,v in zip(w,deltas))/den;tv=sum(t*abs(v) for t,v in zip(w,deltas))/den
                require(exact(record['modes'][mode]['delta_mean_q'])==signed and exact(record['modes'][mode]['joint_inventory_orientation_tv'])==tv,'Fixed-weight delta and TV from count cross-products');identities+=2
            dec=record['own_physical_decomposition'];require(exact(dec['assignment'])+exact(dec['composition'])==exact(record['modes']['own_physical']['delta_mean_q']),'Composition accounting');identities+=1
    return dict(status='completed',verdict='verified-assignment-distributions',physical_pairs_checked=checked,
        common_signatures=sum(len(x) for x in expected),independent_identities=identities,
        independent_core='parent-interval type counts and count cross-product moments',shared_helpers='word/path metadata binding and summary assembly')
