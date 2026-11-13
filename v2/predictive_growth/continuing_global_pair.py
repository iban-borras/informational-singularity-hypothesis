"""B6bi: search frozen B6bh pools for a protected unique link above the parent."""
from collections import defaultdict
from . import matched_global_pair as prior
from . import matched_global_pair_verify as witness
from .historical_bridge_certificate import require,Limit,model_text


def outside(a,b):return a['stop']<=b['start'] or b['stop']<=a['start']


def continuation(graph,target,guard=lambda:None):
    """Original-source balance/height test; rank adjacency alone is insufficient."""
    p=target['parent'];path=p['ancestors'];answer=dict(target_start=target['start'],parent_start=p['start'],eligible=False)
    if not path:return dict(answer,reason='no-finite-upper')
    a,b,rank=path[-1];q=dict(start=a,stop=b,rank=rank);answer['upper']=q
    guard()
    def summary(a,b):return graph.summaries[graph.sub(graph.root,a,b)]
    def group(row):
        a,b=row['start'],row['stop'];s=summary(a,b);middle=summary(a+1,b-1)
        require(summary(a,a+1).delta==1 and summary(b-1,b).delta==-1 and middle.delta==middle.low==0,'Original matched enclosing group')
        require(s.high==row['rank'],'Original enclosing rank equals stored finite rank')
    group(p);group(q)
    require(q['start']<p['start']<p['stop']<q['stop'],'Strict immediate enclosing interval')
    left,right=summary(q['start']+1,p['start']),summary(p['stop'],q['stop']-1)
    require(left.delta==left.low==right.delta==right.low==0,'No omitted intermediate parent')
    other=max(left.high,right.high);answer.update(parent_rank=p['rank'],other_child_max_rank=other)
    require(q['rank']==1+max(p['rank'],other),'Full direct-child rank accounting')
    if q['rank']!=p['rank']+1:return dict(answer,reason='rank-gap')
    if other>=p['rank']:return dict(answer,reason='tied-maximum-above')
    return dict(answer,eligible=True,reason='unique-continuation')


def filter_pools(graph,planning,guard=lambda:None,notify=lambda done:None):
    rows={};done=0
    for rank in prior.RANKS:
        rows[str(rank)]=[]
        for target in planning['representative_pools'][str(rank)]['unique']:
            rows[str(rank)].append(continuation(graph,target,guard));done+=1
            if done%64==0:notify(done);guard()
    notify(done);return rows


def search(graph,planning,filters,guard=lambda:None,trial_cap=250000,notify=lambda done:None):
    literals=prior.Literals(graph,guard);pair=None;strata=[]
    for rank in prior.RANKS:
        pool=planning['representative_pools'][str(rank)];eligible={r['target_start']:r for r in filters[str(rank)] if r['eligible']}
        indexed=defaultdict(list)
        for u in pool['unique']:
            if u['start'] in eligible:indexed[u['sha256']].append(u)
        s=dict(rank=rank,pool_unique=len(pool['unique']),eligible_unique=len(eligible),pool_redundant=len(pool['redundant']),
            pool_donors=len(pool['donor']),literal_pairs=0,triples=0,outside_parents=0,outside_upper=0,status='bounded-no-witness');strata.append(s)
        if pair:s['status']='not-searched-after-witness';continue
        capped=False
        for r in pool['redundant']:
            for u in indexed[r['sha256']]:
                if literals.get(r)!=literals.get(u):continue
                s['literal_pairs']+=1;pu,pr=u['parent'],r['parent'];q=eligible[u['start']]['upper']
                require(outside(pu,pr) and outside(pr,q),'Redundant parent outside the protected unique upper group')
                for d in pool['donor']:
                    if d['value']!=u['value']:continue
                    if s['triples']>=trial_cap:capped=True;break
                    s['triples']+=1
                    if s['triples']%1024==0:notify(sum(x['triples'] for x in strata));guard()
                    if not all(outside(d,p) for p in (pu,pr)):continue
                    s['outside_parents']+=1
                    if not outside(d,q):continue
                    s['outside_upper']+=1;au=prior.ancestors(u)|prior.ancestors(d);ar=prior.ancestors(r)|prior.ancestors(d)
                    if len(au)!=len(ar):continue
                    pair=dict(rank=rank,unique=u,redundant=r,donor=d,A=len(au),moved_chars=u['chars']+d['chars'],
                        ancestors_unique=sorted(au),ancestors_redundant=sorted(ar),words=dict(unique=literals.get(u),redundant=literals.get(r),donor=literals.get(d)),
                        continuation=eligible[u['start']]);s['status']='admitted';break
                if pair or capped:break
            if pair or capped:break
        if capped:s['status']='triple-cap'
        elif not eligible:s['status']='no-continuation-in-frozen-unique-pool'
    return dict(status='admitted' if pair else 'bounded-no-witness',pair=pair,strata=strata,literal_bytes=literals.bytes,
        trial_cap_per_rank=trial_cap,uses_only_frozen_pools=True,global_nonexistence_claim=False,historical_swaps=0,treated_outcomes_used=False)


def certify(graph,pair,total_reductions,guard=lambda:None):
    base=witness.certify(graph,pair,total_reductions,guard)
    u=pair['unique'];p=u['parent'];a,b,rank=u['ancestors'][-2];q=dict(start=a,stop=b,rank=rank)
    if b-a>1<<20:raise Limit('Additional upper literal certificate ceiling')
    text=model_text(graph,graph.sub(graph.root,a,b),ceiling=1<<20);tree=witness.literal_tree(text);offset=p['start']-a
    require(offset in tree[0]['children'] and tree[offset]['rank']==p['rank'] and tree[0]['rank']==p['rank']+1,'Literal upper parent and consecutive rank')
    other=max((tree[k]['rank'] for k in tree[0]['children'] if k!=offset),default=0)
    require(other<p['rank'],'Independent literal unique maximum above parent')
    require(outside(pair['donor'],q) and outside(pair['redundant']['parent'],q),'Neither other intervention site enters protected upper group')
    expected=dict(target_start=u['start'],parent_start=p['start'],eligible=True,upper=q,parent_rank=p['rank'],other_child_max_rank=other,reason='unique-continuation')
    require(pair['continuation']==expected,'Saved continuation witness')
    if base['literal_bytes']+len(text)>4<<20:raise Limit('Combined literal certificate ceiling')
    return dict(status='certified-continuing-witness',base=base,continuation=expected,
        upper_literal_sha256=prior.digest(text),upper_literal_chars=len(text),literal_bytes=base['literal_bytes']+len(text),
        minimum_additional_changed_ancestors_if_swap_executed=1,conditional_upper_rank_before=rank,conditional_upper_rank_after_unique=rank-1,
        conditional_upper_rank_after_redundant=rank,historical_swaps=0,treated_response_measured=False)
