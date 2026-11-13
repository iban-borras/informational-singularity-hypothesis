"""B6ed independent occurrence-weight propagation; shared forest parser explicit."""
from collections import Counter
from fractions import Fraction


def require(ok,message):
    if not ok:raise ValueError(message)


def weighted_counts(c,fragment,guard=lambda:None):
    """No parent-context/chain census: propagate physical multiplicities directly."""
    fw=[0]*len(c.nodes);sw=[0]*len(c.seq);close,center,opens=fragment
    def seed(key,weight):
        if key<0:fw[-key-1]+=weight
        elif key:sw[key]+=weight
    fw[center]+=1;seed(close,1);seed(opens,1)
    for i in range(len(sw)-1,0,-1):
        if i%1024==0:guard()
        a,b,_=c.seq[i];seed(a,sw[i]);seed(b,sw[i])
    ranks=Counter();blocked=0
    for i in range(len(fw)-1,-1,-1):
        if i%1024==0:guard()
        n=c.nodes[i];w=fw[i]
        if n.tag==2:fw[n.a]+=w;fw[n.b]+=w
        elif n.tag==3:
            if n.rank:ranks[str(n.rank)]+=w
            else:blocked+=w
            fw[n.a]+=w
    ranks={k:v for k,v in sorted(ranks.items(),key=lambda item:int(item[0])) if v}
    finite=sum(ranks.values())
    return dict(ranks=ranks,finite=finite,blocked=blocked,matched=finite+blocked,
                unmatched_open=c.length(opens),unmatched_close=c.length(close))


def check_profile(profile,counts):
    require({str(r['rank']):r['L'] for r in profile['ranks'] if r['L']}==counts['ranks'],'Independent occurrence rank counts')
    require(profile['T']==counts['finite'],'Finite total')
    require(profile['max_rank']==max(map(int,counts['ranks']),default=0),'Maximum finite rank')
    for field,key in [('matched_groups','matched'),('blocked_groups','blocked'),('unmatched_open','unmatched_open'),('unmatched_close','unmatched_close')]:
        require(profile['syntax'][field]==counts[key],'Syntax '+field)
    return dict(status='verified',weighted_occurrence_counter_separate=True,forest_parser_shared=True,counts=counts)


def literal_counts(word):
    """Small-fixture stack, allowing unmatched boundaries and empty groups."""
    stack=[];ranks=Counter();blocked=closes=0
    for ch in word:
        if ch=='(':stack.append([False,0,False])
        elif ch==')':
            if not stack:closes+=1;continue
            has,maxrank,bad=stack.pop();rank=1+maxrank if has and not bad else 0
            if rank:ranks[str(rank)]+=1
            else:blocked+=1
            if stack:
                stack[-1][0]=True;stack[-1][1]=max(stack[-1][1],rank);stack[-1][2]|=not bool(rank)
        else:
            require(ch in '01','Alphabet')
            if stack:stack[-1][0]=True
    finite=sum(ranks.values())
    return dict(ranks=dict(ranks),finite=finite,blocked=blocked,matched=finite+blocked,unmatched_open=len(stack),unmatched_close=closes)


def validate(h,p,eb,result):
    require(eb['complete'],'Complete fixed seam census')
    H={r['rank']:r['L'] for r in h['ranks']};P={r['rank']:r['L'] for r in p['ranks']}
    H[0]=h['syntax']['blocked_groups'];P[0]=p['syntax']['blocked_groups']
    top=max(*H,*P,*(int(k) for k in eb['ranks']))
    rows=result['rows'];require([r['rank'] for r in rows]==list(range(top+1)),'All union ranks including zero')
    fields=dict(seam='seam_groups',same_pair='same_pair_groups',repaired='repaired_groups',unordered='unordered_groups')
    statuses=dict(same_pair='same-source-pair',repaired='re-paired-source-endpoints',unordered='source-endpoints-not-ordered')
    totals=Counter()
    for r in rows:
        k=r['rank'];a,b=H.get(k,0),P.get(k,0);seam=eb['ranks'].get(str(k),0)
        require(all(type(x) is int and x>=0 for x in (a,b,seam)) and seam<=a,'Counts and subset')
        require(r['kind']==('finite' if k else 'blocked') and r['H_groups']==a and r['P_groups']==b,'Domains and denominators')
        require(r['H_minus_P']==a-b,'Signed procedural contrast')
        category=eb['rank_pair_statuses'].get(str(k),{});nums={'seam':seam}
        nums.update({name:category.get(status,0) for name,status in statuses.items()})
        require(sum(nums[name] for name in statuses)==seam,'Complete endpoint categories')
        require(set(r['fractions'])==set(fields),'Complete fractions')
        for name,field in fields.items():
            n=nums[name];require(r[field]==n,'Physical numerator '+name)
            f=r['fractions'][name]
            if not a:require(n==0 and f is None,'Zero denominator is undefined, not zero')
            else:
                require(f==dict(numerator=n,denominator=a),'Raw exact fraction')
                require(Fraction(f['numerator'],f['denominator'])==Fraction(n,a),'Rational fraction')
            if k:totals[name]+=n
    require(sum(H.values())==h['syntax']['matched_groups'] and sum(P.values())==p['syntax']['matched_groups'],'Matched/blocked domain totals')
    require(sum(v for k,v in H.items() if k)==h['T'] and sum(v for k,v in P.items() if k)==p['T'],'Finite domain totals')
    require(result['H_finite']==h['T'] and result['P_finite']==p['T'] and result['finite_H_minus_P']==h['T']-p['T'],'Global finite counts')
    require(result['H_syntax']==h['syntax'] and result['P_syntax']==p['syntax'],'Unmatched and blocked scope preserved')
    require(sum(r['seam_groups'] for r in rows)==eb['physical_sites']==result['seam_physical_groups'],'Physical groups, not memberships')
    require(set(result['finite_fractions'])==set(fields),'Complete finite fractions')
    for name in fields:
        expected=dict(numerator=totals[name],denominator=h['T']) if h['T'] else None
        require(result['finite_fractions'][name]==expected,'Rank zero excluded from overall fraction')
    require(result['full_rank_domain'] is True and result['rank_zero_is_blocked'] is True,'Domain declarations')
    for field in ('independent_replicates','birth_accounting','causal_seam_effect_isolated'):require(result[field] is False,'Calibrated claim '+field)
    require(result['comparison']=='H fragmentation+trim versus global P on same F0','Procedural contrast scope')
    return dict(status='verified',ranks=len(rows),physical_seam_groups=eb['physical_sites'],finite_seam_groups=totals['seam'],
                exact_rational_arithmetic=True,rank_zero_excluded_from_finite_total=True,independent_replication=False)
