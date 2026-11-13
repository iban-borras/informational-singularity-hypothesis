"""B6bt: exact finite permutation references, preserving occurrence multiplicity."""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
from math import factorial,prod
from .historical_weight_cohort import require,Limit,joint


def rational(x):return joint.ratio(x.numerator,x.denominator)


def extract(cert):
    require(cert['status']=='certified-original-cohort' and not cert['historical_exchange_executed'],'Original certified cohort')
    rows=[]
    for i,s in enumerate(cert['slots']):
        f=s['features'];blocks=s['blocks']
        require(s['id']==f's{i:02d}' and s['quarter']==i//4,'Fixed sixteen original identities/quarters')
        require((f['rank'],f['bottom'],f['children'],f['child_ones'],f['value'],s['termination'])==(2,1,1,0,0,'subordinate'),'Compatible original class')
        require(len(blocks)==2 and all(not set(x)-set('01') for x in blocks),'Complete bit-gap vectors')
        require(f['W']==1+sum(map(len,blocks)) and f['Z']==sum(x.count('1') for x in blocks),'Certified d/q weight accounting')
        require(type(s['reach']) is int and s['reach']>=0,'Nonnegative reach')
        rows.append(dict(id=s['id'],quarter=s['quarter'],W=f['W'],Z=f['Z'],R=s['reach'],blocks=blocks))
    require(len(rows)==16,'Exactly sixteen frozen slots')
    return rows


def groups(rows):return [[r for r in rows if r['quarter']==q] for q in sorted({r['quarter'] for r in rows})]


def cardinality(rows):
    n=len(rows);reaches=Counter(r['R'] for r in rows);contents=Counter(tuple(r['blocks']) for r in rows)
    aliases=prod(factorial(c) for c in contents.values());factor=prod(factorial(c) for c in reaches.values())
    return dict(slots=n,labelled_permutations=factorial(n),content_alias_factor=aliases,distinct_content_assignments=factorial(n)//aliases,
        reach_alias_factor=factor,reach_partitions=factorial(n)//factor,content_multiplicities=sorted(contents.values(),reverse=True),
        reach_multiplicities=[dict(reach=r,count=c) for r,c in sorted(reaches.items())])


def packed(h):return [dict(score=s,count=c) for s,c in sorted(h.items())]


def unpack(rows):
    require(bool(rows) and all(type(r['score']) is type(r['count']) is int and r['count']>0 for r in rows),'Positive integer histogram')
    require(all(a['score']<b['score'] for a,b in zip(rows,rows[1:])),'Strictly ordered distinct scores')
    return Counter({r['score']:r['count'] for r in rows})


def enumerate_reaches(rows,guard=lambda:None,notify=lambda done,total:None):
    """Uniform partitions of donor identities among equal-reach destination slots."""
    n=len(rows);require(1<=n<=16,'Bounded cohort size');meta=cardinality(rows);total=meta['reach_partitions']
    if total>1000000:raise Limit('One million reach-partition ceiling')
    classes=sorted(Counter(r['R'] for r in rows).items(),key=lambda x:(x[1],x[0]));hist={k:Counter() for k in ('W','Z')};done=0
    def walk(ids,depth,sw,sz):
        nonlocal done
        reach,count=classes[depth]
        if depth==len(classes)-1:
            require(len(ids)==count,'Remaining reach class')
            hist['W'][sw+reach*sum(rows[i]['W'] for i in ids)]+=1;hist['Z'][sz+reach*sum(rows[i]['Z'] for i in ids)]+=1
            done+=1
            if done%4096==0:notify(done,total);guard()
            return
        for subset in combinations(ids,count):
            chosen=set(subset);rest=tuple(i for i in ids if i not in chosen)
            walk(rest,depth+1,sw+reach*sum(rows[i]['W'] for i in subset),sz+reach*sum(rows[i]['Z'] for i in subset))
    notify(0,total);walk(tuple(range(n)),0,0,0);notify(done,total);guard();require(done==total,'Complete orbit quotient')
    return dict(histograms={k:packed(h) for k,h in hist.items()},cardinality=meta)


def convolve(histograms,guard=lambda:None):
    out=Counter({0:1})
    for rows in histograms:
        h=unpack(rows);new=Counter()
        for i,(a,ca) in enumerate(out.items()):
            if i%128==0:guard()
            for b,cb in h.items():new[a+b]+=ca*cb
        out=new
    return packed(out)


def reference_moments(rows,k):
    n=len(rows);x=[r[k] for r in rows];y=[r['R'] for r in rows]
    mx,my=Fraction(sum(x),n),Fraction(sum(y),n)
    var=Fraction(0) if n==1 else sum((v-mx)**2 for v in x)*sum((v-my)**2 for v in y)/(n-1)
    return Fraction(sum(x)*sum(y),n),var


def position(hist,observed):
    h=unpack(hist);mass=sum(h.values());below=sum(c for s,c in h.items() if s<observed);equal=h[observed];above=mass-below-equal
    return dict(observed=observed,total=mass,below=below,tied=equal,above=above,strict_lower=joint.ratio(below,mass),
        inclusive_lower=joint.ratio(below+equal,mass),inclusive_upper=joint.ratio(above+equal,mass),tie_mass=joint.ratio(equal,mass))


def describe(hist,rows,k):
    h=unpack(hist);mass=sum(h.values());observed=sum(r[k]*r['R'] for r in rows);total=sum(r[k] for r in rows)
    mean=Fraction(sum(s*c for s,c in h.items()),mass);variance=Fraction(sum(s*s*c for s,c in h.items()),mass)-mean*mean
    er=Fraction(sum(r['R'] for r in rows),len(rows))
    g=lambda s:rational(Fraction(s,total)-er) if total else None
    quantiles={};ordered=sorted(h.items())
    for num,den in ((1,40),(1,20),(1,4),(1,2),(3,4),(19,20),(39,40)):
        cum=0
        for score,count in ordered:
            cum+=count
            if cum*den>=num*mass:quantiles[f'{num}/{den}']=dict(score=score,G=g(score));break
    return dict(position=position(hist,observed),support=dict(minimum=min(h),maximum=max(h),distinct_scores=len(h)),
        mean=rational(mean),variance=rational(variance),G=dict(original=g(observed),mean=g(mean),minimum=g(min(h)),maximum=g(max(h))),quantiles=quantiles,
        historical_p_value=False,retrospective_conditional_reference=True)


def calibration(hist):
    """Exact CDF super-uniformity under this finite reference law, not under H."""
    h=unpack(hist);mass=sum(h.values());cdf=[];cum=0
    for score,count in sorted(h.items()):cum+=count;cdf.append((cum,count))
    checks=[]
    for alpha in (Fraction(0),Fraction(1,100),Fraction(1,20),Fraction(1,10),Fraction(1,2),Fraction(1)):
        rejected=sum(count for c,count in cdf if c*alpha.denominator<=alpha.numerator*mass)
        require(rejected*alpha.denominator<=alpha.numerator*mass,'Exact finite-law scalar CDF calibration')
        checks.append(dict(alpha=rational(alpha),mass_at_or_below=joint.ratio(rejected,mass)))
    # At every attainable CDF threshold, the included atom mass is exactly its cumulative count.
    included=0
    for threshold,count in cdf:included+=count;require(included==threshold,'Every attainable threshold calibrated')
    return dict(scope='Specified finite scalar reference law only; not historical HSI',all_attainable_thresholds=len(cdf),checks=checks,monte_carlo_trials=0)


def decomposition(rows,k):
    global_mean,_=reference_moments(rows,k);blocked_mean=sum(reference_moments(q,k)[0] for q in groups(rows));s=sum(r[k]*r['R'] for r in rows);total=sum(r[k] for r in rows)
    terms=dict(original_minus_global=Fraction(s)-global_mean,within_quarter_residual=Fraction(s)-blocked_mean,between_quarter_term=blocked_mean-global_mean)
    require(terms['original_minus_global']==terms['within_quarter_residual']+terms['between_quarter_term'],'Exact quarter accounting')
    return dict(observed=s,global_mean=rational(global_mean),within_quarters_mean=rational(blocked_mean),S={k:rational(v) for k,v in terms.items()},
        G={k:rational(v/total) if total else None for k,v in terms.items()},causal=False)


def analyze(rows,global_result,quarters,blocked):
    laws={};calibrations={}
    for law,histograms in [('global',global_result['histograms']),('within_quarters',blocked)]:
        laws[law]={};calibrations[law]={}
        for k,hist in histograms.items():
            d=describe(hist,rows,k);moments=[reference_moments(q,k) for q in groups(rows)] if law=='within_quarters' else [reference_moments(rows,k)]
            require(d['mean']==rational(sum(m[0] for m in moments)) and d['variance']==rational(sum(m[1] for m in moments)),'Exact theoretical moments')
            laws[law][k]=d;calibrations[law][k]=calibration(hist)
    return dict(laws=laws,quarters={str(q):{k:describe(h,group,k) for k,h in result['histograms'].items()} for q,(group,result) in enumerate(zip(groups(rows),quarters))},
        decomposition={k:decomposition(rows,k) for k in ('W','Z')},calibration=calibrations,independent_lineages_certified=False,historical_p_values=False)
