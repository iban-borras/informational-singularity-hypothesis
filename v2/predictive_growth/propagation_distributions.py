"""B6bk A: exact structural reach from saved unweighted maximal-chain cells."""
from collections import Counter
from fractions import Fraction
from .historical_bridge_certificate import require
from .compressed_chains import STOPS,INTERNAL


def ratio(n,d):
    if not d:return None
    q=Fraction(n,d);return dict(numerator=q.numerator,denominator=q.denominator,decimal=float(q))


def distribution(hist):
    joint=Counter()
    for row in hist:
        b,t,s,w=(row[k] for k in ('bottom','top','termination','chains'))
        require(1<=b<=t<=64 and s in STOPS and type(w) is int and w>=0,'Valid bounded chain cell')
        for rank in range(max(2,b),t+1):joint[rank,t-rank,s]+=w
    joint={k:v for k,v in joint.items() if v};counts=Counter();stops=Counter();ranks=Counter()
    for (r,m,s),n in joint.items():counts[m]+=n;stops[s]+=n;ranks[r]+=n
    total=sum(counts.values());maximum=max(counts,default=0)
    reach=[dict(reach=k,groups=counts[k],fraction=ratio(counts[k],total)) for k in range(maximum+1)]
    tails=[dict(at_least=k,groups=sum(n for m,n in counts.items() if m>=k),fraction=ratio(sum(n for m,n in counts.items() if m>=k),total)) for k in range(maximum+2)]
    return dict(target_min_rank=2,targets=total,max_reach=maximum if total else None,positive=total-counts[0],
        mean_reach=ratio(sum(m*n for m,n in counts.items()),total),positive_fraction=ratio(total-counts[0],total),reach=reach,tails=tails,
        joint=[dict(rank=r,reach=m,termination=s,groups=n) for (r,m,s),n in sorted(joint.items())],
        by_rank=[dict(rank=r,groups=n) for r,n in sorted(ranks.items())],
        by_stop=[dict(termination=s,groups=stops[s],fraction=ratio(stops[s],total)) for s in STOPS],
        structural_only=True,donor_feasibility_certified=False,intervention_measured=False)


def weights(rows):
    totals={k:sum(r[k] for r in rows) for k in ('L','W','Z')};out=[]
    for r in rows:
        l,w,z=r['L'],r['W'],r['Z'];require((0<l<=w and 0<=z<=w-l) or l==w==z==0,'Valid finite-group weight marginal')
        out.append(dict(rank=r['rank'],L=l,W=w,Z=z,mean_W=ratio(w,l),mean_Z=ratio(z,l),
            group_share=ratio(l,totals['L']),W_share=ratio(w,totals['W']),Z_share=ratio(z,totals['Z'])))
    return dict(domain='all finite groups, including rank1; not restricted to intrinsic chains',totals=totals,rows=out,
        mean_W=ratio(totals['W'],totals['L']),mean_Z=ratio(totals['Z'],totals['L']),joint_with_reach_identified=False)


def tv(a,b):
    aa={r['reach']:r['groups'] for r in a['reach']};bb={r['reach']:r['groups'] for r in b['reach']}
    na,nb=a['targets'],b['targets']
    if not na or not nb:return None
    d=sum((abs(Fraction(aa.get(k,0),na)-Fraction(bb.get(k,0),nb)) for k in aa.keys()|bb.keys()),Fraction())/2
    return ratio(d.numerator,d.denominator)


def analyze(censuses,copies,guard=lambda:None):
    depths={}
    for key,c in sorted(censuses.items()):
        guard();full=distribution(c['histogram']);intrinsic=distribution([r for r in c['histogram'] if r['termination'] in INTERNAL])
        boundary=distribution([r for r in c['histogram'] if r['termination'] not in INTERNAL]);ranks=c['ranks']
        require(full['targets']==c['T']-ranks[0]['L']==intrinsic['targets']+boundary['targets'],'Complete rank>=2 target domain')
        require(full['positive']==sum(r['continuing_edges'] for r in ranks if r['rank']>=2),'Reach positive equals outgoing unique edges above rank1')
        depths[key]=dict(full=full,intrinsic=intrinsic,boundary=boundary,boundary_target_fraction=ratio(boundary['targets'],full['targets']),
            weight_marginals=weights(ranks),source_T=c['T'],source_C=c['C'])
    transitions={}
    for key,copy in sorted(copies.items()):
        guard();before,after=key.split('_')
        h=[dict(bottom=r['bottom'],top=r['top'],termination=r['termination'],chains=r['remainder']) for r in copy['intrinsic_chains'] if r['remainder']]
        require(all(r['termination'] in INTERNAL and r['chains']>=0 for r in h),'Only protected intrinsic chain remainder')
        rest=distribution(h);a=depths[before]['intrinsic'];b=depths[after]['intrinsic']
        aa={r['reach']:r['groups'] for r in a['reach']};bb={r['reach']:r['groups'] for r in b['reach']};rr={r['reach']:r['groups'] for r in rest['reach']}
        require(all(bb.get(k,0)==2*aa.get(k,0)+rr.get(k,0) for k in aa.keys()|bb.keys()|rr.keys()),'Exact protected reach copy decomposition')
        transitions[key]=dict(intrinsic_remainder=rest,intrinsic_remainder_vs_predecessor_TV=tv(rest,a),
            all_finite_weight_remainder=weights([dict(rank=r['rank'],**{k:r['remainder'][k] for k in ('L','W','Z')}) for r in copy['rows']]),
            predecessor_boundary_targets_not_subtracted=depths[before]['boundary']['targets'],
            all_finite_reach_remainder_identified=False,weight_and_intrinsic_reach_domains_differ=True,remainder_is_independent_information=False)
    comparisons={a+'_'+b:dict(full_reach_TV=tv(depths[a]['full'],depths[b]['full']),intrinsic_reach_TV=tv(depths[a]['intrinsic'],depths[b]['intrinsic']),
        boundary_reach_TV=tv(depths[a]['boundary'],depths[b]['boundary'])) for a,b in (('22','23'),('23','24'),('22','24'))}
    return dict(status='complete-saved-distribution-analysis',depths=depths,transitions=transitions,comparisons=comparisons,
        joint_weight_reach_identified=False,statistical_p_values=False,scaling_fit=False,historical_interventions=0,new_P_calls=0,new_H_calls=0,
        new_historical_census=False,conditional_response_requires_external_neutral_donor=True)


def verify_distribution(hist,saved,ck):
    """Independent endpoint/range formulas; no call to the expansion above."""
    maximum=max((r['top']-max(2,r['bottom']) for r in hist if r['chains'] and r['top']>=2),default=0)
    expected=[];total=0;moment=0
    for r in hist:
        q=max(0,r['top']-max(2,r['bottom'])+1);total+=r['chains']*q;moment+=r['chains']*q*(q-1)//2
    ck(saved['targets']==total and saved['mean_reach']==ratio(moment,total),'Closed target and first-moment formulas')
    for m in range(maximum+1):
        n=sum(r['chains'] for r in hist if max(2,r['bottom'])<=r['top']-m)
        expected.append(dict(reach=m,groups=n,fraction=ratio(n,total)))
    ck(saved['reach']==expected and saved['max_reach']==(maximum if total else None),'Every reach cell by endpoint inclusion')
    tails=[dict(at_least=k,groups=sum(r['chains']*max(0,r['top']-max(2,r['bottom'])-k+1) for r in hist)) for k in range(maximum+2)]
    for x in tails:x['fraction']=ratio(x['groups'],total)
    ck(saved['tails']==tails,'Every tail by direct interval length')
    joint=[]
    for rank in range(2,65):
        for m in range(65-rank):
            for stop in STOPS:
                n=sum(r['chains'] for r in hist if r['bottom']<=rank and r['top']==rank+m and r['termination']==stop)
                if n:joint.append(dict(rank=rank,reach=m,termination=stop,groups=n))
    ck(saved['joint']==sorted(joint,key=lambda r:(r['rank'],r['reach'],r['termination'])),'Full rank/reach/stop distribution')
    ck(saved['positive']==total-expected[0]['groups'] and saved['positive_fraction']==ratio(total-expected[0]['groups'],total),'Positive reach fraction')
    ck(saved['by_stop']==[dict(termination=s,groups=sum(r['groups'] for r in joint if r['termination']==s),fraction=ratio(sum(r['groups'] for r in joint if r['termination']==s),total)) for s in STOPS],'All five stop marginals')
    ck(saved['by_rank']==[dict(rank=k,groups=sum(r['groups'] for r in joint if r['rank']==k)) for k in sorted({r['rank'] for r in joint})],'Rank marginal')
    ck(saved['target_min_rank']==2 and saved['structural_only'] and not saved['donor_feasibility_certified'] and not saved['intervention_measured'],'Conditional scope')
