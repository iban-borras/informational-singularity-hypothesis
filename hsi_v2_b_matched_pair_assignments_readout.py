"""B6ca separate physical-order permutation enumeration and exact moment checks."""
from collections import Counter
from fractions import Fraction
from itertools import permutations,product
import json
import hsi_v2_b_matched_pair_assignments as runner

s=runner.study


def verify(cohorts,saved,guard=lambda:None):
    checked=bins=0
    for d,rows in cohorts.items():
        keys=sorted({(r['quarter'],r['region']) for r in rows});parts=[[r for r in rows if (r['quarter'],r['region'])==k] for k in keys]
        runner.require(len(parts)==6 and all(len(p)==2 for p in parts),'Independent six physical pairs')
        hist={k:Counter() for k in ('W','Z')};block_hist={k:[] for k in hist}
        for p in parts:
            for k in hist:block_hist[k].append(Counter(sum(p[j][k]*p[i]['R'] for i,j in enumerate(order)) for order in permutations(range(2))))
        for assignment in product(*[tuple(permutations(range(2))) for _ in parts]):
            for k in hist:hist[k][sum(p[order[i]][k]*p[i]['R'] for p,order in zip(parts,assignment) for i in range(2))]+=1
            checked+=1;guard()
        orbit=saved['orbits'][d];metric=saved['by_depth'][d]['metrics'];er=Fraction(sum(r['R'] for r in rows),12)
        for k,h in hist.items():
            expected=[dict(score=v,count=h[v]) for v in sorted(h)]
            runner.require(orbit['histograms'][k]==expected and sum(h.values())==64,'Every physical permutation coefficient');bins+=len(h)
            polynomial=Counter({0:1})
            for factor in block_hist[k]:
                nxt=Counter()
                for a,ca in polynomial.items():
                    for b,cb in factor.items():nxt[a+b]+=ca*cb
                polynomial=nxt
            runner.require(polynomial==h,'Independent two-term polynomial product')
            observed=sum(r[k]*r['R'] for r in rows);den=sum(r[k] for r in rows);mean=Fraction(sum(v*c for v,c in h.items()),64)
            variance=Fraction(sum(v*v*c for v,c in h.items()),64)-mean*mean
            mu=sum(Fraction(sum(r[k] for r in p)*sum(r['R'] for r in p),2) for p in parts)
            var=sum(Fraction(((p[0][k]-p[1][k])*(p[0]['R']-p[1]['R']))**2,4) for p in parts)
            runner.require((mean,variance)==(mu,var),'Independent analytic pair moments')
            pos=metric[k]['position'];below=sum(c for v,c in h.items() if v<observed);tied=h[observed];above=64-below-tied
            runner.require((pos['observed'],pos['total'],pos['below'],pos['tied'],pos['above'])==(observed,64,below,tied,above),'Exact original and tails')
            rational=s.exact.rational
            for key,value in [('strict_lower',Fraction(below,64)),('inclusive_lower',Fraction(below+tied,64)),('inclusive_upper',Fraction(above+tied,64)),('tie_mass',Fraction(tied,64))]:
                runner.require(pos[key]==rational(value),'Exact reference mass '+key)
            runner.require(metric[k]['mean']==rational(mean) and metric[k]['variance']==rational(variance) and metric[k]['total_weight']==den,'All moments and denominator')
            runner.require(metric[k]['residual_S']==rational(observed-mean) and metric[k]['residual_G']==(rational((observed-mean)/den) if den else None),'Exact normalized residual')
            g=lambda value:rational(Fraction(value,den)-er) if den else None
            runner.require(metric[k]['G']==dict(original=g(observed),mean=g(mean),minimum=g(min(h)),maximum=g(max(h))),'Original/reference G')
            ordered=sorted(v for v,c in h.items() for _ in range(c))
            for label,q in metric[k]['quantiles'].items():
                alpha=Fraction(label);idx=(64*alpha.numerator+alpha.denominator-1)//alpha.denominator-1;score=ordered[idx]
                runner.require(q==dict(score=score,G=g(score)),'Raw-list quantile')
        # Canonical labels are checked independently of the physical-order reference enumeration.
        originals=[];table={}
        for bits in product((0,1),repeat=6):
            mask=sum(bit*2**i for i,bit in enumerate(bits));contributions=[]
            for bit,p in zip(bits,parts):
                donors=sorted(p,key=lambda r:r['material']);dest=sorted(p,key=lambda r:tuple(map(tuple,r['context'])))
                contributions.append({k:donors[bit][k]*dest[0]['R']+donors[1-bit][k]*dest[1]['R'] for k in hist})
            table[mask]=dict(mask=mask,orientations=list(bits),scores={k:sum(c[k] for c in contributions) for k in hist},block_scores=contributions)
        for p in parts:
            dest=sorted(p,key=lambda r:tuple(map(tuple,r['context'])));materials=sorted(r['material'] for r in p);originals.append(int(dest[0]['material']!=materials[0]))
        original_mask=sum(bit*2**i for i,bit in enumerate(originals))
        runner.require(orbit['assignments']==[table[i] for i in range(64)] and orbit['original_mask']==saved['by_depth'][d]['original_mask']==original_mask and
            saved['by_depth'][d]['original_orientations']==originals,'Every canonical label and original mask')
    # Presentation/balance assembly is shared; core states, moments, tails and normalized values above are independent.
    runner.require(saved==s.analyze(cohorts,guard),'All per-block balances, comparisons and declarations')
    return dict(status='completed',verdict='verified-matched-64-assignment-contrast',physical_assignments=checked,canonical_assignments_checked=checked,
        checked_histogram_bins=bins,polynomial_products=6,independent_cores='physical permutations; two-term polynomial products; pair moments; canonical label reconstruction',
        shared_helpers='certificate extraction; rational rendering; derived balance assembly',historical_p_values=False)


def check(folder,b):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'));m=read(folder/'manifest.json')
    runner.require(m['status']=='completed' and m['code']==runner.code(),'Completed frozen producer')
    for name,h in m['artifacts'].items():runner.require(runner.sha(folder/name)==h,'Producer artifact '+name)
    evidence=read(folder/'source_certificates.json');cohorts=read(folder/'cohorts.json')
    runner.require(cohorts==s.extract(evidence['matched'],evidence['certificates'],evidence['paths']),'Same immutable certified witnesses')
    b.begin('Independent physical permutations / 3 x 64 states',192)
    result=verify(cohorts,read(folder/'analysis.json'),b.guard);b.progress(192,192);return result


if __name__=='__main__':runner.main()
