"""B6bt: independently count every histogram bin by subset coefficients/raw permutations."""
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import factorial,prod
import json,time
from pathlib import Path
import hsi_v2_b_conditional_weight_permutation as runner

study=runner.study
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def subset_hist(values,k,guard=lambda:None):
    coefficients=[Counter({0:1})]+[Counter() for _ in range(k)]
    for i,value in enumerate(values):
        guard()
        for j in range(min(k,i+1),0,-1):
            for score,count in list(coefficients[j-1].items()):coefficients[j][score+value]+=count
    return coefficients[k]


def global_hist(values,reaches,guard=lambda:None,notify=lambda done,total:None):
    counts=Counter(reaches);single=sorted(r for r,n in counts.items() if n==1);common=sorted((r,n) for r,n in counts.items() if n>1)
    assert len(single)==2 and len(common)==2 and common[0][1]==common[1][1]
    (base,k),(other,_)=common;high,top=single;n=len(values);hist=Counter();done=0
    for i in range(n):
        for j in range(n):
            if i==j:continue
            rest=[v for index,v in enumerate(values) if index not in (i,j)];constant=high*values[i]+top*values[j]+base*sum(rest)
            for score,count in subset_hist(rest,k,guard).items():hist[constant+(other-base)*score]+=count
            done+=1;notify(done,n*(n-1));guard()
    return hist


def raw_hist(values,reaches):return Counter(sum(x*r for x,r in zip(p,reaches)) for p in permutations(values))


def independent_convolution(histograms):
    result={0:1}
    for h in histograms:
        nxt={}
        for a,ca in result.items():
            for b,cb in h.items():nxt[a+b]=nxt.get(a+b,0)+ca*cb
        result=nxt
    return Counter(result)


def check(run,b,ck):
    rows=study.extract(read(run/'source_certificate.json'));ck(rows==read(run/'cohort.json'),'Bound original certificate identities')
    global_saved=read(run/'global.json');qs=[read(run/f'quarter{q}.json') for q in range(4)];blocked=read(run/'within_quarters.json');analysis=read(run/'analysis.json')
    quarter_rows=study.groups(rows);total_global=factorial(len(rows));rf=prod(factorial(c) for c in Counter(r['R'] for r in rows).values())
    for k in ('W','Z'):
        b.begin(f'{k} global / subset generating coefficients',len(rows)*(len(rows)-1))
        h=global_hist([r[k] for r in rows],[r['R'] for r in rows],b.guard,b.progress);saved=study.unpack(global_saved['histograms'][k])
        ck(h==saved and sum(h.values())*rf==total_global,'Every global bin and labelled multiplicity '+k)
        regional=[];factors=[]
        for q,group in enumerate(quarter_rows):
            literal=raw_hist([r[k] for r in group],[r['R'] for r in group]);factor=prod(factorial(c) for c in Counter(r['R'] for r in group).values())
            ck(literal==Counter({s:n*factor for s,n in study.unpack(qs[q]['histograms'][k]).items()}),'Every raw quarter bin '+k+str(q))
            regional.append(literal);factors.append(factor)
        raw=independent_convolution(regional);small=study.unpack(blocked[k]);factor=prod(factors)
        ck(raw==Counter({s:c*factor for s,c in small.items()}) and sum(raw.values())==prod(factorial(len(q)) for q in quarter_rows),'Full labelled quarter-product law '+k)
        for name,actual in [('global',h),('within_quarters',raw)]:
            d=analysis['laws'][name][k];pos=d['position'];observed=sum(r[k]*r['R'] for r in rows);den=sum(actual.values())
            for label,num in [('strict_lower',sum(c for s,c in actual.items() if s<observed)),('inclusive_lower',sum(c for s,c in actual.items() if s<=observed)),('tie_mass',actual[observed])]:
                f=pos[label];ck(Fraction(f['numerator'],f['denominator'])==Fraction(num,den),'Independent cumulative/tie mass '+name+k+label)
            ck(actual[observed]>0,'Original belongs to both finite laws')
            mean=Fraction(sum(s*c for s,c in actual.items()),den);variance=Fraction(sum(s*s*c for s,c in actual.items()),den)-mean**2
            ck(d['mean']==study.rational(mean) and d['variance']==study.rational(variance),'Independent moments '+name+k)
    ck(analysis==study.analyze(rows,global_saved,qs,blocked),'Complete saved analysis and quarter accounting')
    cards=read(run/'cardinality.json');ck(cards['global_law']==study.cardinality(rows),'Global content/reach multiplicities')
    for name,value in cards['within_quarters'].items():ck(value==prod(study.cardinality(q)[name] for q in quarter_rows),'Within-quarter multiplicities '+name)
    ck(global_saved['cardinality']==study.cardinality(rows) and all(v['cardinality']==study.cardinality(q) for q,v in zip(quarter_rows,qs)),'Every quotient metadata record')
    return dict(status='verified-every-exact-histogram-bin',analysis=analysis,independent_methods=['subset-sum generating coefficients','raw labelled regional permutations and convolution'],
        shared_helpers=['certificate extraction','format','exact rational summaries and calibration'],source_decodings=0,new_P_calls=0,new_H_calls=0,historical_p_values=False,external_review=False)


def main():
    run=runner.BASE/'B22_conditional_20261102';out=runner.BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bt checker | independent exact histogram counts | 900s / 4GiB / 128MiB / one worker',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status']=='completed','Completed producer')
        for path,h in m['code'].items():ck(runner.sha(runner.ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(runner.sha(run/name)==h,'Artifact '+name)
        for path,v in m['inputs'].items():ck(Path(path).stat().st_size==v['bytes'] and runner.sha(Path(path))==v['sha256'],'Input '+path)
        ck(read(run/'source_certificate.json')==read(runner.OLD_RUN/'reference_certificate.json'),'Frozen original source certificate')
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and sum(p.stat().st_size for p in run.iterdir() if p.is_file())<=128<<20,'Producer resource ceilings')
        result=check(run,b,ck);b.save('analysis.json',dict(**result,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status=result['status'],checks=checks,external_review=False));status='completed';print(f'Verified {checks} checks and every histogram bin. STOP: scientific readout only.',flush=True)
    except Exception as e:b.save('error.json',dict(error=type(e).__name__,reason=str(e)));raise
    finally:b.save('manifest.json',dict(schema='b6bt-readout-v1',status=status,checker_sha256=runner.sha(Path(__file__)),run_manifest_sha256=runner.sha(run/'manifest.json'),artifacts={p.name:runner.sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
