"""B6bv oracle: labelled block permutations and exact packed-polynomial products."""
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import factorial,prod
import argparse,json,sys,time
from pathlib import Path
import hsi_v2_b_provenance_weight_permutation as runner

study=runner.study
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def raw_histograms(rows,guard=lambda:None,notify=lambda done,total:None):
    n=len(rows);runner.require(1<=n<=8,'Raw block permutation ceiling');hist={k:Counter() for k in ('W','Z')};total=factorial(n)
    for i,p in enumerate(permutations(range(n)),1):
        for k in hist:hist[k][sum(rows[j][k]*rows[t]['R'] for t,j in enumerate(p))]+=1
        if i%4096==0:guard();notify(i,total)
    guard();notify(total,total);return hist


def polynomial_product(histograms,guard=lambda:None,bit_limit=16000000):
    """No coefficient carries: base exceeds the entire product probability mass."""
    runner.require(bool(histograms) and all(h and all(type(v) is int and v>0 for v in h.values()) for h in histograms),'Positive exact coefficients')
    mass=prod(sum(h.values()) for h in histograms);width=mass.bit_length();span=sum(max(h)-min(h) for h in histograms)
    if (span+1)*width>bit_limit:raise study.Limit('Independent polynomial bit ceiling')
    value=1;origin=0
    for h in histograms:
        guard();low=min(h);origin+=low;encoded=sum(count<<((score-low)*width) for score,count in h.items());value*=encoded
    mask=(1<<width)-1;out=Counter()
    for i in range(span+1):
        if i%512==0:guard()
        count=value&mask;value>>=width
        if count:out[origin+i]=count
    runner.require(value==0 and sum(out.values())==mass,'No polynomial overflow or lost mass');return out


def moments(rows,k):
    n=len(rows);sx=sum(r[k] for r in rows);sy=sum(r['R'] for r in rows)
    xx=n*sum(r[k]**2 for r in rows)-sx*sx;yy=n*sum(r['R']**2 for r in rows)-sy*sy
    return Fraction(sx*sy,n),Fraction(xx*yy,n*n*(n-1)) if n>1 else Fraction()


def check(run,b):
    m=read(run/'manifest.json');runner.require(m['status']=='completed' and m['code']==runner.code(),'Completed frozen producer')
    for name,h in m['artifacts'].items():runner.require(runner.sha(run/name)==h,'Saved artifact '+name)
    cohorts=read(run/'cohorts.json')
    if (run/'source_certificates.json').exists():
        cert=read(run/'source_certificates.json');runner.require(study.extract(cert['selection'],cert['certificates'],cert['copy'])==cohorts,'Every original certified target, no mates added')
    checks=0;bins=0;raw_states=0;results=[]
    def ck(value,reason):
        nonlocal checks
        runner.require(value,reason);checks+=1
    for c,rows in enumerate(cohorts):
        cases={}
        for name in study.LAWS:
            case=read(run/f'cohort{c}_{name}.json');cases[name]=case;blocks=study.groups(rows,name);raw=[]
            ck(len(blocks)==len(case['blocks']),'All declared blocks')
            for i,(block,saved) in enumerate(zip(blocks,case['blocks'])):
                part=block['rows'];b.begin(f'Cohort {c+1}/2 / {name} / raw permutations {i+1}/{len(blocks)}',factorial(len(part)))
                h=raw_histograms(part,b.guard,b.progress);raw.append(h);raw_states+=factorial(len(part))
                ck(saved['key']==block['key'] and saved['ids']==[r['id'] for r in part],'Same fixed block identities')
                factor=prod(factorial(v) for v in Counter(r['R'] for r in part).values())
                for k in ('W','Z'):
                    expected=Counter({s:v*factor for s,v in study.prior.unpack(saved['histograms'][k]).items()})
                    ck(h[k]==expected,'Every raw block frequency '+k);bins+=len(h[k])
                ck(saved['cardinality']==study.prior.cardinality(part),'Full occurrence/content multiplicities')
            meta=study.cardinality(blocks);ck(case['cardinality']==meta,'Product reference masses')
            for k in ('W','Z'):
                b.begin(f'Cohort {c+1}/2 / {name} / {k} integer polynomial product',len(raw))
                h=polynomial_product([r[k] for r in raw],b.guard);b.progress(len(raw),len(raw))
                expected=Counter({s:v*meta['reach_alias_factor'] for s,v in study.prior.unpack(case['histograms'][k]).items()})
                ck(h==expected and sum(h.values())==meta['labelled_permutations'],'Every labelled full-law frequency '+k);bins+=len(h)
                packed=study.prior.packed(h);desc=case['analysis'][k];original=sum(r[k]*r['R'] for r in rows);mass=sum(h.values())
                ck(desc['position']['observed']==original,'Original scalar')
                for field,predicate in [('below',lambda v:v<original),('tied',lambda v:v==original),('above',lambda v:v>original)]:
                    ck(desc['position'][field]*meta['reach_alias_factor']==sum(v for s,v in h.items() if predicate(s)),'Every original tail/tie mass')
                ms=[moments(part['rows'],k) for part in blocks]
                ck(desc['mean']==study.prior.rational(sum(v[0] for v in ms)) and desc['variance']==study.prior.rational(sum(v[1] for v in ms)),'Independent conditional moments')
                # Derived rational summaries share helpers; primary frequencies do not.
                normalized=study.prior.packed(Counter({s:v//meta['reach_alias_factor'] for s,v in h.items()}))
                ck(study.prior.describe(normalized,rows,k)==desc,'All rational tails, quantiles and G')
                ck(study.prior.calibration(normalized)==case['calibration'][k],'Scalar finite-law CDF calibration')
            results.append(dict(cohort=c,law=name,raw_block_states=sum(factorial(len(b['rows'])) for b in blocks),full_labelled_mass=meta['labelled_permutations']))
        ck(study.summarize(rows,cases)==read(run/f'cohort{c}_analysis.json'),'Nested provenance balance and full readout')
    ck(read(run/'analysis.json')['cohorts']==[read(run/f'cohort{k}_analysis.json') for k in range(len(cohorts))],'Both cohorts retained separately')
    return dict(status='verified',checks=checks,checked_histogram_bins=bins,raw_labelled_block_states=raw_states,cases=results,
        independent_counts='raw labelled permutations and packed integer-polynomial multiplication',shared_helpers='extraction, grouping, cardinalities and rational presentation',
        new_P_calls=0,new_H_calls=0,source_decodings=0,external_review=False,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    folder=a.out_dir.resolve();runner.require(folder.is_relative_to(runner.BASE.resolve()) and not folder.exists(),'New checker output');folder.mkdir(parents=True)
    b=runner.Budget(folder);failure=None
    try:
        result=check(a.run_dir,b);b.save('verification.json',result)
        print(f'Verified all four laws: {result["checked_histogram_bins"]} histogram bins; {result["raw_labelled_block_states"]} raw block permutations; '
            f'{result["elapsed_seconds"]:.2f}s.\nReport: {folder / "verification.json"}\nSTOP after B6bv readout.',flush=True)
    except Exception as e:failure=e;b.save('error.json',dict(error=type(e).__name__,reason=str(e)));print(f'STOP: {e}. Partial verification retained.',flush=True)
    finally:b.save('manifest.json',dict(status='stopped' if failure else 'completed',code=runner.code(),producer_manifest_sha256=runner.sha(a.run_dir/'manifest.json'),
        artifacts={f.name:runner.sha(f) for f in folder.iterdir() if f.is_file()}))
    if failure:sys.exit(1)


if __name__=='__main__':main()
