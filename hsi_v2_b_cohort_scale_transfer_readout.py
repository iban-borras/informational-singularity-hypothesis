"""B6bw: same raw-block and packed-polynomial checker, bound to the B23 stage."""
from collections import Counter
from math import factorial,prod
import json,time
import hsi_v2_b_cohort_scale_transfer as runner
from hsi_v2_b_provenance_weight_permutation_readout import raw_histograms,polynomial_product,moments

study=runner.study.laws
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def check(run,b):
    m=read(run/'manifest.json');runner.require(m['status']=='completed' and m['code']==runner.code(),'Completed frozen producer')
    for name,h in m['artifacts'].items():runner.require(runner.sha(run/name)==h,'Saved artifact '+name)
    cohorts=read(run/'cohorts.json')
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



if __name__=='__main__':runner.main()
